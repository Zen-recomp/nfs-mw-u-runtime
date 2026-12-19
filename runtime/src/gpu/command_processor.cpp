// The command processor: executes PM4 command buffers in submission order
// on its own host thread, as the GPU's CP does on the console.
//
// Register writes go to the Latte register file. While CONTEXT_CONTROL
// enables shadowing for a register type, writes are also stored to the
// shadow memory the last LOAD_* packet of that type named, which is how
// GX2ContextState records state; LOAD_* packets read registers back.
// Draws and the runtime's HLE packets go to the backend. Everything the
// CPU can observe (timestamps, memory the GPU writes, swap counts) is
// produced here regardless of backend.

#include "gpu/backend.h"
#include "host/thread_name.h"
#include "gpu/gpu.h"
#include "gpu/latte.h"
#include "host/window.h"
#include "os/kernel.h"

#include "cafe/guest.h"
#include "cafe/runtime.h"

#include <atomic>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

extern "C" uint64_t cafe_ppc_timebase(void);

namespace cafe::gpu {
namespace {

using namespace latte;

struct Submission {
    uint32_t buffer;
    uint32_t words;
    uint64_t timestamp;
};

std::mutex g_queue_mutex;
std::condition_variable g_queue_cv;
std::deque<Submission> g_queue;
uint64_t g_submitted = 0; // under g_queue_mutex
uint64_t g_flush_requested_ts = 0; // under g_queue_mutex (NFS_PRES_DEFER_FLUSH=1)
uint64_t g_retired = 0;   // under the kernel lock

bool pres_defer_flush_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("NFS_PRES_DEFER_FLUSH");
        const bool enabled = e != nullptr && e[0] == '1';
        if (enabled) {
            std::fprintf(stderr, "nfs: pres_defer_flush: NFS_PRES_DEFER_FLUSH=1 active (keep render passes unbroken across mid-frame GX2Flush)\n");
        }
        return enabled;
    }();
    return on;
}

struct PendingWrite {
    uint32_t address;
    uint32_t size;
    bool textures_only;
};

std::mutex g_written_mutex;
std::vector<PendingWrite> g_written; // CPU writes not yet seen by the backend

std::once_flag g_started;
std::unique_ptr<Backend> g_backend;
Registers* g_regs = nullptr;
bool g_saw_swap = false;
bool g_saw_wait = false;

// One register type as CONTEXT_CONTROL and the LOAD_*/SET_* packets see it.
struct Space {
    uint32_t base;
    uint32_t end;
    uint32_t enable_bit;
    uint32_t shadow; // guest address of the shadow copy, 0 if none
};
enum SpaceId { kConfig, kContext, kAlu, kBool, kLoop, kResource, kSampler, kCtl, kSpaceCount };
Space g_spaces[kSpaceCount] = {
    {kConfigBase, kConfigEnd, pm4::context::kConfig, 0},
    {kContextBase, kContextEnd, pm4::context::kContext, 0},
    {kAluConstBase, kAluConstEnd, pm4::context::kAluConst, 0},
    {kBoolConstBase, kBoolConstEnd, pm4::context::kBoolConst, 0},
    {kLoopConstBase, kLoopConstEnd, pm4::context::kLoopConst, 0},
    {kResourceBase, kResourceEnd, pm4::context::kResource, 0},
    {kSamplerBase, kSamplerEnd, pm4::context::kSampler, 0},
    {kCtlConstBase, kCtlConstEnd, pm4::context::kCtlConst, 0},
};
uint32_t g_load_control = 0;
uint32_t g_shadow_enable = 0;

// ---------------------------------------------------------------- frame log
// With frame interpolation (Backend::frames_per_frame() > 1) the backend
// renders each finished frame again from a log of what it did, from one
// swap to the next: the register file at its start, then register writes
// and operations in order, with their arguments copied. Memory writes,
// timestamps and waits are not logged, so a replay changes nothing the
// title can observe.
struct LogEvent {
    enum Kind : uint8_t {
        kRegister, kDraw, kClearColor, kClearDepth, kCopySurface, kResolve, kExpandDepth, kConvertDepth, kCopyToScan, kDmaFill
    };
    Kind kind;
    uint32_t a; // register: index; others: offset of the arguments in FrameLog::data
    uint32_t b; // register: value; draws: offset of copied indices (0: none)
};
struct ClearColorArgs { float rgba[4]; gx2::ColorBuffer buffer; };
struct ClearDepthArgs { uint32_t flags; float depth; uint32_t stencil; gx2::DepthBuffer buffer; };
struct CopySurfaceArgs { gx2::Surface src; uint32_t src_level, src_slice; gx2::Surface dst; uint32_t dst_level, dst_slice; };
struct ResolveArgs { gx2::ColorBuffer src; gx2::Surface dst; uint32_t level, slice; };
struct ConvertDepthArgs { gx2::DepthBuffer src; gx2::Surface dst; uint32_t level, slice; };
struct CopyToScanArgs { gx2::ColorBuffer buffer; uint32_t target; };
struct DmaFillArgs { uint32_t address, value, size; }; // NFS probe

struct FrameLog {
    bool enabled = false;  // the backend replays frames (interpolation, a view from another camera)
    bool record = true;    // store PM4 payloads only for serial replay
    bool complete = false; // started at a swap
    std::unique_ptr<Registers> start;
    std::vector<LogEvent> events;
    std::vector<uint8_t> data;

    uint32_t store(const void* bytes, size_t size) {
        const uint32_t offset = static_cast<uint32_t>(data.size());
        data.resize((data.size() + size + 7) & ~size_t{7});
        std::memcpy(data.data() + offset, bytes, size);
        return offset;
    }
    template <typename T>
    void op(LogEvent::Kind kind, const T& args, uint32_t extra = 0) {
        if (enabled && record) events.push_back({kind, store(&args, sizeof(T)), extra});
    }
};
FrameLog g_log;

// Track writes to shader-environment and ALU-constant register ranges so the
// renderer (NFS_BT_CP_OPT=1) can skip per-draw build_environment/hash/memcmp
// when none of those registers changed. Byte range is [lo, hi).
inline void note_reg_range(Registers* regs, uint32_t lo, uint32_t hi) {
    if (lo >= kAluConstBase && hi <= kAluConstEnd) {
        if (lo < reg::SQ_ALU_CONSTANT0_256) ++regs->ps_alu_gen;
        if (hi > reg::SQ_ALU_CONSTANT0_256) ++regs->vs_alu_gen;
        return;
    }
    if (lo >= kSamplerBase) return;
    const auto ov = [&](uint32_t a, uint32_t b) { return lo < b && hi > a; };
    if (lo >= kResourceBase && hi <= kResourceEnd) {
        constexpr uint32_t kPsTexLo = kResourceBase + resource::kPsTexture * resource::kWords * 4;
        constexpr uint32_t kPsTexHi = kPsTexLo + 18 * resource::kWords * 4;
        constexpr uint32_t kVsTexLo = kResourceBase + resource::kVsTexture * resource::kWords * 4;
        constexpr uint32_t kVsTexHi = kVsTexLo + 18 * resource::kWords * 4;
        if (ov(kPsTexLo, kPsTexHi)) ++regs->ps_env_gen;
        if (ov(kVsTexLo, kVsTexHi)) ++regs->vs_env_gen;
        return;
    }
    if (lo >= kContextBase && hi <= kContextEnd) {
        const bool shared = ov(reg::SPI_VS_OUT_ID_0, reg::SPI_VS_OUT_ID_0 + 40) ||
                            ov(reg::SPI_PS_INPUT_CNTL_0, reg::SPI_PS_IN_CONTROL_0 + 8);
        const bool vs = shared ||
                        ov(reg::SQ_VTX_SEMANTIC_0, reg::SQ_VTX_SEMANTIC_0 + 128) ||
                        ov(reg::PA_CL_CLIP_CNTL, reg::PA_CL_CLIP_CNTL + 4) ||
                        ov(reg::PA_CL_VS_OUT_CNTL, reg::PA_CL_VS_OUT_CNTL + 4) ||
                        ov(reg::SQ_PGM_RESOURCES_VS, reg::SQ_PGM_RESOURCES_VS + 4) ||
                        ov(reg::SQ_VTX_SEMANTIC_CLEAR, reg::SQ_VTX_SEMANTIC_CLEAR + 4) ||
                        ov(reg::VGT_STRMOUT_EN, reg::VGT_STRMOUT_BUFFER_EN + 4);
        const bool ps = shared ||
                        ov(reg::CB_COLOR0_INFO, reg::CB_COLOR0_INFO + 32) ||
                        ov(reg::CB_SHADER_MASK, reg::CB_SHADER_MASK + 4) ||
                        ov(reg::SX_ALPHA_TEST_CONTROL, reg::SX_ALPHA_TEST_CONTROL + 4) ||
                        ov(reg::SPI_INTERP_CONTROL_0, reg::SPI_INTERP_CONTROL_0 + 4) ||
                        ov(reg::CB_COLOR_CONTROL, reg::CB_COLOR_CONTROL + 4) ||
                        ov(reg::SQ_PGM_RESOURCES_PS, reg::SQ_PGM_RESOURCES_PS + 4);
        if (vs) ++regs->vs_env_gen;
        if (ps) ++regs->ps_env_gen;
        return;
    }
    if (ov(reg::SQ_CONFIG, reg::SQ_CONFIG + 4)) {
        ++regs->vs_env_gen;
        ++regs->ps_env_gen;
    }
}

void write_register(uint32_t index, uint32_t value) {
    g_regs->value[index] = value;
    note_reg_range(g_regs, index << 2, (index + 1) << 2);
    if (g_log.enabled && g_log.record) g_log.events.push_back({LogEvent::kRegister, index, value});
}

// NFS_PM4_BULK=1: one acquire fence per submission, then plain loads + byte swap
// for immutable PM4 command/shadow reads (shared memory polls keep atomic rd32).
bool pm4_bulk_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_PM4_BULK");
        const bool enabled = v != nullptr && v[0] == '1';
        if (enabled) std::fprintf(stderr, "nfs: cp: NFS_PM4_BULK=1 active (bulk PM4 reads)\n");
        return enabled;
    }();
    return on;
}
uint64_t g_pm4_bulk_submissions = 0;
uint64_t g_pm4_bulk_words = 0;

void log_pm4_bulk_stats() {
    static auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (g_pm4_bulk_submissions == 1 || now - last >= std::chrono::seconds(10)) {
        last = now;
        std::fprintf(stderr, "nfs: cp: NFS_PM4_BULK=1 active submissions=%llu bulk_words=%llu\n",
                     static_cast<unsigned long long>(g_pm4_bulk_submissions),
                     static_cast<unsigned long long>(g_pm4_bulk_words));
    }
}

uint32_t rd32(uint32_t address) {
    return byteswap_value(__atomic_load_n(guest<uint32_t>(address), __ATOMIC_ACQUIRE));
}
inline uint32_t rd32_plain(uint32_t address) {
    uint32_t value;
    std::memcpy(&value, guest<uint8_t>(address), sizeof(value));
    return byteswap_value(value);
}
inline uint32_t pm4_rd32(uint32_t address, bool bulk) {
    if (!bulk) return rd32(address);
    ++g_pm4_bulk_words;
    return rd32_plain(address);
}
void wr32(uint32_t address, uint32_t value) {
    __atomic_store_n(guest<uint32_t>(address), byteswap_value(value), __ATOMIC_RELEASE);
}
void wr64(uint32_t address, uint64_t value) {
    __atomic_store_n(guest<uint64_t>(address), byteswap_value(value), __ATOMIC_RELEASE);
}

void set_register(uint32_t address, uint32_t value) {
    if (address >= kRegisterSpaceSize) fatal("GPU: register write outside the register space: 0x%05X", address);
    write_register(address >> 2, value);
}

// SET_*: [dword offset within the space, values...]
void set_registers(SpaceId id, uint32_t payload, uint32_t count) {
    Space& space = g_spaces[id];
    const bool bulk = pm4_bulk_enabled();
    if (bulk) {
        const uint32_t offset = rd32_plain(payload) & 0xFFFF;
        const uint32_t num = count > 1 ? count - 1 : 0;
        g_pm4_bulk_words += 1 + num;
        if (num == 0) return;
        const uint32_t max_words = (space.end - space.base) >> 2;
        if (offset >= max_words || num > max_words - offset) {
            const uint32_t bad_index = offset >= max_words ? offset : max_words;
            fatal("GPU: SET packet past the end of its register space (0x%05X)", space.base + bad_index * 4);
        }
        const bool shadowed = (g_shadow_enable & space.enable_bit) && space.shadow != 0;
        const uint8_t* src = guest<uint8_t>(payload + 4);
        const uint32_t reg_base = (space.base >> 2) + offset;
        if (!shadowed && !(g_log.enabled && g_log.record)) {
            uint32_t* dst = &g_regs->value[reg_base];
            for (uint32_t i = 0; i < num; ++i) {
                uint32_t raw;
                std::memcpy(&raw, src + i * 4, sizeof(raw));
                dst[i] = byteswap_value(raw);
            }
            note_reg_range(g_regs, reg_base << 2, (reg_base + num) << 2);
            return;
        }
        for (uint32_t i = 0; i < num; ++i) {
            uint32_t raw;
            std::memcpy(&raw, src + i * 4, sizeof(raw));
            const uint32_t value = byteswap_value(raw);
            write_register(reg_base + i, value);
            if (shadowed) wr32(space.shadow + (offset + i) * 4, value);
        }
        return;
    }
    const uint32_t offset = rd32(payload) & 0xFFFF;
    const bool shadowed = (g_shadow_enable & space.enable_bit) && space.shadow != 0;
    for (uint32_t i = 1; i < count; ++i) {
        const uint32_t index = offset + i - 1;
        const uint32_t address = space.base + index * 4;
        if (address >= space.end) fatal("GPU: SET packet past the end of its register space (0x%05X)", address);
        const uint32_t value = rd32(payload + i * 4);
        write_register(address >> 2, value);
        if (shadowed) wr32(space.shadow + index * 4, value);
    }
}

// LOAD_*: [address lo, address hi, (dword offset, count)...]. Names the
// shadow copy and loads the listed ranges from it.
void load_registers(SpaceId id, uint32_t payload, uint32_t count) {
    Space& space = g_spaces[id];
    const bool bulk = pm4_bulk_enabled();
    if (bulk) {
        space.shadow = rd32_plain(payload) & ~3u;
        ++g_pm4_bulk_words;
        if (!(g_load_control & space.enable_bit)) return;
        const uint32_t max_words = (space.end - space.base) >> 2;
        const bool log_regs = g_log.enabled && g_log.record;
        for (uint32_t i = 2; i + 1 < count; i += 2) {
            const uint32_t offset = rd32_plain(payload + i * 4) & 0xFFFF;
            const uint32_t num = rd32_plain(payload + (i + 1) * 4);
            g_pm4_bulk_words += 2 + num;
            if (num == 0) continue;
            if (offset >= max_words || num > max_words - offset) {
                const uint32_t bad_index = offset >= max_words ? offset : max_words;
                fatal("GPU: LOAD packet past the end of its register space (0x%05X)", space.base + bad_index * 4);
            }
            const uint8_t* src = guest<uint8_t>(space.shadow + offset * 4);
            const uint32_t reg_base = (space.base >> 2) + offset;
            if (!log_regs) {
                uint32_t* dst = &g_regs->value[reg_base];
                for (uint32_t j = 0; j < num; ++j) {
                    uint32_t raw;
                    std::memcpy(&raw, src + j * 4, sizeof(raw));
                    dst[j] = byteswap_value(raw);
                }
                note_reg_range(g_regs, reg_base << 2, (reg_base + num) << 2);
            } else {
                for (uint32_t j = 0; j < num; ++j) {
                    uint32_t raw;
                    std::memcpy(&raw, src + j * 4, sizeof(raw));
                    write_register(reg_base + j, byteswap_value(raw));
                }
            }
        }
        return;
    }
    space.shadow = rd32(payload) & ~3u;
    if (!(g_load_control & space.enable_bit)) return;
    for (uint32_t i = 2; i + 1 < count; i += 2) {
        const uint32_t offset = rd32(payload + i * 4) & 0xFFFF;
        const uint32_t num = rd32(payload + (i + 1) * 4);
        for (uint32_t j = 0; j < num; ++j) {
            const uint32_t address = space.base + (offset + j) * 4;
            if (address >= space.end) fatal("GPU: LOAD packet past the end of its register space (0x%05X)", address);
            write_register(address >> 2, rd32(space.shadow + (offset + j) * 4));
        }
    }
}

bool compare(uint32_t function, uint32_t value, uint32_t reference) {
    switch (function) {
    case 0: return true;
    case 1: return value < reference;
    case 2: return value <= reference;
    case 3: return value == reference;
    case 4: return value != reference;
    case 5: return value >= reference;
    case 6: return value > reference;
    default: return true;
    }
}

void execute(uint32_t address, uint32_t words, int depth);

// ---------------------------------------------------------------- retirement
// What the CPU can observe about GPU work (retired timestamps, end-of-pipe
// memory writes, finished frames) happens once that work has finished on
// the GPU, in command order, on a thread of its own; meanwhile the command
// processor goes on with the next commands, as the console's does.
struct Retirement {
    enum Kind : uint8_t { kTimestamp, kWrite32, kWrite64, kWriteClock, kFrame } kind;
    uint64_t done;     // the backend's completion value (Backend::flush)
    uint32_t address;
    uint64_t data;
};
std::mutex g_retire_mutex;
std::condition_variable g_retire_cv;
std::deque<Retirement> g_retire_queue;

void retire_later(const Retirement& r) {
    std::lock_guard lock(g_retire_mutex);
    g_retire_queue.push_back(r);
    g_retire_cv.notify_one();
}

void retire(uint64_t timestamp);
void retirement_main() {
    cafe_set_thread_name("gpu retire");
    if (cafe_bt_cp_ecore_enabled()) cafe_set_thread_qos("gpu retire", CafeThreadQos::kUtility, true);
    track_thread_cpu("gpu retire");
    for (;;) {
        Retirement r;
        {
            std::unique_lock lock(g_retire_mutex);
            g_retire_cv.wait(lock, [] { return !g_retire_queue.empty(); });
            r = g_retire_queue.front();
            g_retire_queue.pop_front();
        }
        g_backend->wait_for(r.done);
        g_backend->retired(r.done);
        switch (r.kind) {
        case Retirement::kTimestamp: retire(r.data); break;
        case Retirement::kWrite32: wr32(r.address, static_cast<uint32_t>(r.data)); break;
        case Retirement::kWrite64: wr64(r.address, r.data); break;
        case Retirement::kWriteClock: wr64(r.address, clock()); break;
        case Retirement::kFrame: frame_ready(); break;
        }
    }
}

void start_frame_log() {
    g_log.record = g_backend->needs_frame_log_data();
    if (!g_log.record) {
        g_log.complete = true; // the backend owns this frame's payload
        return;
    }
    if (!g_log.start) g_log.start = std::make_unique<Registers>();
    std::memcpy(g_log.start.get(), g_regs, sizeof(Registers));
    g_log.events.clear();
    g_log.data.assign(8, 0); // offset 0 means "no copied indices"
    g_log.complete = true;
}

// Renders the logged frame again, as extra frame `n`.
void replay_frame(uint32_t n) {
    static Registers* regs = new Registers{};
    std::memcpy(regs, g_log.start.get(), sizeof(Registers));
    g_backend->begin_replay(n);
    const uint8_t* data = g_log.data.data();
    const auto args = [&](const LogEvent& e) { return data + e.a; };
    for (const LogEvent& e : g_log.events) {
        switch (e.kind) {
        case LogEvent::kRegister:
            regs->value[e.a] = e.b;
            note_reg_range(regs, e.a << 2, (e.a + 1) << 2);
            break;
        case LogEvent::kDraw: {
            Draw draw;
            std::memcpy(&draw, args(e), sizeof(Draw));
            if (e.b != 0) draw.host_indices = data + e.b;
            g_backend->draw(*regs, draw);
            break;
        }
        case LogEvent::kClearColor: {
            const auto* c = reinterpret_cast<const ClearColorArgs*>(args(e));
            g_backend->clear_color(*regs, c->buffer, c->rgba);
            break;
        }
        case LogEvent::kClearDepth: {
            const auto* c = reinterpret_cast<const ClearDepthArgs*>(args(e));
            g_backend->clear_depth_stencil(*regs, c->buffer, c->flags, c->depth, c->stencil);
            break;
        }
        case LogEvent::kCopySurface: {
            const auto* c = reinterpret_cast<const CopySurfaceArgs*>(args(e));
            g_backend->copy_surface(c->src, c->src_level, c->src_slice, c->dst, c->dst_level, c->dst_slice);
            break;
        }
        case LogEvent::kResolve: {
            const auto* c = reinterpret_cast<const ResolveArgs*>(args(e));
            g_backend->resolve_color(c->src, c->dst, c->level, c->slice);
            break;
        }
        case LogEvent::kExpandDepth:
            g_backend->expand_depth(*reinterpret_cast<const gx2::DepthBuffer*>(args(e)));
            break;
        case LogEvent::kConvertDepth: {
            const auto* c = reinterpret_cast<const ConvertDepthArgs*>(args(e));
            g_backend->convert_depth(c->src, c->dst, c->level, c->slice);
            break;
        }
        case LogEvent::kDmaFill: {
            const auto* c = reinterpret_cast<const DmaFillArgs*>(args(e));
            g_backend->dma_fill(c->address, c->value, c->size);
            break;
        }
        case LogEvent::kCopyToScan: {
            const auto* c = reinterpret_cast<const CopyToScanArgs*>(args(e));
            g_backend->copy_to_scan_buffer(c->buffer, c->target);
            break;
        }
        }
    }
    g_backend->end_replay();
}

// Stream-out: a draw appends a vertex per index to each enabled buffer.
void advance_stream_out(uint32_t vertices) {
    if (!((*g_regs)[reg::VGT_STRMOUT_EN] & 1)) return;
    const uint32_t enabled = (*g_regs)[reg::VGT_STRMOUT_BUFFER_EN];
    for (uint32_t i = 0; i < 4; ++i) {
        if (!(enabled & (1u << i))) continue;
        const uint32_t stride = (*g_regs)[reg::VGT_STRMOUT_VTX_STRIDE_0 + i * 16];
        const uint32_t offset_register = reg::VGT_STRMOUT_BUFFER_OFFSET_0 + i * 16;
        set_register(offset_register, (*g_regs)[offset_register] + vertices * stride);
    }
}

void execute_packet(uint32_t opcode, uint32_t payload, uint32_t count, uint32_t header_address, int depth) {
    const bool bulk = pm4_bulk_enabled();
    const auto arg = [&](uint32_t i) { return pm4_rd32(payload + i * 4, bulk); };
    switch (opcode) {
    case pm4::kNop:
        break;
    case pm4::kContextControl:
        g_load_control = arg(0);
        g_shadow_enable = arg(1);
        break;
    case pm4::kSetConfigReg: set_registers(kConfig, payload, count); break;
    case pm4::kSetContextReg:
    case pm4::kSetAllContexts: set_registers(kContext, payload, count); break;
    case pm4::kSetAluConst: set_registers(kAlu, payload, count); break;
    case pm4::kSetBoolConst: set_registers(kBool, payload, count); break;
    case pm4::kSetLoopConst: set_registers(kLoop, payload, count); break;
    case pm4::kSetResource: set_registers(kResource, payload, count); break;
    case pm4::kSetSampler: set_registers(kSampler, payload, count); break;
    case pm4::kSetCtlConst: set_registers(kCtl, payload, count); break;
    case pm4::kLoadConfigReg: load_registers(kConfig, payload, count); break;
    case pm4::kLoadContextReg: load_registers(kContext, payload, count); break;
    case pm4::kLoadAluConst: load_registers(kAlu, payload, count); break;
    case pm4::kLoadBoolConst: load_registers(kBool, payload, count); break;
    case pm4::kLoadLoopConst: load_registers(kLoop, payload, count); break;
    case pm4::kLoadResource: load_registers(kResource, payload, count); break;
    case pm4::kLoadSampler: load_registers(kSampler, payload, count); break;
    case pm4::kLoadCtlConst: load_registers(kCtl, payload, count); break;

    case pm4::kIndirectBuffer:
    case pm4::kIndirectBufferPriv:
        // [address lo, address hi, size in dwords]
        if (depth >= 4) fatal("GPU: indirect buffers nested too deeply at 0x%08X", header_address);
        execute(arg(0) & ~3u, arg(2) & 0xFFFFF, depth + 1);
        break;

    case pm4::kIndexType:
        set_register(reg::VGT_DMA_INDEX_TYPE, arg(0));
        break;
    case pm4::kNumInstances:
        set_register(reg::VGT_DMA_NUM_INSTANCES, arg(0));
        break;
    case pm4::kDrawIndexAuto: {
        // [count, draw initiator]
        const Draw draw{Draw::kAuto, arg(0), 0, (*g_regs)[reg::VGT_DMA_NUM_INSTANCES], (arg(1) & (1u << 6)) != 0};
        g_log.op(LogEvent::kDraw, draw);
        dump_shaders(*g_regs);
        g_backend->draw(*g_regs, draw);
        advance_stream_out(draw.count * std::max<uint32_t>(draw.num_instances, 1));
        break;
    }
    case pm4::kDrawIndex2: {
        // [max indices, address lo, address hi, count, draw initiator]
        const Draw draw{Draw::kIndexBuffer, arg(3), arg(1), (*g_regs)[reg::VGT_DMA_NUM_INSTANCES], false};
        g_log.op(LogEvent::kDraw, draw);
        dump_shaders(*g_regs);
        g_backend->draw(*g_regs, draw);
        advance_stream_out(draw.count * std::max<uint32_t>(draw.num_instances, 1));
        break;
    }
    case pm4::kDrawIndexImmd: {
        // [count, draw initiator, indices...]
        const Draw draw{Draw::kImmediate, arg(0), payload + 8, (*g_regs)[reg::VGT_DMA_NUM_INSTANCES], false};
        if (g_log.enabled && g_log.record) {
            // The indices follow in the command buffer, which the title reuses.
            const uint32_t bytes = (count - 2) * 4;
            std::vector<uint8_t> indices(bytes);
            std::memcpy(indices.data(), guest<uint8_t>(payload + 8), bytes);
            const uint32_t at = g_log.store(indices.data(), bytes);
            g_log.op(LogEvent::kDraw, draw, at);
        }
        dump_shaders(*g_regs);
        g_backend->draw(*g_regs, draw);
        advance_stream_out(draw.count * std::max<uint32_t>(draw.num_instances, 1));
        break;
    }

    case pm4::kSurfaceSync:
        // [coherency control, size >> 8, base >> 8, poll interval]
        g_backend->invalidate(arg(2) << 8, arg(1) << 8, arg(0));
        break;
    case pm4::kEventWrite:
        // Cache flushes and pipeline events; the backend orders its own work.
        break;
    case pm4::kEventWriteEop: {
        // [event initiator, address lo, address hi (data/interrupt select), data lo, data hi]
        // Written once everything before it has finished.
        const uint32_t target = arg(1) & ~3u;
        switch (arg(2) >> 29) {
        case 1: retire_later({Retirement::kWrite32, g_backend->flush(), target, arg(3)}); break;
        case 2: retire_later({Retirement::kWrite64, g_backend->flush(), target, (uint64_t{arg(4)} << 32) | arg(3)}); break;
        case 3: retire_later({Retirement::kWriteClock, g_backend->flush(), target, 0}); break;
        default: break;
        }
        break;
    }
    case pm4::kMemWrite: {
        // [address lo, address hi (select), data lo, data hi]
        const uint32_t target = arg(0) & ~3u;
        const uint32_t select = arg(1);
        if (select & pm4::kMemWriteClock) {
            wr64(target, clock());
        } else if (select & pm4::kMemWriteData32) {
            wr32(target, arg(2));
        } else {
            wr64(target, (uint64_t{arg(3)} << 32) | arg(2));
        }
        break;
    }
    case pm4::kWaitRegMem: {
        // [function/space, address lo, address hi, reference, mask, poll interval]
        const uint32_t function = arg(0) & 7;
        if (!(arg(0) & (1u << 4))) break; // register space: nothing to wait for
        static const bool coalesce = [] {
            const char* e = std::getenv("NFS_COALESCE_SUBMIT");
            return e != nullptr && e[0] == '1';
        }();
        if (coalesce || pres_defer_flush_enabled()) {
            g_backend->flush();
            g_saw_wait = true;
        }
        const uint32_t target = arg(1) & ~3u;
        static const int max_us = [] {
            const char* e = std::getenv("NFS_WAIT_REG_MEM_US");
            return e ? std::clamp(std::atoi(e), 10, 5000) : 200;
        }();
        int sleep_us = 20;
        while (!compare(function, rd32(target) & arg(4), arg(3))) {
            std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
            if (sleep_us < max_us) sleep_us = std::min(sleep_us * 2, max_us);
        }
        break;
    }
    case pm4::kStrmoutBufferUpdate: {
        // [control, dst lo, dst hi, src lo, src hi]
        const uint32_t control = arg(0);
        const uint32_t buffer = (control >> 8) & 3;
        const uint32_t offset_register = reg::VGT_STRMOUT_BUFFER_OFFSET_0 + buffer * 16;
        if (control & 1) wr32(arg(1) & ~3u, (*g_regs)[offset_register]); // store filled size
        switch ((control >> 1) & 3) {
        case 0: set_register(offset_register, arg(3)); break;             // offset from packet
        case 2: set_register(offset_register, rd32(arg(3) & ~3u)); break; // offset from memory
        default: break;
        }
        break;
    }
    case pm4::kStrmoutBaseUpdate:
        break; // the base is also in VGT_STRMOUT_BUFFER_BASE_n
    case pm4::kCopyDw: {
        // [select, src lo, src hi, dst lo, dst hi]; memory -> register only
        const uint32_t select = arg(0);
        const uint32_t value = (select & 1) ? rd32(arg(1) & ~3u) : (*g_regs)[arg(1) << 2];
        if (select & 2) wr32(arg(3) & ~3u, value);
        else set_register(arg(3) << 2, value);
        break;
    }

    case pm4::kHleSwapBuffers:
        g_backend->swap();
        if (g_log.enabled) {
            // The replays read the frame's guest memory again: the title
            // learns the frame is done (and may reuse its buffers) after them.
            if (g_log.complete && g_backend->want_replays() && g_log.record) {
                for (uint32_t n = 1; n < g_backend->frames_per_frame(); ++n) replay_frame(n);
            }
            if (g_log.complete && g_log.record && g_backend->want_view_replay()) replay_frame(0);
            g_backend->frame_shown();
        }
        g_log.enabled = g_backend->logs_frames();
        if (g_log.enabled) start_frame_log();
        else g_log.complete = false;
        retire_later({Retirement::kFrame, g_backend->flush(), 0, 0});
        g_saw_swap = true;
        break;
    case pm4::kHleDmaFill:
        g_log.op(LogEvent::kDmaFill, DmaFillArgs{arg(0), arg(1), arg(2)});
        g_backend->dma_fill(arg(0), arg(1), arg(2));
        break;
    case pm4::kHleCpuWrote:
        g_backend->cpu_invalidated(arg(0), arg(1));
        break;
    case pm4::kHleCopyColorToScan:
        g_log.op(LogEvent::kCopyToScan, CopyToScanArgs{*guest<gx2::ColorBuffer>(payload + 4), arg(0)});
        g_backend->copy_to_scan_buffer(*guest<gx2::ColorBuffer>(payload + 4), arg(0));
        break;
    case pm4::kHleClearColor: {
        float rgba[4];
        for (int i = 0; i < 4; ++i) rgba[i] = std::bit_cast<float>(arg(i));
        g_log.op(LogEvent::kClearColor, ClearColorArgs{{rgba[0], rgba[1], rgba[2], rgba[3]}, *guest<gx2::ColorBuffer>(payload + 16)});
        g_backend->clear_color(*g_regs, *guest<gx2::ColorBuffer>(payload + 16), rgba);
        break;
    }
    case pm4::kHleClearDepthStencil:
        g_log.op(LogEvent::kClearDepth, ClearDepthArgs{arg(0), std::bit_cast<float>(arg(1)), arg(2),
                                                       *guest<gx2::DepthBuffer>(payload + 12)});
        g_backend->clear_depth_stencil(*g_regs, *guest<gx2::DepthBuffer>(payload + 12), arg(0),
                                       std::bit_cast<float>(arg(1)), arg(2));
        break;
    case pm4::kHleCopySurface: {
        const uint32_t dst = payload + sizeof(gx2::Surface) + 8;
        const uint32_t src_level = pm4_rd32(dst - 8, bulk), src_slice = pm4_rd32(dst - 4, bulk);
        const uint32_t dst_level = pm4_rd32(dst + sizeof(gx2::Surface), bulk);
        const uint32_t dst_slice = pm4_rd32(dst + sizeof(gx2::Surface) + 4, bulk);
        g_log.op(LogEvent::kCopySurface,
                 CopySurfaceArgs{*guest<gx2::Surface>(payload), src_level, src_slice, *guest<gx2::Surface>(dst),
                                 dst_level, dst_slice});
        g_backend->copy_surface(*guest<gx2::Surface>(payload), src_level, src_slice,
                                *guest<gx2::Surface>(dst), dst_level, dst_slice);
        break;
    }
    case pm4::kHleResolveColor: {
        const uint32_t dst = payload + sizeof(gx2::ColorBuffer);
        const uint32_t level = pm4_rd32(dst + sizeof(gx2::Surface), bulk);
        const uint32_t slice = pm4_rd32(dst + sizeof(gx2::Surface) + 4, bulk);
        g_log.op(LogEvent::kResolve, ResolveArgs{*guest<gx2::ColorBuffer>(payload), *guest<gx2::Surface>(dst),
                                                 level, slice});
        g_backend->resolve_color(*guest<gx2::ColorBuffer>(payload), *guest<gx2::Surface>(dst), level, slice);
        break;
    }
    case pm4::kHleExpandDepth:
        g_log.op(LogEvent::kExpandDepth, *guest<gx2::DepthBuffer>(payload));
        g_backend->expand_depth(*guest<gx2::DepthBuffer>(payload));
        break;
    case pm4::kHleConvertDepth: {
        const uint32_t dst = payload + sizeof(gx2::DepthBuffer);
        const uint32_t level = pm4_rd32(dst + sizeof(gx2::Surface), bulk);
        const uint32_t slice = pm4_rd32(dst + sizeof(gx2::Surface) + 4, bulk);
        g_log.op(LogEvent::kConvertDepth, ConvertDepthArgs{*guest<gx2::DepthBuffer>(payload), *guest<gx2::Surface>(dst),
                                                           level, slice});
        g_backend->convert_depth(*guest<gx2::DepthBuffer>(payload), *guest<gx2::Surface>(dst), level, slice);
        break;
    }

    default:
        fatal("GPU: unsupported PM4 packet, opcode 0x%02X with %u dwords at 0x%08X", opcode, count,
              header_address);
    }
}

void execute(uint32_t address, uint32_t words, int depth) {
    const bool bulk = pm4_bulk_enabled();
    uint32_t pos = 0;
    while (pos < words) {
        const uint32_t header_address = address + pos * 4;
        const uint32_t header = pm4_rd32(header_address, bulk);
        switch (header >> 30) {
        case 0: {
            // Type 0: consecutive register writes from a register index.
            const uint32_t count = ((header >> 16) & 0x3FFF) + 1;
            const uint32_t base = (header & 0xFFFF) << 2;
            if (bulk) {
                g_pm4_bulk_words += count;
                const uint32_t max_words = kRegisterSpaceSize >> 2;
                const uint32_t reg_base = base >> 2;
                if (reg_base >= max_words || count > max_words - reg_base) {
                    const uint32_t bad = reg_base >= max_words ? base : kRegisterSpaceSize;
                    fatal("GPU: register write outside the register space: 0x%05X", bad);
                }
                const uint8_t* src = guest<uint8_t>(header_address + 4);
                if (!(g_log.enabled && g_log.record)) {
                    uint32_t* dst = &g_regs->value[reg_base];
                    for (uint32_t i = 0; i < count; ++i) {
                        uint32_t raw;
                        std::memcpy(&raw, src + i * 4, sizeof(raw));
                        dst[i] = byteswap_value(raw);
                    }
                    note_reg_range(g_regs, reg_base << 2, (reg_base + count) << 2);
                } else {
                    for (uint32_t i = 0; i < count; ++i) {
                        uint32_t raw;
                        std::memcpy(&raw, src + i * 4, sizeof(raw));
                        write_register(reg_base + i, byteswap_value(raw));
                    }
                }
            } else {
                for (uint32_t i = 0; i < count; ++i) set_register(base + i * 4, rd32(header_address + 4 + i * 4));
            }
            pos += 1 + count;
            break;
        }
        case 2:
            pos += 1;
            break;
        case 3: {
            const uint32_t count = ((header >> 16) & 0x3FFF) + 1;
            if (pos + 1 + count > words) {
                fatal("GPU: PM4 packet 0x%08X at 0x%08X runs past the end of its command buffer", header,
                      header_address);
            }
            execute_packet((header >> 8) & 0xFF, header_address + 4, count, header_address, depth);
            pos += 1 + count;
            break;
        }
        default:
            fatal("GPU: invalid PM4 header 0x%08X at 0x%08X", header, header_address);
        }
    }
}

void retire(uint64_t timestamp) {
    os::KernelLock lock(os::kernel_mutex());
    g_retired = timestamp;
    os::wake(os::kWaitGpu);
}

// Time the command processor waited for commands (its thread's).
std::chrono::steady_clock::duration g_idle{};

void command_processor_main() {
    cafe_set_thread_name("gpu");
    if (cafe_bt_cp_ecore_enabled()) {
        cafe_set_thread_qos("gpu", CafeThreadQos::kUtility, true);
    } else {
        cafe_set_thread_qos("gpu", CafeThreadQos::kUserInteractive);
    }
    track_thread_cpu("gpu");
    static const bool coalesce = [] {
        const char* e = std::getenv("NFS_COALESCE_SUBMIT");
        return e != nullptr && e[0] == '1';
    }();
    const bool defer_flush = pres_defer_flush_enabled();
    std::vector<uint64_t> batch_ts;
    batch_ts.reserve(128);
    uint64_t defer_submits = 0, defer_flushes = 0, defer_forced = 0, defer_idle = 0;
    auto defer_last_log = std::chrono::steady_clock::now();
    const auto flush_batch = [&](bool forced, bool idle) {
        if (batch_ts.empty()) return;
        const bool n60_t = n60_times_enabled();
        const auto flush_t0 = n60_t ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const uint64_t done = g_backend->flush();
        if (n60_t) {
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - flush_t0).count();
            if (ns > 0) n60_times().cp_flush_ns.fetch_add(static_cast<uint64_t>(ns), std::memory_order_relaxed);
        }
        for (uint64_t ts : batch_ts) retire_later({Retirement::kTimestamp, done, 0, ts});
        if (defer_flush) {
            defer_submits += batch_ts.size();
            ++defer_flushes;
            if (forced) ++defer_forced;
            if (idle) ++defer_idle;
            const auto now = std::chrono::steady_clock::now();
            if (now - defer_last_log >= std::chrono::seconds(10)) {
                defer_last_log = now;
                std::fprintf(stderr,
                             "nfs: pres_defer_flush: submits=%llu flushes=%llu (%.1f submits/flush) forced=%llu idle=%llu\n",
                             static_cast<unsigned long long>(defer_submits),
                             static_cast<unsigned long long>(defer_flushes),
                             defer_flushes ? static_cast<double>(defer_submits) / defer_flushes : 0.0,
                             static_cast<unsigned long long>(defer_forced),
                             static_cast<unsigned long long>(defer_idle));
                defer_submits = defer_flushes = defer_forced = defer_idle = 0;
            }
        }
        batch_ts.clear();
    };
    for (;;) {
        Submission s;
        bool need_forced_flush = false;
        bool need_idle_flush = false;
        {
            std::unique_lock lock(g_queue_mutex);
            if (g_queue.empty()) {
                if (defer_flush && !batch_ts.empty()) {
                    const uint64_t last_ts = batch_ts.back();
                    if (g_flush_requested_ts > 0 && g_flush_requested_ts <= last_ts) {
                        g_flush_requested_ts = 0;
                        need_forced_flush = true;
                    } else {
                        const auto begin = std::chrono::steady_clock::now();
                        g_queue_cv.wait_for(lock, std::chrono::milliseconds(2), [&] {
                            return !g_queue.empty() || (g_flush_requested_ts > 0 && g_flush_requested_ts <= last_ts);
                        });
                        const auto dt = std::chrono::steady_clock::now() - begin;
                        g_idle += dt;
                        if (n60_times_enabled()) {
                            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count();
                            if (ns > 0) n60_times().cp_idle_ns.fetch_add(static_cast<uint64_t>(ns), std::memory_order_relaxed);
                        }
                        if (g_queue.empty()) {
                            if (g_flush_requested_ts > 0) {
                                g_flush_requested_ts = 0;
                                need_forced_flush = true;
                            } else {
                                need_idle_flush = true;
                            }
                        }
                    }
                } else {
                    const auto begin = std::chrono::steady_clock::now();
                    g_queue_cv.wait(lock, [] { return !g_queue.empty(); });
                    const auto dt = std::chrono::steady_clock::now() - begin;
                    g_idle += dt;
                    if (n60_times_enabled()) {
                        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count();
                        if (ns > 0) n60_times().cp_idle_ns.fetch_add(static_cast<uint64_t>(ns), std::memory_order_relaxed);
                    }
                }
            }
            if (!need_forced_flush && !need_idle_flush) {
                s = g_queue.front();
                g_queue.pop_front();
            }
        }
        if (need_forced_flush || need_idle_flush) {
            flush_batch(need_forced_flush, need_idle_flush);
            continue;
        }
        if (!defer_flush) batch_ts.clear();
        for (;;) {
            {
                std::vector<PendingWrite> written;
                {
                    std::lock_guard lock(g_written_mutex);
                    written.swap(g_written);
                }
                for (const auto& w : written) {
                    if (w.textures_only) g_backend->textures_dirty(w.address, w.size);
                    else g_backend->cpu_wrote(w.address, w.size);
                }
            }
            g_saw_swap = false;
            g_saw_wait = false;
            if (pm4_bulk_enabled()) {
                std::atomic_thread_fence(std::memory_order_acquire);
                ++g_pm4_bulk_submissions;
                log_pm4_bulk_stats();
            }
            const bool n60_t = n60_times_enabled();
            const auto exec_t0 = n60_t ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            execute(s.buffer, s.words, 0);
            if (n60_t) {
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - exec_t0).count();
                if (ns > 0) n60_times().cp_exec_ns.fetch_add(static_cast<uint64_t>(ns), std::memory_order_relaxed);
                n60_times().cp_submits.fetch_add(1, std::memory_order_relaxed);
            }
            batch_ts.push_back(s.timestamp);
            if (defer_flush) {
                if (g_saw_swap || g_saw_wait) {
                    flush_batch(false, false);
                    break;
                }
                bool forced_now = false;
                {
                    std::lock_guard lock(g_queue_mutex);
                    if (g_flush_requested_ts > 0 && g_flush_requested_ts <= s.timestamp) {
                        g_flush_requested_ts = 0;
                        forced_now = true;
                    } else if (!g_queue.empty()) {
                        s = g_queue.front();
                        g_queue.pop_front();
                        continue;
                    }
                }
                if (forced_now) flush_batch(true, false);
                break;
            }
            if (!coalesce || g_saw_swap || g_saw_wait || batch_ts.size() >= 32) break;
            std::unique_lock lock(g_queue_mutex);
            // NFS_COALESCE_WAIT_US=n (Metal study, opt-in): mid-frame, wait up to n us for the game's next
            // submission instead of committing at once (a commit ends the open render pass: the G-buffer was cut
            // in two, ~80 MB stored and reloaded per frame on the M1).
            static const auto linger = std::chrono::microseconds([] {
                const char* e = std::getenv("NFS_COALESCE_WAIT_US");
                return e ? std::clamp(std::atoi(e), 0, 20000) : 0;
            }());
            if (g_queue.empty() && linger.count() > 0) g_queue_cv.wait_for(lock, linger, [] { return !g_queue.empty(); });
            if (g_queue.empty()) break;
            s = g_queue.front();
            g_queue.pop_front();
        }
        if (!defer_flush) flush_batch(false, false);
    }
}

} // namespace

void start_display();

void start() {
    std::call_once(g_started, [] {
        g_regs = new Registers{};
        // TTT2_GPU=null renders nothing (headless); otherwise Vulkan in the window.
        const char* choice = std::getenv("TTT2_GPU");
#ifdef __APPLE__
        if (host::window_open() && choice && std::strcmp(choice, "metal") == 0) g_backend = make_metal_backend();
        else
#endif
        if (host::window_open() && !(choice && std::strcmp(choice, "null") == 0)) g_backend = make_vulkan_backend();
        else g_backend = make_null_backend();
        std::fprintf(stderr, "ttt2: GPU backend: %s\n", g_backend->name());
        g_log.enabled = g_backend->frames_per_frame() > 1;
        g_log.record = g_backend->needs_frame_log_data();
        std::thread(command_processor_main).detach();
        std::thread(retirement_main).detach();
        start_display();
    });
}

double take_idle_seconds() {
    const double seconds = std::chrono::duration<double>(g_idle).count();
    g_idle = {};
    return seconds;
}

uint64_t submit(uint32_t buffer, uint32_t words) {
    std::lock_guard lock(g_queue_mutex);
    const uint64_t timestamp = ++g_submitted;
    g_queue.push_back({buffer, words, timestamp});
    g_queue_cv.notify_one();
    return timestamp;
}

uint64_t last_submitted_timestamp() {
    std::lock_guard lock(g_queue_mutex);
    return g_submitted;
}

uint64_t retired_timestamp() {
    os::KernelLock lock(os::kernel_mutex());
    return g_retired;
}

bool n60_times_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_N60_TIMES");
        const bool enabled = v != nullptr && v[0] == '1';
        if (enabled) std::fprintf(stderr, "nfs: n60_times: NFS_N60_TIMES=1 active\n");
        return enabled;
    }();
    return on;
}

N60Times& n60_times() {
    static N60Times t;
    return t;
}

bool wait_timestamp(uint64_t timestamp, uint64_t timeout_ns) {
    const bool timed = n60_times_enabled();
    const auto t0 = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (pres_defer_flush_enabled()) {
        std::lock_guard qlock(g_queue_mutex);
        if (timestamp > g_flush_requested_ts) g_flush_requested_ts = timestamp;
        g_queue_cv.notify_one();
    }
    os::KernelLock lock(os::kernel_mutex());
    const bool ok = os::wait_until_for(lock, os::kWaitGpu, timeout_ns, [&] { return g_retired >= timestamp; });
    if (timed) {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count();
        if (ns > 0) n60_times().gpu_ts_wait_ns.fetch_add(static_cast<uint64_t>(ns), std::memory_order_relaxed);
    }
    return ok;
}

uint64_t clock() { return cafe_ppc_timebase(); }

namespace {
std::atomic<uint32_t> g_cpu_read_targets{0};
} // namespace

void set_cpu_read_targets(uint32_t bytes) { g_cpu_read_targets.store(bytes, std::memory_order_relaxed); }

uint32_t cpu_read_targets() { return g_cpu_read_targets.load(std::memory_order_relaxed); }

namespace {
struct GpuOnlyRange {
    std::atomic<uint32_t> begin{0};
    std::atomic<uint32_t> end{0};
};
constexpr size_t kMaxGpuOnlyRanges = 128;
GpuOnlyRange g_gpu_only_ranges[kMaxGpuOnlyRanges];
std::atomic<size_t> g_gpu_only_count{0};
} // namespace

void register_gpu_only_target_range(uint32_t address, uint32_t size) {
    if (size == 0) return;
    const uint32_t end = static_cast<uint32_t>(std::min<uint64_t>(uint64_t{address} + size, 0xFFFFFFFFu));
    const size_t n = g_gpu_only_count.load(std::memory_order_acquire);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t b = g_gpu_only_ranges[i].begin.load(std::memory_order_relaxed);
        if (b == address) {
            uint32_t cur_end = g_gpu_only_ranges[i].end.load(std::memory_order_relaxed);
            while (end > cur_end &&
                   !g_gpu_only_ranges[i].end.compare_exchange_weak(cur_end, end, std::memory_order_release)) {}
            return;
        }
    }
    if (n >= kMaxGpuOnlyRanges) return;
    const size_t slot = g_gpu_only_count.fetch_add(1, std::memory_order_acq_rel);
    if (slot >= kMaxGpuOnlyRanges) {
        g_gpu_only_count.store(kMaxGpuOnlyRanges, std::memory_order_release);
        return;
    }
    g_gpu_only_ranges[slot].end.store(end, std::memory_order_relaxed);
    g_gpu_only_ranges[slot].begin.store(address, std::memory_order_release);
}

bool is_gpu_only_target_range(uint32_t address, uint32_t size) {
    if (size == 0) return false;
    const uint64_t req_end = uint64_t{address} + size;
    const size_t n = std::min(g_gpu_only_count.load(std::memory_order_acquire), kMaxGpuOnlyRanges);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t b = g_gpu_only_ranges[i].begin.load(std::memory_order_acquire);
        if (b == 0) continue;
        const uint32_t e = g_gpu_only_ranges[i].end.load(std::memory_order_relaxed);
        if (address >= b && req_end <= e) return true;
    }
    return false;
}

void cpu_wrote(uint32_t address, uint32_t size) {
    if (size == 0) return;
    if (static const char* ts = std::getenv("NFS_TRACE_SRC"); ts && static_cast<uint32_t>(std::strtoul(ts, nullptr, 16)) == address) {
        static int n = 0;
        if (n++ < 5) std::fprintf(stderr, "sidewrite %08X %u bytes (out-of-band cpu_wrote)%c", address, size, 10);
    }
    std::lock_guard lock(g_written_mutex);
    g_written.push_back({address, size, false});
}

void textures_dirty(uint32_t address, uint32_t size) {
    static const bool off = std::getenv("NFS_TEX_DIRTY_OFF") != nullptr;
    if (off || size == 0) return;
    std::lock_guard lock(g_written_mutex);
    g_written.push_back({address, size, true});
}

} // namespace cafe::gpu
