// zlib125.rpl for the NFS MW U probe: the guest's z_stream (32-bit, big-endian) is mirrored into a
// host z_stream for each call. Host zlib owns the inflate state; the guest's `state` field holds a
// non-zero token so the game sees an initialised stream.
#include "cafe/export.h"
#include "cafe/ppc_ops.h"
#include "cafe/runtime.h"
#include "gpu/gpu.h"
#include "os/guest_lock.h"
#include "os/kernel.h"

#include <zlib.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>

using namespace cafe;

namespace {

// Guest z_stream offsets.
enum : uint32_t {
    kNextIn = 0x00, kAvailIn = 0x04, kTotalIn = 0x08, kNextOut = 0x0C, kAvailOut = 0x10,
    kTotalOut = 0x14, kMsg = 0x18, kState = 0x1C, kDataType = 0x2C, kAdler = 0x30,
};

uint32_t rd(uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(guest_pointer(a))); }
void wr(uint32_t a, uint32_t v) { *reinterpret_cast<uint32_t*>(guest_pointer(a)) = __builtin_bswap32(v); }

struct StreamEntry {
    z_stream strm{};
    std::mutex mu;
    ~StreamEntry() { inflateEnd(&strm); }
};

// NFS_ZLIB_STATE_KEY=1: key host z_stream entries by a unique token stored in
// guest z_stream->state (+0x1C) rather than by the guest address `g` of z_stream.
// EA's bundle decompressor (sub_02CFDFA8) copies z_stream out to persistent job
// memory, frees its temporary MEMAllocFromDefaultHeapEx buffer, and resumes
// inflate() later in a newly allocated buffer at a different address.
bool state_key_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("NFS_ZLIB_STATE_KEY");
        return e == nullptr || e[0] != '0'; // default ON (three-core crash fix, 2026-12-07); =0 = old address keying
    }();
    return on;
}

std::mutex g_lock;
std::map<uint32_t, std::shared_ptr<StreamEntry>> g_streams;
uint32_t g_next_token = 0x5A110001u;
std::atomic<uint32_t> g_init_collisions{0};
std::atomic<uint32_t> g_inflate_misses{0};

uint32_t alloc_token_locked() {
    for (;;) {
        const uint32_t t = g_next_token++;
        if (t == 0u || t == 0x5A11B00Bu) continue;
        if (g_streams.find(t) == g_streams.end()) return t;
    }
}

std::shared_ptr<StreamEntry> stream_of(uint32_t key) {
    std::lock_guard<std::mutex> l(g_lock);
    auto it = g_streams.find(key);
    return it == g_streams.end() ? nullptr : it->second;
}

void load(uint32_t g, z_stream& s) {
    const uint32_t in = rd(g + kNextIn), out = rd(g + kNextOut);
    s.next_in = in ? guest_pointer(in) : nullptr;
    s.avail_in = rd(g + kAvailIn);
    s.next_out = out ? guest_pointer(out) : nullptr;
    s.avail_out = rd(g + kAvailOut);
}

void store(uint32_t g, const z_stream& s) {
    if (s.next_in) wr(g + kNextIn, static_cast<uint32_t>(s.next_in - guest_pointer(0)));
    wr(g + kAvailIn, s.avail_in);
    wr(g + kTotalIn, static_cast<uint32_t>(s.total_in));
    if (s.next_out) wr(g + kNextOut, static_cast<uint32_t>(s.next_out - guest_pointer(0)));
    wr(g + kAvailOut, s.avail_out);
    wr(g + kTotalOut, static_cast<uint32_t>(s.total_out));
    wr(g + kMsg, 0);
    wr(g + kDataType, static_cast<uint32_t>(s.data_type));
    wr(g + kAdler, static_cast<uint32_t>(s.adler));
}

int32_t init(uint32_t g, int window_bits) {
    auto entry = std::make_shared<StreamEntry>();
    load(g, entry->strm);
    const int r = inflateInit2(&entry->strm, window_bits);
    if (r != Z_OK) return r;
    entry->strm.total_in = entry->strm.total_out = 0;
    store(g, entry->strm);
    uint32_t token = 0x5A11B00Bu; // legacy constant token: "initialised"
    {
        std::lock_guard<std::mutex> l(g_lock);
        if (state_key_enabled()) {
            token = alloc_token_locked();
            g_streams[token] = std::move(entry);
        } else {
            if (g_streams.find(g) != g_streams.end()) {
                const uint32_t n = g_init_collisions.fetch_add(1, std::memory_order_relaxed);
                if (n < 16u) {
                    const os::Thread* self = os::current_thread();
                    std::fprintf(stderr, "nfs-zlib: init COLLISION g=%08X active=%zu thr=%08X\n",
                                 g, g_streams.size(), self ? self->guest : 0u);
                }
            }
            g_streams[g] = std::move(entry);
        }
    }
    wr(g + kState, token);
    return Z_OK;
}

} // namespace

// inflateInit_(strm, version, stream_size)
CAFE_EXPORT_RAW(zlib125, inflateInit_) { ctx.r[3] = static_cast<uint32_t>(init(ctx.r[3], MAX_WBITS)); }
// inflateInit2_(strm, windowBits, version, stream_size)
CAFE_EXPORT_RAW(zlib125, inflateInit2_) {
    ctx.r[3] = static_cast<uint32_t>(init(ctx.r[3], static_cast<int32_t>(ctx.r[4])));
}
// inflate(strm, flush)
CAFE_EXPORT_RAW(zlib125, inflate) {
    const uint32_t g = ctx.r[3];
    const uint32_t state_tok = rd(g + kState);
    const bool by_state = state_key_enabled();
    std::shared_ptr<StreamEntry> entry = stream_of(by_state ? state_tok : g);
    if (!entry) {
        const uint32_t n = g_inflate_misses.fetch_add(1, std::memory_order_relaxed);
        if (n < 32u) {
            size_t active = 0;
            {
                std::lock_guard<std::mutex> l(g_lock);
                active = g_streams.size();
            }
            const os::Thread* self = os::current_thread();
            std::fprintf(stderr, "nfs-zlib: inflate MISS g=%08X state=%08X mode=%s active=%zu thr=%08X\n",
                         g, state_tok, by_state ? "state" : "addr", active, self ? self->guest : 0u);
        }
        ctx.r[3] = static_cast<uint32_t>(Z_STREAM_ERROR);
        return;
    }
    std::lock_guard<std::mutex> stream_guard(entry->mu);
    z_stream* s = &entry->strm;
    load(g, *s);
    const uint32_t out_addr = rd(g + kNextOut);
    const uint32_t out_avail = s->avail_out;
    // Release the guest lock during pure host zlib decompression so MAIN, physics,
    // and audio keep running while Load Thread unpacks world chunks.
    static const bool io_unlock = [] {
        const char* e = std::getenv("NFS_IO_UNLOCK_ZLIB") ? std::getenv("NFS_IO_UNLOCK_ZLIB") : std::getenv("NFS_IO_UNLOCK");
        // Default: on only with the single guest lock. With per-core locks (g100) releasing here lets the
        // game's cross-core races through (PC: guest memory faults in 8-130 s; 2026-12-06 bisect).
        if (e == nullptr) return os::glock::is_single_lock();
        return e[0] != '0';
    }();
    const os::Thread* self = os::current_thread();
    const bool can_unlock = io_unlock && !(self && self->interrupts_disabled);
    const int glock_depth = can_unlock ? os::glock::release_all() : 0;
    std::unique_lock<std::mutex> reloc_lock(os::glock::reloc_io_mutex(), std::defer_lock);
    if (os::glock::reloc_guard_enabled()) reloc_lock.lock();
    const int r = ::inflate(s, static_cast<int>(ctx.r[4]));
    if (reloc_lock.owns_lock()) reloc_lock.unlock();
    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (glock_depth > 0) os::glock::acquire_n(glock_depth, os::glock::Site::kIoUnlock);
    store(g, *s);
    if (out_addr && out_avail > s->avail_out) {
        ppc::resv::invalidate_range(out_addr, out_avail - s->avail_out);
        gpu::textures_dirty(out_addr, out_avail - s->avail_out);
    }
    ctx.r[3] = static_cast<uint32_t>(r);
}
// inflateEnd(strm)
CAFE_EXPORT_RAW(zlib125, inflateEnd) {
    const uint32_t g = ctx.r[3];
    const uint32_t key = state_key_enabled() ? rd(g + kState) : g;
    std::shared_ptr<StreamEntry> removed;
    {
        std::lock_guard<std::mutex> l(g_lock);
        if (auto it = g_streams.find(key); it != g_streams.end()) {
            removed = std::move(it->second);
            g_streams.erase(it);
        }
    }
    wr(g + kState, 0);
    ctx.r[3] = Z_OK;
}
