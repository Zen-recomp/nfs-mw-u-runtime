// dmae: the DMA engine. Transfers complete at once here, so every returned
// timestamp has already retired.
//
// The engine is little-endian: a copy without swapping moves bytes as they
// are; swap modes reverse each 16- or 32-bit unit. A fill stores the value
// as the CPU would, so the title reads back what it passed.

#include "kernel.h"

#include "gpu/gpu.h"
#include "gpu/latte.h"
#include "gx2/internal.h"

#include "host/thread_name.h"
#include "cafe/export.h"
#include "cafe/ppc_ops.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>

extern "C" uint64_t cafe_ppc_timebase(void);

namespace cafe::os {
namespace {

enum Endian : uint32_t { kNone = 0, kSwap16 = 1, kSwap32 = 2, kSwap64 = 3 };

std::atomic<uint64_t> g_retired{0};

uint64_t complete() {
    const uint64_t timestamp = cafe_ppc_timebase();
    g_retired.store(timestamp);
    return timestamp;
}

// DMAECopyMem(dst, src, size in 32-bit words, endian swap)
uint64_t DMAECopyMem(GuestAddress dst, GuestAddress src, uint32_t words, uint32_t endian) {
    uint8_t* out = dst.as<uint8_t>();
    const uint8_t* in = src.as<uint8_t>();
    const size_t bytes = size_t{words} * 4;
    static const bool trace = std::getenv("NFS_TRACE_DMAE") != nullptr;
    if (trace) std::fprintf(stderr, "dmae: copy %08X <- %08X %zu bytes endian %u%c", dst.value, src.value, bytes, endian, 10);
    switch (endian) {
    case kSwap16:
        for (size_t i = 0; i < bytes; i += 2) {
            const uint8_t a = in[i], b = in[i + 1];
            out[i] = b;
            out[i + 1] = a;
        }
        break;
    case kSwap32:
        for (size_t i = 0; i < bytes; i += 4) {
            uint32_t v;
            std::memcpy(&v, in + i, 4);
            v = __builtin_bswap32(v);
            std::memcpy(out + i, &v, 4);
        }
        break;
    case kSwap64:
        for (size_t i = 0; i + 8 <= bytes; i += 8) {
            uint64_t v;
            std::memcpy(&v, in + i, 8);
            v = __builtin_bswap64(v);
            std::memcpy(out + i, &v, 8);
        }
        break;
    default:
        std::memmove(out, in, bytes);
        break;
    }
    ppc::resv::invalidate_range(dst.value, static_cast<uint32_t>(bytes));
    gpu::cpu_wrote(dst.value, static_cast<uint32_t>(bytes));
    return complete();
}

bool bt_dmae_enabled() {
    static const bool on = [] {
        const bool enabled = cafe_bt_option("NFS_BT_DMAE");
        if (enabled) {
            std::fprintf(stderr, "nfs: bt_dmae: NFS_BT_DMAE=1 active (SIMD fill + GPU-only target CPU-write elision)\n");
        }
        return enabled;
    }();
    return on;
}

void record_bt_dmae(uint32_t bytes, bool skipped_gpu) {
    static std::atomic<uint64_t> skip_bytes{0}, fast_bytes{0}, skip_calls{0}, fast_calls{0};
    static std::atomic<int64_t> last_ms{0};
    if (skipped_gpu) {
        skip_bytes.fetch_add(bytes, std::memory_order_relaxed);
        skip_calls.fetch_add(1, std::memory_order_relaxed);
    } else {
        fast_bytes.fetch_add(bytes, std::memory_order_relaxed);
        fast_calls.fetch_add(1, std::memory_order_relaxed);
    }
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t prev = last_ms.load(std::memory_order_relaxed);
    if ((prev == 0 || now_ms - prev >= 10000) &&
        last_ms.compare_exchange_strong(prev, now_ms, std::memory_order_relaxed)) {
        std::fprintf(stderr, "nfs: bt_dmae: skipped_gpu=%.1f MB (%llu calls) fast_fill=%.1f MB (%llu calls)\n",
                     static_cast<double>(skip_bytes.load(std::memory_order_relaxed)) / 1e6,
                     static_cast<unsigned long long>(skip_calls.load(std::memory_order_relaxed)),
                     static_cast<double>(fast_bytes.load(std::memory_order_relaxed)) / 1e6,
                     static_cast<unsigned long long>(fast_calls.load(std::memory_order_relaxed)));
    }
}

void fast_fill_be32(uint8_t* dst, uint32_t value, uint32_t words) {
    const size_t bytes = size_t{words} * 4;
    if (bytes == 0) return;
    const uint8_t b0 = static_cast<uint8_t>(value & 0xFFu);
    if (value == uint32_t{b0} * 0x01010101u) {
        std::memset(dst, b0, bytes);
        return;
    }
    const uint32_t be_val = __builtin_bswap32(value);
#ifdef __APPLE__
    memset_pattern4(dst, &be_val, bytes);
#else
    const uint64_t pair = (uint64_t{be_val} << 32) | be_val;
    size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
        std::memcpy(dst + i, &pair, 8);
    }
    if (i + 4 <= bytes) {
        std::memcpy(dst + i, &be_val, 4);
    }
#endif
}

// DMAEFillMem(dst, 32-bit value, size in 32-bit words)
uint64_t DMAEFillMem(GuestAddress dst, uint32_t value, uint32_t words) {
    static const bool trace = std::getenv("NFS_TRACE_DMAE") != nullptr;
    const uint32_t bytes = words * 4;
    if (trace && bytes >= 0x100000) std::fprintf(stderr, "dmae: fill %08X value %08X %u bytes%c", dst.value, value, bytes, 10);
    // NFS probe: the GPU side follows in command order (render targets in the range take the value too).
    static const bool old_way = std::getenv("NFS_DMA_FILL_SIDE") != nullptr;
    static const bool no_dma_clear = std::getenv("NFS_METAL_NO_DMA_CLEAR") != nullptr;
    const bool use_hle = !old_way && gx2::initialized();
    if (bt_dmae_enabled()) {
        // Large GPU-only render target clears (G-buffer, light buffers, shadow maps):
        // kHleDmaFill marks the Metal target pending_clear on the GPU, so writing megabytes
        // to guest RAM and walking reservation granules on MAIN is dead work.
        if (use_hle && !no_dma_clear && bytes >= 65536u && gpu::is_gpu_only_target_range(dst.value, bytes)) {
            record_bt_dmae(bytes, true);
            gx2::ApiLock lock;
            gx2::HlePacket(cafe::latte::pm4::kHleDmaFill).u32(dst.value).u32(value).u32(bytes).write();
            return complete();
        }
        fast_fill_be32(dst.as<uint8_t>(), value, words);
        ppc::resv::invalidate_range(dst.value, bytes);
        record_bt_dmae(bytes, false);
        if (use_hle) {
            gx2::ApiLock lock;
            gx2::HlePacket(cafe::latte::pm4::kHleDmaFill).u32(dst.value).u32(value).u32(bytes).write();
        } else {
            gpu::cpu_wrote(dst.value, bytes);
        }
        return complete();
    }
    be<uint32_t>* out = dst.as<be<uint32_t>>();
    for (uint32_t i = 0; i < words; ++i) out[i] = value;
    ppc::resv::invalidate_range(dst.value, bytes);
    if (use_hle) {
        gx2::ApiLock lock;
        gx2::HlePacket(cafe::latte::pm4::kHleDmaFill).u32(dst.value).u32(value).u32(bytes).write();
    } else {
        gpu::cpu_wrote(dst.value, bytes);
    }
    return complete();
}

bool DMAEWaitDone(uint64_t) { return true; }

uint64_t DMAEGetRetiredTimeStamp() { return g_retired.load(); }
uint64_t DMAEGetLastSubmittedTimeStamp() { return g_retired.load(); }

} // namespace

CAFE_EXPORT(dmae, DMAECopyMem, DMAECopyMem);
CAFE_EXPORT(dmae, DMAEFillMem, DMAEFillMem);
CAFE_EXPORT(dmae, DMAEWaitDone, DMAEWaitDone);
CAFE_EXPORT(dmae, DMAEGetRetiredTimeStamp, DMAEGetRetiredTimeStamp);
CAFE_EXPORT(dmae, DMAEGetLastSubmittedTimeStamp, DMAEGetLastSubmittedTimeStamp);

} // namespace cafe::os
