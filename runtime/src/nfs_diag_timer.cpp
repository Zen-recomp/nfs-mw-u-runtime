// Diagnostic (NFS probe): the game's frame-pacing wait sub_02CA0B3C(timer r3, ...) busy-waits on
// OSGetSystemTime until the timer's target. NFS_DIAG_TIMER=1 prints the timer object on calls.
#include "cafe/ppc_ops.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>

extern "C" void sub_02CA0B3C_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
void nfs_true60_clock_wait(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

PPC_FUNC(sub_02CA0B3C) {
    static const bool on = std::getenv("NFS_DIAG_TIMER") != nullptr;
    static std::atomic<uint64_t> calls{0};
    if (on) {
        const uint64_t n = calls++;
        if (n < 8 || n % 150 == 0) {
            const uint32_t t = ctx.r[3];
            std::fprintf(stderr, "timer call %llu obj %08X r4 %08X r5 %08X r6 %08X lr %08X:", (unsigned long long)n, t,
                         ctx.r[4], ctx.r[5], ctx.r[6], ctx.lr);
            for (uint32_t o = 0; o < 0x3C; o += 4)
                std::fprintf(stderr, " %08X", __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + t + o)));
            std::fputc('\n', stderr);
        }
    }
    nfs_true60_clock_wait(ctx, base); // (calls sub_02CA0B3C_orig; NFS_TRUE60_DIAG step counts)
}
