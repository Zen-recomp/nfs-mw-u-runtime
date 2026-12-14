// Diagnostic (NFS probe): log every call of the game's relocation fixup sub_02CA4430 (adds base r4 to
// pointer fields of the object at r3). A repeated r3 = the same object relocated twice. NFS_DIAG_RELOC=1.
#include "cafe/ppc_ops.h"
#include "os/kernel.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>

extern "C" void sub_02CA4430_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_02CE4B14_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {
uint32_t be32(uint8_t* base, uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); }
std::mutex g_log;

// NFS_N60L_SPLIT_JOB1=1: if a worker on lock 2 ever enters bundle relocation/fixup,
// temporarily migrate to lock 0 (releasing lock 2 first -> no deadlock) so relocation
// remains serialized with MAIN and RWAC.
struct RelocLock0Guard {
    int saved_lock = -1;
    RelocLock0Guard() {
        using namespace cafe::os;
        if (glock::split_job1_enabled() && glock::enabled() && glock::t_lock == 2 && glock::held() &&
            !(current_thread() && current_thread()->interrupts_disabled)) {
            saved_lock = glock::t_lock;
            const int depth = glock::release_all();
            glock::t_lock = 0;
            glock::acquire_n(depth, glock::Site::kRelocGuard);
            glock::record_split_job1_reloc();
        }
    }
    ~RelocLock0Guard() {
        using namespace cafe::os;
        if (saved_lock >= 0) {
            const int depth = glock::release_all();
            glock::t_lock = saved_lock;
            glock::acquire_n(depth, glock::Site::kRelocGuard);
        }
    }
    RelocLock0Guard(const RelocLock0Guard&) = delete;
    RelocLock0Guard& operator=(const RelocLock0Guard&) = delete;
};
}

PPC_FUNC(sub_02CA4430) {
    RelocLock0Guard lock0_guard;
    static const bool on = std::getenv("NFS_DIAG_RELOC") != nullptr;
    if (!on) { sub_02CA4430_orig(ctx, base); return; }
    const uint32_t obj = ctx.r[3], delta = ctx.r[4], lr = ctx.lr;
    const uint32_t a4 = be32(base, obj + 4), a12 = be32(base, obj + 12);
    const uint32_t thread = cafe::os::current_thread() ? cafe::os::current_thread()->guest : 0;
    {
        std::lock_guard<std::mutex> l(g_log);
        std::fprintf(stderr, "pre obj=%08X delta=%08X w0=%08X w1=%08X w2=%08X w3=%08X w4=%08X\n", obj, delta, be32(base, obj),
                     a4, be32(base, obj + 8), a12, be32(base, obj + 16));
        std::fprintf(stderr, "dump %08X:", obj);
        for (uint32_t o = 0; o < 0x40; o += 4) std::fprintf(stderr, " %08X", be32(base, obj + o));
        const uint32_t p = be32(base, obj + 32);
        std::fprintf(stderr, " | +32=%08X", p);
        if (p) for (uint32_t o = 0; o < 0x10; o += 4) std::fprintf(stderr, " %08X", be32(base, obj + p + o));
        std::fputc('\n', stderr);
    }
    sub_02CA4430_orig(ctx, base);
    std::lock_guard<std::mutex> l(g_log);
    std::fprintf(stderr, "reloc obj=%08X delta=%08X thr=%08X lr=%08X +4:%08X->%08X +12:%08X->%08X\n", obj, delta,
                 thread, lr, a4, be32(base, obj + 4), a12, be32(base, obj + 12));
}

// NFS_RELOC_GUARD=1: serialize bundle relocation (sub_02CE4B14) against active FSReadFile/inflate
// without holding glock while waiting (prevents deadlock across all NFS_LOCK_SPLIT modes).
PPC_FUNC(sub_02CE4B14) {
    RelocLock0Guard lock0_guard;
    if (!cafe::os::glock::reloc_guard_enabled()) {
        sub_02CE4B14_orig(ctx, base);
        return;
    }
    std::unique_lock<std::mutex> lock(cafe::os::glock::reloc_io_mutex(), std::defer_lock);
    if (!lock.try_lock()) {
        const int depth = cafe::os::glock::release_all();
        lock.lock();
        cafe::os::glock::acquire_n(depth, cafe::os::glock::Site::kRelocGuard);
    }
    sub_02CE4B14_orig(ctx, base);
}
