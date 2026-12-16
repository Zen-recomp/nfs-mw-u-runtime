// Diagnostic (NFS probe): the game's frame-pacing wait sub_02CA0B3C(timer r3, ...) busy-waits on
// OSGetSystemTime until the timer's target. NFS_DIAG_TIMER=1 prints the timer object on calls.
#include "cafe/ppc_ops.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>

extern "C" void sub_02CA0B3C_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
void nfs_true60_clock_wait(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

// Hawaii / Wii U. Keep the guest's job stealing, wait callbacks, cancellation,
// generation comparisons and semaphore handoffs. Only replace the idle yield.
#include "os/jobwait.h"
#include "os/kernel.h"
#include <chrono>
#include <condition_variable>
#include <mutex>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace cafe::os::jobwait {

using Clock = std::chrono::steady_clock;
inline uint64_t ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
inline bool wake_enabled() {
    static const bool on = native() && flag("NFS_N60J_WAKE");
    return on;
}
inline bool observing() {
    static const bool on = wake_enabled() || (native() && (flag("NFS_N60J_PROFILE") || flag("NFS_N60_LOCKPROF")));
    return on;
}
inline bool sampling() {
    static const bool on = wake_enabled() && flag("NFS_N60J_SAMPLE");
    return on;
}
inline bool is_main() {
    auto* t = current_thread();
    if (!t || !t->guest) return false;
    const uint32_t p = field<uint32_t>(t->guest, osthread::kName);
    return p && main_name(guest_string(p));
}

struct Bucket {
    unsigned calls = 0, done = 0, yields = 0, late = 0;
    uint64_t wall = 0, tail = 0, idle = 0;
};
struct Window {
    Bucket bucket[2][3]{};
    unsigned frames = 0, ready = 0, signals = 0, timeout = 0, failed = 0;
    uint64_t parked = 0, relock = 0;
};
static thread_local Window stats;
struct Active {
    uint32_t sp;
    unsigned kind;
    Bucket* bucket;
    bool wake;
    uint64_t idle = 0;
};
static thread_local Active* active = nullptr;

// Only a single named MAIN can own the ticket. No guest pointers or stack
// addresses are handed to a worker. A job slot is reused with a new generation.
struct Completion {
    std::atomic<uint64_t> key{0};
    std::mutex mutex;
    uint64_t done = 0;
#ifdef _WIN32
    // Sub-ms condition_variable deadlines on llvm-mingw can round to zero.
    HANDLE signal = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, 2 /* HIGH_RESOLUTION */, TIMER_ALL_ACCESS);
    ~Completion() {
        if (timer) CloseHandle(timer);
        if (signal) CloseHandle(signal);
    }
#else
    std::condition_variable cv;
#endif
};
static Completion& ticket() {
    static Completion value;
    return value;
}
static void publish(uint32_t object, uint32_t previous) {
    auto& t = ticket();
    const uint64_t key = (uint64_t(object) << 32) | previous;
    if (!object || t.key.load(std::memory_order_acquire) != key) return;
    const auto when = ns();
    std::lock_guard<std::mutex> lock(t.mutex);
    if (t.key.load(std::memory_order_relaxed) != key || t.done) return;
    t.done = when;
#ifdef _WIN32
    if (t.signal) SetEvent(t.signal);
#else
    t.cv.notify_one();
#endif
}

// OSYieldThread entry. The lock must be released even when the job and
// MAIN share a Cafe core. Never hold the ticket mutex across guest re-entry.
static bool park() {
    auto& t = ticket();
    if (!glock::held()) return false;
    {
        std::lock_guard<std::mutex> lock(t.mutex);
        if (t.done) { ++stats.ready; return true; }
    }
#ifdef _WIN32
    if (!t.signal || !t.timer) { ++stats.failed; return false; }
#endif
    const int depth = glock::release_all();
    const auto start = ns();
    bool notified = false;
#ifdef _WIN32
    LARGE_INTEGER due{};
    due.QuadPart = -2000; // relative, 100 ns units
    HANDLE handles[] = {t.signal, t.timer};
    if (SetWaitableTimer(t.timer, &due, 0, nullptr, nullptr, FALSE)) {
        const auto result = WaitForMultipleObjects(2, handles, FALSE, INFINITE);
        notified = result == WAIT_OBJECT_0;
        if (result == WAIT_FAILED) ++stats.failed;
    } else ++stats.failed;
#else
    const auto deadline = Clock::now() + std::chrono::microseconds(200);
    {
        std::unique_lock<std::mutex> lock(t.mutex);
        notified = t.cv.wait_until(lock, deadline, [&] { return t.done != 0; });
    }
#endif
    const auto resume = ns();
    glock::acquire_n(depth, glock::Site::kYieldSpin);
    stats.relock += ns() - resume;
    stats.parked += resume - start;
    if (notified) ++stats.signals; else ++stats.timeout;
    if (glock::lockprof_enabled()) glock::record_guest_block(glock::Site::kYieldSpin, resume - start);
    return true; // guest poll rechecks the real condition after every wake
}

template<class Fn>
static void watch(unsigned kind, PPCContext& ctx, uint8_t* base, Fn original) {
    if (!observing() || active || !is_main()) { original(ctx, base); return; }
    const uint32_t handle = ctx.r[kind == 2 ? 4 : 3];
    const uint32_t object = PPC_LOAD_U32(handle + 4);
    if (!object) { original(ctx, base); return; }
    const uint64_t key = (uint64_t(object) << 32) | PPC_LOAD_U32(handle + 8);
    auto& t = ticket();
    bool armed = false;
    {
        std::lock_guard<std::mutex> lock(t.mutex);
        if (!t.key.load(std::memory_order_relaxed)) {
            t.done = 0;
#ifdef _WIN32
            if (t.signal) ResetEvent(t.signal);
#endif
            t.key.store(key, std::memory_order_release);
            armed = true;
        }
    }
    if (!armed) { original(ctx, base); return; }
    // Optional 1/4 concurrent control, chosen once per complete outer poll.
    static thread_local uint32_t seed = 0xac14d053u;
    bool use = wake_enabled() && kind != 2;
    if (use && sampling()) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        use = (seed & 3u) != 0;
    }
    auto& b = stats.bucket[use][kind];
    Active local{ctx.r[1], kind, &b, use};
    active = &local;
    const auto start = ns();
    original(ctx, base);
    const auto end = ns();
    active = nullptr;
    uint64_t done;
    {
        std::lock_guard<std::mutex> lock(t.mutex);
        done = t.done;
        t.key.store(0, std::memory_order_release);
    }
    ++b.calls;
    b.wall += end - start;
    if (done && done >= start && done <= end) {
        ++b.done;
        b.tail += end - done;
        b.idle += local.idle;
        if (local.idle > 200000) ++b.late;
    }
}

static void report() {
    if (!observing() || !is_main() || ++stats.frames < 300) return;
    const double f = stats.frames;
    double saved = 0, savedNs = 0;
    unsigned comparable = 0;
    for (unsigned i = 0; i != 3; ++i) {
        auto& a = stats.bucket[0][i];
        auto& b = stats.bucket[1][i];
        for (unsigned w = 0; w != 2; ++w) {
            const auto& v = stats.bucket[w][i];
            if (!v.calls) continue;
            std::fprintf(stderr, "nfs: n60j site=%s wake=%u frames=%u calls=%u matched=%u yields=%u late200=%u "
                         "wall=%.4f post=%.4f idlePost=%.4f ms/f\n",
                         i == 0 ? "D570" : i == 1 ? "D360" : "D158-sem", w, stats.frames,
                         v.calls, v.done, v.yields, v.late, v.wall / (1e6*f), v.tail / (1e6*f), v.idle / (1e6*f));
        }
        if (i < 2 && a.calls >= 50 && b.calls >= 50) {
            const double scale = double(a.calls + b.calls);
            saved += scale * (double(a.late)/a.calls - double(b.late)/b.calls);
            savedNs += scale * (double(a.idle)/a.calls - double(b.idle)/b.calls);
            ++comparable;
        }
    }
    std::fprintf(stderr, "nfs: n60j wake=%d profileAB=%d ready=%u signaled=%u timeout=%u failed=%u "
                 "park=%.4f relock=%.4f ms/f\n", int(wake_enabled()), int(sampling()), stats.ready,
                 stats.signals, stats.timeout, stats.failed, stats.parked/(1e6*f), stats.relock/(1e6*f));
    if (sampling() && comparable)
        std::fprintf(stderr, "nfs: n60j AB sites=%u estimated_late_saved/f=%.3f estimated_idle_saved_ms/f=%.4f\n",
                     comparable, saved/f, savedNs/(1e6*f));
    stats = {};
}
} // namespace cafe::os::jobwait

// D030 compares handle[2] with *handle[1]. B368 commits old+1 at
// 0328B3C8, releases the lock, then calls B27C with r26=job, r30=new.
PPC_FUNC(sub_0328B27C_orig);
PPC_FUNC(sub_0328B27C) {
    if (ctx.lr == 0x0328B3E8u && cafe::os::jobwait::observing())
        cafe::os::jobwait::publish(ctx.r[26], ctx.r[30] - 1u);
    sub_0328B27C_orig(ctx, base);
}
PPC_FUNC(sub_0328D570_orig);
PPC_FUNC(sub_0328D570) { cafe::os::jobwait::watch(0, ctx, base, sub_0328D570_orig); }
PPC_FUNC(sub_0328D360_orig);
PPC_FUNC(sub_0328D360) { cafe::os::jobwait::watch(1, ctx, base, sub_0328D360_orig); }
PPC_FUNC(sub_0328D158_orig);
PPC_FUNC(sub_0328D158) { cafe::os::jobwait::watch(2, ctx, base, sub_0328D158_orig); }

PPC_FUNC(sub_02FC884C_orig);
PPC_FUNC(sub_02FC884C) {
    using namespace cafe::os::jobwait;
    auto* p = active;
    // Check both caller and guest frame depth. A helper can itself wait on
    // another job. D278 also serves non-job waits. Keep all nonzero sleeps.
    if (!p || !((p->kind == 0 && ctx.lr == 0x0328D5E8u && ctx.r[1] + 32 == p->sp) ||
                (p->kind == 1 && (ctx.lr == 0x0328D2CCu || ctx.lr == 0x0328D2E4u) &&
                 ctx.r[1] + 136 == p->sp)) || PPC_LOAD_U32(ctx.r[3]) != 0) {
        sub_02FC884C_orig(ctx, base);
        return;
    }
    ++p->bucket->yields;
    const auto start = ns();
    poll_yield = p->wake ? park : nullptr;
    sub_02FC884C_orig(ctx, base);
    poll_yield = nullptr;
    const auto end = ns();
    auto& t = ticket();
    std::lock_guard<std::mutex> lock(t.mutex);
    if (t.done && t.done <= end) p->idle += end - std::max(start, t.done);
}


PPC_FUNC(sub_02CA0B3C) {
    cafe::os::jobwait::report();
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
