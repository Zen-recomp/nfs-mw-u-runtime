#pragma once
// NFS probe: the guest lock. Cafe OS runs NFS MW U's threads on three cores, but this runtime cannot yet run its
// guest threads truly in parallel without a race (see docs/WIIU_STATUS.md). This lock lets one guest thread run
// guest code at a time, portably (macOS has no thread-affinity API, so pinning to one CPU is Windows-only).
//
// Fair (FIFO tickets) and recursive per host thread. Held while a host thread runs guest code (guest threads,
// the system thread's deferred work, AX and alarm callbacks); released around every kernel wait and on yields;
// handed to waiting threads from points spin loops reach (OSGetSystemTime/OSGetTime, spinlocks, OSYieldThread).
// Enabled when CAFE_RPX is set, unless NFS_GUEST_LOCK=0.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

namespace cafe::os::glock {

struct State {
    std::mutex m;
    std::condition_variable cv;
    bool busy = false;
    uint64_t next = 0, serving = 0;
    uint64_t rt_next = 0, rt_serving = 0;
    uint32_t rt_streak = 0;
    struct PrioWaiter {
        int prio;
        uint64_t ticket;
    };
    std::vector<PrioWaiter> prio_waiters;
};
// NFS probe experiment: NFS_LOCK_SPLIT=main (Cafe core 1 = the main thread, apart from the others) or =core (one
// lock per Cafe core, as the console runs one thread per core at a time). Host threads that are not guest
// threads (AX, alarms, the system thread) use lock 0. Default: one lock for everything.
inline thread_local int t_lock = 0;
inline State& state() {
    static State s[3];
    return s[t_lock];
}
inline int lock_for_core(int core) {
    // NFS_LOCK_SPLIT=gABC: lock index per Cafe core (A for core 0, B core 1, C core 2), e.g. g001 = core 2 apart.
    // Default (verified 2026-12-05: 6/6 drives + 10 min, 0 faults, 30 fps): g100 = core 0's threads (job thread 0,
    // AI, NavPower, file system, audio) run in parallel with cores 1+2; main (core 1) and core 2's jobs still share
    // a lock (they race: a job reads a not-yet-built object, regs show 0xCDCD). NFS_LOCK_SPLIT=one = single lock.
    static const char* groups = [] {
        const char* v = std::getenv("NFS_LOCK_SPLIT");
        if (v == nullptr) return "100";
        return (v[0] == 'g' && v[1] && v[2] && v[3]) ? v + 1 : static_cast<const char*>(nullptr);
    }();
    if (groups && core >= 0 && core <= 2) return (groups[core] - '0') % 3;
    static const int mode = [] {
        const char* v = std::getenv("NFS_LOCK_SPLIT");
        if (!v) return 0;
        if (v[0] == 'm') return 1;
        if (v[0] == 'c') return 2;
        return 0;
    }();
    if (core < 0 || core > 2) return 0;
    return mode == 1 ? (core == 1 ? 1 : 0) : mode == 2 ? core : 0;
}
// True only when all 3 Cafe cores share one guest lock and no threads are split apart.
inline bool is_single_lock() {
    static const bool single = [] {
        const char* apart = std::getenv("NFS_LOCK_APART");
        if (apart != nullptr && apart[0] != '\0') return false;
        return lock_for_core(0) == lock_for_core(1) && lock_for_core(1) == lock_for_core(2);
    }();
    return single;
}
inline thread_local int t_depth = 0;
inline thread_local std::chrono::steady_clock::time_point t_since{};
inline thread_local std::chrono::steady_clock::time_point t_last_yield{};
inline thread_local uint32_t t_spin_streak = 0;
inline thread_local bool t_realtime = false;
inline thread_local int t_priority = 16; // Cafe OS priority (0 = highest, 31 = lowest)

// NFS_RELOC_GUARD=1: serialize bundle relocation (sub_02CE4B14) against host FSReadFile/inflate
// so Core 1 (MAIN) cannot relocate a resource buffer while Core 2 is still filling/decompressing it.
inline bool reloc_guard_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_RELOC_GUARD");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
inline std::mutex& reloc_io_mutex() {
    static std::mutex m;
    return m;
}

inline void set_realtime(bool on) { t_realtime = on; }
inline void set_priority(int prio) { t_priority = std::clamp(prio, 0, 31); }
inline bool prio_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_GLOCK_PRIO");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
inline bool rt_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_GLOCK_RT");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool lock_backoff_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_LOCK_BACKOFF");
        const bool enabled = v != nullptr && v[0] == '1';
        if (enabled) std::fprintf(stderr, "nfs: glock: NFS_LOCK_BACKOFF=1 active (cap 200 us, backoffs=0)\n");
        return enabled;
    }();
    return on;
}

inline void record_lock_backoff(long delay_us, bool solo) {
    static std::atomic<uint64_t> total{0}, solo_count{0}, waiter_count{0}, total_us{0};
    static std::atomic<int64_t> last_log_ms{0};
    const uint64_t n = total.fetch_add(1, std::memory_order_relaxed) + 1;
    (solo ? solo_count : waiter_count).fetch_add(1, std::memory_order_relaxed);
    total_us.fetch_add(static_cast<uint64_t>(delay_us), std::memory_order_relaxed);
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t prev = last_log_ms.load(std::memory_order_relaxed);
    if ((n == 1 || now_ms - prev >= 10000) &&
        last_log_ms.compare_exchange_strong(prev, now_ms, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "nfs: glock: NFS_LOCK_BACKOFF=1 active backoffs=%llu (solo=%llu waiters=%llu slept=%.2f ms)\n",
                     static_cast<unsigned long long>(n),
                     static_cast<unsigned long long>(solo_count.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(waiter_count.load(std::memory_order_relaxed)),
                     static_cast<double>(total_us.load(std::memory_order_relaxed)) / 1000.0);
    }
}

inline bool enabled() {
    static const bool on = [] {
        if (!std::getenv("CAFE_RPX")) return false;
        const char* v = std::getenv("NFS_GUEST_LOCK");
        const bool active = !(v && v[0] == '0');
        if (active) (void)lock_backoff_enabled();
        return active;
    }();
    return on;
}

inline void acquire_n(int depth) {
    if (!enabled() || depth <= 0) return;
    if (t_depth > 0) {
        t_depth += depth;
        return;
    }
    constexpr uint32_t kMaxRtBurst = 4;
    State& s = state();
    std::unique_lock<std::mutex> l(s.m);
    if (t_realtime && rt_enabled()) {
        const uint64_t ticket = s.rt_next++;
        s.cv.wait(l, [&] {
            return !s.busy && s.rt_serving == ticket && (s.rt_streak < kMaxRtBurst || s.serving == s.next);
        });
        s.busy = true;
        ++s.rt_serving;
        s.rt_streak = (s.serving < s.next) ? (s.rt_streak + 1) : 0;
    } else if (prio_enabled()) {
        const uint64_t ticket = s.next++;
        const int my_prio = t_priority;
        s.prio_waiters.push_back({my_prio, ticket});
        const auto is_best = [&] {
            for (const auto& w : s.prio_waiters) {
                if (w.prio < my_prio || (w.prio == my_prio && w.ticket < ticket)) return false;
            }
            return true;
        };
        s.cv.wait(l, [&] {
            return !s.busy && (s.rt_serving == s.rt_next || s.rt_streak >= kMaxRtBurst) && is_best();
        });
        for (auto it = s.prio_waiters.begin(); it != s.prio_waiters.end(); ++it) {
            if (it->ticket == ticket) {
                s.prio_waiters.erase(it);
                break;
            }
        }
        s.busy = true;
        ++s.serving;
        s.rt_streak = 0;
    } else {
        const uint64_t ticket = s.next++;
        s.cv.wait(l, [&] {
            return !s.busy && s.serving == ticket && (s.rt_serving == s.rt_next || s.rt_streak >= kMaxRtBurst);
        });
        s.busy = true;
        ++s.serving;
        s.rt_streak = 0;
    }
    t_depth = depth;
    t_since = std::chrono::steady_clock::now();
}
inline void acquire() { acquire_n(1); }

inline void release() {
    if (!enabled() || t_depth <= 0) return;
    if (--t_depth > 0) return;
    State& s = state();
    {
        std::lock_guard<std::mutex> l(s.m);
        s.busy = false;
    }
    s.cv.notify_all();
}

// Gives the lock up entirely; returns the depth to restore with acquire_n.
inline int release_all() {
    if (!enabled() || t_depth <= 0) return 0;
    const int depth = t_depth;
    t_depth = 1;
    release();
    return depth;
}

inline bool held() { return t_depth > 0; }

// Hands the lock to the threads queued behind this one, then queues again.
inline void yield() {
    if (!enabled() || t_depth <= 0) return;
    State& s = state();
    {
        std::lock_guard<std::mutex> l(s.m);
        if (s.serving == s.next && s.rt_serving == s.rt_next) return; // nobody waiting
    }
    acquire_n(release_all());
}

// Spin-yield (OSYieldThread): when a thread repeatedly yields without doing real work
// between yields, back off briefly *outside* the FIFO queue so active workers and
// time-sensitive threads (ax_main, streaming) are not starved by spin-polling threads.
// NFS_GLOCK_BACKOFF_US=0 restores immediate FIFO re-queueing.
inline void yield_spin() {
    if (!enabled() || t_depth <= 0) return;
    static const long backoff_us = [] {
        const char* v = std::getenv("NFS_GLOCK_BACKOFF_US");
        return v ? std::atol(v) : 100L;
    }();
    const bool cross_backoff = lock_backoff_enabled();
    if (!cross_backoff && backoff_us <= 0) {
        yield();
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - t_last_yield < std::chrono::microseconds(200)) {
        ++t_spin_streak;
    } else {
        t_spin_streak = 0;
    }
    t_last_yield = now;
    State& s = state();
    bool others_waiting = false;
    {
        std::lock_guard<std::mutex> l(s.m);
        others_waiting = (s.serving < s.next) || (s.rt_serving < s.rt_next);
    }
    if (!others_waiting) {
        if (!cross_backoff || t_spin_streak < 2 || t_realtime) return;
        const long step = backoff_us > 0 ? std::min(backoff_us, 50L) : 50L;
        const long delay = std::min<long>(step * static_cast<long>(std::min(t_spin_streak - 1u, 4u)), 200L);
        const int depth = release_all();
        std::this_thread::sleep_for(std::chrono::microseconds(delay));
        acquire_n(depth);
        t_last_yield = std::chrono::steady_clock::now();
        record_lock_backoff(delay, true);
        return;
    }
    const int depth = release_all();
    if (t_spin_streak >= 2 && !(cross_backoff && t_realtime)) {
        const long cap = cross_backoff ? 200L : 400L;
        const long step = cross_backoff ? (backoff_us > 0 ? std::min(backoff_us, 50L) : 50L) : backoff_us;
        const long mult = cross_backoff ? static_cast<long>(std::min(t_spin_streak - 1u, 4u))
                                        : static_cast<long>(std::min(t_spin_streak, 4u));
        const long delay = std::min<long>(step * mult, cap);
        if (delay > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(delay));
            if (cross_backoff) record_lock_backoff(delay, false);
        }
    }
    acquire_n(depth);
    if (cross_backoff) t_last_yield = std::chrono::steady_clock::now();
}

// From the time calls spin loops poll: hands over only once this thread has held the lock for a time slice
// (NFS_YIELD_US; default 0 = every call. 250 tinted the road/grass yellow-green on PC 2026-12-06: the game
// times its lighting/exposure through these time reads; keep 0 unless re-verified with screenshots).

inline void yield_timed() {
    if (!enabled() || t_depth <= 0) return;
    static const long quantum_us = [] { const char* v = std::getenv("NFS_YIELD_US"); return v ? std::atol(v) : 0L; }();
    if (quantum_us > 0 && std::chrono::steady_clock::now() - t_since < std::chrono::microseconds(quantum_us)) return;
    yield();
}

// Holds the lock for a scope on a host thread that runs guest code (no-op when already held).
struct Scope {
    int took = 0;
    Scope() {
        if (enabled() && t_depth == 0) {
            acquire();
            took = 1;
        }
    }
    ~Scope() {
        if (took) release();
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

} // namespace cafe::os::glock
