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
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace cafe::os::glock {

enum class Site : uint8_t {
    kOther = 0,
    kYieldSpin,
    kGetTime,
    kGetSysTime,
    kSpinLock,
    kWaitEvent,
    kWaitMutex,
    kWaitSem,
    kWaitMsg,
    kSleepTicks,
    kSleepThr,
    kIrqLock,
    kGpuWait,
    kAxCb,
    kAlarmCb,
    kIoUnlock,
    kRelocGuard,
    kCount,
};

inline const char* site_name(Site s) {
    static constexpr const char* kNames[static_cast<size_t>(Site::kCount)] = {
        "Other", "YieldSpin", "GetTime", "GetSysTime", "SpinLock",
        "WaitEvent", "WaitMutex", "WaitSem", "WaitMsg", "SleepTicks",
        "SleepThr", "IrqLock", "GpuWait", "AxCb", "AlarmCb",
        "IoUnlock", "RelocGuard",
    };
    const size_t i = static_cast<size_t>(s);
    return i < static_cast<size_t>(Site::kCount) ? kNames[i] : "Other";
}

struct DirectWaiter {
    std::condition_variable cv;
    uint64_t ticket = 0;
    int prio = 16;
    uint8_t slot = 0xFF;
    bool rt = false;
    bool granted = false;
};

struct State {
    std::mutex m;
    std::condition_variable cv;
    bool busy = false;
    uint8_t owner_slot = 0xFF;
    uint64_t next = 0, serving = 0;
    uint64_t rt_next = 0, rt_serving = 0;
    uint32_t rt_streak = 0;
    struct PrioWaiter {
        int prio;
        uint64_t ticket;
    };
    std::vector<PrioWaiter> prio_waiters;
    std::vector<DirectWaiter*> direct_rt;
    std::vector<DirectWaiter*> direct_norm;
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
inline bool split_job1_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_N60L_SPLIT_JOB1");
        const bool enabled = v != nullptr && v[0] == '1';
        if (enabled) {
            std::fprintf(stderr, "nfs: n60l_split_job1: NFS_N60L_SPLIT_JOB1=1 active (General Job Thread 1 -> lock 2, RWAC stays on lock 0, reloc guarded)\n");
        }
        return enabled;
    }();
    return on;
}

inline bool ax_core0_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_N60L_AX_CORE0");
        const bool enabled = v != nullptr && v[0] == '1';
        if (enabled) {
            std::fprintf(stderr, "nfs: n60l_ax_core0: NFS_N60L_AX_CORE0=1 active (ax_main uses Core 0 lock instead of lock 0)\n");
        }
        return enabled;
    }();
    return on;
}

inline bool fast_sync_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_N60L_FAST_SYNC");
        const bool enabled = v != nullptr && v[0] == '1';
        if (enabled) {
            std::fprintf(stderr, "nfs: n60l_fast_sync: NFS_N60L_FAST_SYNC=1 active (lock-free OSMutex + empty wake skip + spin retry + TZ cache)\n");
        }
        return enabled;
    }();
    return on;
}

inline bool lockprof_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_N60_LOCKPROF");
        const bool enabled = v != nullptr && v[0] == '1';
        if (enabled) {
            std::fprintf(stderr, "nfs: n60_lockprof: NFS_N60_LOCKPROF=1 active (per-site glock + holder + sync profiler)\n");
        }
        return enabled;
    }();
    return on;
}

// True only when all 3 Cafe cores share one guest lock and no threads are split apart.
inline bool is_single_lock() {
    static const bool single = [] {
        const char* apart = std::getenv("NFS_LOCK_APART");
        if (apart != nullptr && apart[0] != '\0') return false;
        if (split_job1_enabled()) return false;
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
inline thread_local uint8_t t_prof_slot = 0xFF;
inline thread_local const uint32_t* t_lr_ptr = nullptr;
inline thread_local std::atomic<int>* t_desired_lock_ptr = nullptr;

inline constexpr uint8_t kMaxProfThreads = 32;
inline constexpr size_t kMaxProfLrs = 64;

struct ProfThread {
    char name[32]{};
    std::atomic<int> core{-1};
    std::atomic<int> lock_idx{0};
    std::atomic<uint64_t> hold_ns{0};
    std::atomic<uint64_t> wait_ns{0};
    std::atomic<uint64_t> acquires{0};
    std::atomic<uint64_t> contended{0};
};

struct ProfLrEntry {
    std::atomic<uint32_t> lr{0};
    std::atomic<uint64_t> wait_ns{0};
    std::atomic<uint64_t> cnt{0};
};

struct LockProf {
    std::atomic<uint32_t> next_slot{0};
    ProfThread threads[kMaxProfThreads]{};
    std::atomic<uint64_t> site_wait_ns[static_cast<size_t>(Site::kCount)]{};
    std::atomic<uint64_t> site_waits[static_cast<size_t>(Site::kCount)]{};
    std::atomic<uint64_t> block_ns[static_cast<size_t>(Site::kCount)]{};
    std::atomic<uint64_t> block_cnt[static_cast<size_t>(Site::kCount)]{};
    std::atomic<uint64_t> pair_ns[kMaxProfThreads][kMaxProfThreads]{};
    std::atomic<uint64_t> pair_cnt[kMaxProfThreads][kMaxProfThreads]{};
    ProfLrEntry lrs[kMaxProfLrs]{};
    std::atomic<uint64_t> kmutex_wait_ns{0}, kmutex_cnt{0};
    std::atomic<uint64_t> heap_wait_ns{0}, heap_cnt{0};
    std::atomic<uint64_t> frames{0};
    std::atomic<int64_t> last_report_ns{0};
    // Switch proof counters
    std::atomic<uint64_t> split_job1_moved{0}, split_job1_reloc{0};
    std::atomic<uint64_t> ax_core0_frames{0};
    std::atomic<int> ax_core0_lock{-1};
    std::atomic<uint64_t> fast_mutex_ops{0}, fast_wakes_skipped{0}, fast_spin_saved{0}, fast_tz_hits{0};
};

inline LockProf& lockprof() {
    static LockProf p;
    return p;
}

inline uint8_t ensure_prof_slot() {
    if (t_prof_slot != 0xFF) return t_prof_slot;
    auto& p = lockprof();
    const uint32_t s = p.next_slot.fetch_add(1, std::memory_order_relaxed);
    if (s < kMaxProfThreads) {
        t_prof_slot = static_cast<uint8_t>(s);
        std::snprintf(p.threads[s].name, sizeof(p.threads[s].name), "thr_%u", s);
        p.threads[s].lock_idx.store(t_lock, std::memory_order_relaxed);
    } else {
        t_prof_slot = kMaxProfThreads - 1;
    }
    return t_prof_slot;
}

inline void register_thread(const char* name, int core) {
    const uint8_t s = ensure_prof_slot();
    auto& th = lockprof().threads[s];
    if (name && name[0] != '\0') {
        std::snprintf(th.name, sizeof(th.name), "%.31s", name);
    }
    th.core.store(core, std::memory_order_relaxed);
    th.lock_idx.store(t_lock, std::memory_order_relaxed);
}

inline void set_lr_ptr(const uint32_t* lr) { t_lr_ptr = lr; }
inline void set_desired_lock_ptr(std::atomic<int>* p) { t_desired_lock_ptr = p; }
inline void record_split_job1_moved() { lockprof().split_job1_moved.fetch_add(1, std::memory_order_relaxed); }
inline void record_split_job1_reloc() { lockprof().split_job1_reloc.fetch_add(1, std::memory_order_relaxed); }
inline void record_ax_core0_frame(int lock_idx) {
    auto& p = lockprof();
    p.ax_core0_lock.store(lock_idx, std::memory_order_relaxed);
    p.ax_core0_frames.fetch_add(1, std::memory_order_relaxed);
}
inline void record_fast_mutex() { lockprof().fast_mutex_ops.fetch_add(1, std::memory_order_relaxed); }
inline void record_wake_skipped() { lockprof().fast_wakes_skipped.fetch_add(1, std::memory_order_relaxed); }
inline void record_spin_saved() { lockprof().fast_spin_saved.fetch_add(1, std::memory_order_relaxed); }
inline void record_tz_hit() { lockprof().fast_tz_hits.fetch_add(1, std::memory_order_relaxed); }

inline void record_guest_block(Site site, uint64_t ns) {
    if (!lockprof_enabled() || ns == 0) return;
    const size_t i = static_cast<size_t>(site);
    if (i < static_cast<size_t>(Site::kCount)) {
        auto& p = lockprof();
        p.block_ns[i].fetch_add(ns, std::memory_order_relaxed);
        p.block_cnt[i].fetch_add(1, std::memory_order_relaxed);
    }
}

inline void record_kmutex_wait(uint64_t ns) {
    if (!lockprof_enabled()) return;
    auto& p = lockprof();
    p.kmutex_cnt.fetch_add(1, std::memory_order_relaxed);
    if (ns > 0) p.kmutex_wait_ns.fetch_add(ns, std::memory_order_relaxed);
}

inline void record_heap_wait(uint64_t ns) {
    if (!lockprof_enabled()) return;
    auto& p = lockprof();
    p.heap_cnt.fetch_add(1, std::memory_order_relaxed);
    if (ns > 0) p.heap_wait_ns.fetch_add(ns, std::memory_order_relaxed);
}

inline void record_prof_lr(uint32_t lr, uint64_t ns) {
    if (lr == 0 || ns == 0) return;
    auto& p = lockprof();
    const size_t start = ((lr >> 2) * 2654435761u) & (kMaxProfLrs - 1);
    for (size_t probe = 0; probe < kMaxProfLrs; ++probe) {
        auto& e = p.lrs[(start + probe) & (kMaxProfLrs - 1)];
        uint32_t cur = e.lr.load(std::memory_order_relaxed);
        if (cur == lr || (cur == 0 && e.lr.compare_exchange_strong(cur, lr, std::memory_order_relaxed))) {
            e.wait_ns.fetch_add(ns, std::memory_order_relaxed);
            e.cnt.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
}

inline void maybe_report_lockprof(bool from_frame = false) {
    const bool lp = lockprof_enabled();
    const bool sj = split_job1_enabled();
    const bool ax = ax_core0_enabled();
    const bool fs = fast_sync_enabled();
    if (!lp && !sj && !ax && !fs) return;
    auto& p = lockprof();
    if (from_frame) p.frames.fetch_add(1, std::memory_order_relaxed);
    const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t prev = p.last_report_ns.load(std::memory_order_relaxed);
    if (prev == 0) {
        p.last_report_ns.compare_exchange_strong(prev, now_ns, std::memory_order_relaxed);
        return;
    }
    if (now_ns - prev < 10'000'000'000LL) return;
    if (!p.last_report_ns.compare_exchange_strong(prev, now_ns, std::memory_order_relaxed)) return;

    const double wall_s = static_cast<double>(now_ns - prev) * 1e-9;
    const uint64_t f_raw = p.frames.exchange(0, std::memory_order_relaxed);
    const double frames = f_raw > 0 ? static_cast<double>(f_raw) : std::max(1.0, wall_s * 60.0);
    const double to_ms_f = 1e-6 / frames;

    if (sj) {
        std::fprintf(stderr, "nfs: n60l_split_job1: moved=%llu reloc_guards=%llu\n",
                     static_cast<unsigned long long>(p.split_job1_moved.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(p.split_job1_reloc.exchange(0, std::memory_order_relaxed)));
    }
    if (ax) {
        std::fprintf(stderr, "nfs: n60l_ax_core0: frames=%llu lock=%d\n",
                     static_cast<unsigned long long>(p.ax_core0_frames.exchange(0, std::memory_order_relaxed)),
                     p.ax_core0_lock.load(std::memory_order_relaxed));
    }
    if (fs) {
        std::fprintf(stderr, "nfs: n60l_fast_sync: mutex_fast=%llu wakes_skipped=%llu spin_saved=%llu tz_hits=%llu\n",
                     static_cast<unsigned long long>(p.fast_mutex_ops.exchange(0, std::memory_order_relaxed)),
                     static_cast<unsigned long long>(p.fast_wakes_skipped.exchange(0, std::memory_order_relaxed)),
                     static_cast<unsigned long long>(p.fast_spin_saved.exchange(0, std::memory_order_relaxed)),
                     static_cast<unsigned long long>(p.fast_tz_hits.exchange(0, std::memory_order_relaxed)));
    }
    if (!lp) return;

    const uint64_t km_ns = p.kmutex_wait_ns.exchange(0, std::memory_order_relaxed);
    const uint64_t km_n = p.kmutex_cnt.exchange(0, std::memory_order_relaxed);
    const uint64_t hp_ns = p.heap_wait_ns.exchange(0, std::memory_order_relaxed);
    const uint64_t hp_n = p.heap_cnt.exchange(0, std::memory_order_relaxed);
    std::fprintf(stderr,
                 "nfs: n60_lockprof: window=%.1fs frames=%llu (%.1f fps) | g_kernel: cnt=%llu wait=%.3f ms/f | heap: cnt=%llu wait=%.3f ms/f\n",
                 wall_s, static_cast<unsigned long long>(f_raw), f_raw / std::max(wall_s, 1e-3),
                 static_cast<unsigned long long>(km_n), km_ns * to_ms_f,
                 static_cast<unsigned long long>(hp_n), hp_ns * to_ms_f);

    const uint32_t nslots = std::min<uint32_t>(p.next_slot.load(std::memory_order_relaxed), kMaxProfThreads);
    struct ThrSnap {
        uint8_t slot;
        uint64_t hold, wait, acq, cont;
    };
    ThrSnap tsnaps[kMaxProfThreads];
    size_t tn = 0;
    for (uint32_t i = 0; i < nslots; ++i) {
        const uint64_t h = p.threads[i].hold_ns.exchange(0, std::memory_order_relaxed);
        const uint64_t w = p.threads[i].wait_ns.exchange(0, std::memory_order_relaxed);
        const uint64_t a = p.threads[i].acquires.exchange(0, std::memory_order_relaxed);
        const uint64_t c = p.threads[i].contended.exchange(0, std::memory_order_relaxed);
        if (h || w || a) tsnaps[tn++] = {static_cast<uint8_t>(i), h, w, a, c};
    }
    std::sort(tsnaps, tsnaps + tn, [](const ThrSnap& x, const ThrSnap& y) {
        return (x.hold + x.wait) > (y.hold + y.wait);
    });
    std::fprintf(stderr, "nfs: n60_lockprof: threads:");
    for (size_t i = 0; i < std::min<size_t>(tn, 10); ++i) {
        const auto& ts = tsnaps[i];
        const auto& th = p.threads[ts.slot];
        std::fprintf(stderr, " '%s'(c%d/L%d) h=%.2f w=%.2f(%llu/%llu) |",
                     th.name, th.core.load(std::memory_order_relaxed), th.lock_idx.load(std::memory_order_relaxed),
                     ts.hold * to_ms_f, ts.wait * to_ms_f,
                     static_cast<unsigned long long>(ts.cont), static_cast<unsigned long long>(ts.acq));
    }
    std::fputc('\n', stderr);

    struct SiteSnap {
        Site site;
        uint64_t ns, cnt;
    };
    SiteSnap ssnaps[static_cast<size_t>(Site::kCount)];
    size_t sn = 0;
    for (size_t i = 0; i < static_cast<size_t>(Site::kCount); ++i) {
        const uint64_t ns = p.site_wait_ns[i].exchange(0, std::memory_order_relaxed);
        const uint64_t c = p.site_waits[i].exchange(0, std::memory_order_relaxed);
        if (ns || c) ssnaps[sn++] = {static_cast<Site>(i), ns, c};
    }
    std::sort(ssnaps, ssnaps + sn, [](const SiteSnap& x, const SiteSnap& y) { return x.ns > y.ns; });
    std::fprintf(stderr, "nfs: n60_lockprof: glock_wait_sites:");
    for (size_t i = 0; i < sn; ++i) {
        std::fprintf(stderr, " %s=%.2f(%llu)", site_name(ssnaps[i].site), ssnaps[i].ns * to_ms_f,
                     static_cast<unsigned long long>(ssnaps[i].cnt));
    }
    std::fputc('\n', stderr);

    size_t bn = 0;
    for (size_t i = 0; i < static_cast<size_t>(Site::kCount); ++i) {
        const uint64_t ns = p.block_ns[i].exchange(0, std::memory_order_relaxed);
        const uint64_t c = p.block_cnt[i].exchange(0, std::memory_order_relaxed);
        if (ns || c) ssnaps[bn++] = {static_cast<Site>(i), ns, c};
    }
    std::sort(ssnaps, ssnaps + bn, [](const SiteSnap& x, const SiteSnap& y) { return x.ns > y.ns; });
    std::fprintf(stderr, "nfs: n60_lockprof: guest_block_sites:");
    for (size_t i = 0; i < bn; ++i) {
        std::fprintf(stderr, " %s=%.2f(%llu)", site_name(ssnaps[i].site), ssnaps[i].ns * to_ms_f,
                     static_cast<unsigned long long>(ssnaps[i].cnt));
    }
    std::fputc('\n', stderr);

    struct PairSnap {
        uint8_t w, h;
        uint64_t ns, cnt;
    };
    std::vector<PairSnap> pairs;
    for (uint32_t w = 0; w < nslots; ++w) {
        for (uint32_t h = 0; h < nslots; ++h) {
            const uint64_t ns = p.pair_ns[w][h].exchange(0, std::memory_order_relaxed);
            const uint64_t c = p.pair_cnt[w][h].exchange(0, std::memory_order_relaxed);
            if (ns || c) pairs.push_back({static_cast<uint8_t>(w), static_cast<uint8_t>(h), ns, c});
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const PairSnap& x, const PairSnap& y) { return x.ns > y.ns; });
    std::fprintf(stderr, "nfs: n60_lockprof: pairs:");
    for (size_t i = 0; i < std::min<size_t>(pairs.size(), 8); ++i) {
        std::fprintf(stderr, " %s->%s=%.2f(%llu) |",
                     p.threads[pairs[i].w].name, p.threads[pairs[i].h].name,
                     pairs[i].ns * to_ms_f, static_cast<unsigned long long>(pairs[i].cnt));
    }
    std::fputc('\n', stderr);

    struct LrSnap {
        uint32_t lr;
        uint64_t ns, cnt;
    };
    LrSnap lsnaps[kMaxProfLrs];
    size_t ln = 0;
    for (size_t i = 0; i < kMaxProfLrs; ++i) {
        const uint32_t lr = p.lrs[i].lr.load(std::memory_order_relaxed);
        const uint64_t ns = p.lrs[i].wait_ns.exchange(0, std::memory_order_relaxed);
        const uint64_t c = p.lrs[i].cnt.exchange(0, std::memory_order_relaxed);
        if (lr && (ns || c)) lsnaps[ln++] = {lr, ns, c};
    }
    std::sort(lsnaps, lsnaps + ln, [](const LrSnap& x, const LrSnap& y) { return x.ns > y.ns; });
    std::fprintf(stderr, "nfs: n60_lockprof: top_wait_lr:");
    for (size_t i = 0; i < std::min<size_t>(ln, 8); ++i) {
        std::fprintf(stderr, " 0x%08X=%.2f(%llu)", lsnaps[i].lr, lsnaps[i].ns * to_ms_f,
                     static_cast<unsigned long long>(lsnaps[i].cnt));
    }
    std::fputc('\n', stderr);
}

inline void note_frame() { maybe_report_lockprof(true); }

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

inline bool n60_times_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_N60_TIMES");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

struct N60GlockTimes {
    std::atomic<uint64_t> hold_ns[3]{};
    std::atomic<uint64_t> wait_ns{0};
    std::atomic<uint64_t> waits{0};
};
inline N60GlockTimes& n60_glock_times() {
    static N60GlockTimes t;
    return t;
}

inline bool n60_glock_direct_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_N60_GLOCK_DIRECT");
        const bool enabled = v != nullptr && v[0] == '1';
        if (enabled) {
            std::fprintf(stderr, "nfs: n60_glock_direct: NFS_N60_GLOCK_DIRECT=1 active (targeted wakeups + lock-free GX2 DL)\n");
        }
        return enabled;
    }();
    return on;
}

inline void record_n60_direct(bool handoff) {
    static std::atomic<uint64_t> handoffs{0}, fast_acquires{0};
    static std::atomic<int64_t> last_log_ms{0};
    const uint64_t count = (handoff ? handoffs : fast_acquires).fetch_add(1, std::memory_order_relaxed) + 1;
    if (fast_sync_enabled() && (count & 1023u) != 0) return;
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t prev = last_log_ms.load(std::memory_order_relaxed);
    if ((prev == 0 || now_ms - prev >= 10000) &&
        last_log_ms.compare_exchange_strong(prev, now_ms, std::memory_order_relaxed)) {
        std::fprintf(stderr, "nfs: n60_glock_direct: handoffs=%llu fast_acquires=%llu\n",
                     static_cast<unsigned long long>(handoffs.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(fast_acquires.load(std::memory_order_relaxed)));
    }
}

inline DirectWaiter& tls_direct_waiter() {
    static thread_local DirectWaiter w;
    return w;
}

inline bool bt_job_yield_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_BT_JOB_YIELD");
        bool enabled = false;
        if (v != nullptr && v[0] != '\0') {
            enabled = std::strcmp(v, "1") == 0;
        } else {
            const char* m = std::getenv("NFS_BT_THERMAL");
            enabled = m != nullptr && std::strcmp(m, "1") == 0;
        }
        if (enabled) {
            std::fprintf(stderr, "nfs: bt_job_yield: NFS_BT_JOB_YIELD=1 active (no solo 50-200 us backoff sleep on OSYieldThread)\n");
        }
        return enabled;
    }();
    return on;
}

inline void record_bt_job_yield_skip() {
    static std::atomic<uint64_t> skips{0};
    static std::atomic<int64_t> last_ms{0};
    skips.fetch_add(1, std::memory_order_relaxed);
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t prev = last_ms.load(std::memory_order_relaxed);
    if ((prev == 0 || now_ms - prev >= 10000) &&
        last_ms.compare_exchange_strong(prev, now_ms, std::memory_order_relaxed)) {
        std::fprintf(stderr, "nfs: bt_job_yield: solo_sleeps_skipped=%llu\n",
                     static_cast<unsigned long long>(skips.load(std::memory_order_relaxed)));
    }
}

inline bool enabled() {
    static const bool on = [] {
        if (!std::getenv("CAFE_RPX")) return false;
        const char* v = std::getenv("NFS_GUEST_LOCK");
        const bool active = !(v && v[0] == '0');
        if (active) {
            (void)lock_backoff_enabled();
            (void)bt_job_yield_enabled();
            (void)n60_glock_direct_enabled();
            (void)lockprof_enabled();
            (void)split_job1_enabled();
            (void)ax_core0_enabled();
            (void)fast_sync_enabled();
        }
        return active;
    }();
    return on;
}

inline void acquire_n(int depth, Site site = Site::kOther) {
    if (!enabled() || depth <= 0) return;
    if (t_depth > 0) {
        t_depth += depth;
        return;
    }
    if (split_job1_enabled() && t_desired_lock_ptr != nullptr) {
        const int want = t_desired_lock_ptr->load(std::memory_order_relaxed);
        if (want >= 0) {
            const int consumed = t_desired_lock_ptr->exchange(-1, std::memory_order_acq_rel);
            if (consumed >= 0 && consumed < 3 && consumed != t_lock) {
                t_lock = consumed;
                if (t_prof_slot != 0xFF) lockprof().threads[t_prof_slot].lock_idx.store(t_lock, std::memory_order_relaxed);
            }
        }
    }
    const bool prof = lockprof_enabled();
    const bool timed = n60_times_enabled() || prof;
    const uint8_t my_slot = prof ? ensure_prof_slot() : 0xFF;
    const auto wait_start = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    constexpr uint32_t kMaxRtBurst = 4;
    State& s = state();
    bool contended = false;
    uint8_t holder_slot = 0xFF;
    if (n60_glock_direct_enabled()) {
        std::unique_lock<std::mutex> l(s.m);
        if (!s.busy && s.direct_rt.empty() && s.direct_norm.empty()) {
            s.busy = true;
            s.owner_slot = my_slot;
            if (t_realtime && rt_enabled()) {
                ++s.rt_next;
                ++s.rt_serving;
            } else {
                ++s.next;
                ++s.serving;
            }
            s.rt_streak = 0;
            l.unlock();
            record_n60_direct(false);
        } else {
            contended = true;
            holder_slot = s.owner_slot;
            DirectWaiter& w = tls_direct_waiter();
            w.granted = false;
            w.slot = my_slot;
            w.rt = t_realtime && rt_enabled();
            w.prio = t_priority;
            if (w.rt) {
                w.ticket = s.rt_next++;
                s.direct_rt.push_back(&w);
            } else {
                w.ticket = s.next++;
                s.direct_norm.push_back(&w);
            }
            w.cv.wait(l, [&] { return w.granted; });
        }
    } else {
        std::unique_lock<std::mutex> l(s.m);
        contended = s.busy;
        if (contended) holder_slot = s.owner_slot;
        if (t_realtime && rt_enabled()) {
            const uint64_t ticket = s.rt_next++;
            s.cv.wait(l, [&] {
                return !s.busy && s.rt_serving == ticket && (s.rt_streak < kMaxRtBurst || s.serving == s.next);
            });
            s.busy = true;
            s.owner_slot = my_slot;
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
            s.owner_slot = my_slot;
            ++s.serving;
            s.rt_streak = 0;
        } else {
            const uint64_t ticket = s.next++;
            s.cv.wait(l, [&] {
                return !s.busy && s.serving == ticket && (s.rt_serving == s.rt_next || s.rt_streak >= kMaxRtBurst);
            });
            s.busy = true;
            s.owner_slot = my_slot;
            ++s.serving;
            s.rt_streak = 0;
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (prof) {
        auto& p = lockprof();
        p.threads[my_slot].acquires.fetch_add(1, std::memory_order_relaxed);
        p.threads[my_slot].lock_idx.store(t_lock, std::memory_order_relaxed);
    }
    if (timed && contended) {
        const auto waited = std::chrono::duration_cast<std::chrono::nanoseconds>(now - wait_start).count();
        if (waited > 0) {
            const uint64_t wns = static_cast<uint64_t>(waited);
            if (n60_times_enabled()) {
                n60_glock_times().wait_ns.fetch_add(wns, std::memory_order_relaxed);
                n60_glock_times().waits.fetch_add(1, std::memory_order_relaxed);
            }
            if (prof) {
                auto& p = lockprof();
                p.threads[my_slot].wait_ns.fetch_add(wns, std::memory_order_relaxed);
                p.threads[my_slot].contended.fetch_add(1, std::memory_order_relaxed);
                const size_t si = static_cast<size_t>(site);
                if (si < static_cast<size_t>(Site::kCount)) {
                    p.site_wait_ns[si].fetch_add(wns, std::memory_order_relaxed);
                    p.site_waits[si].fetch_add(1, std::memory_order_relaxed);
                }
                if (holder_slot < kMaxProfThreads) {
                    p.pair_ns[my_slot][holder_slot].fetch_add(wns, std::memory_order_relaxed);
                    p.pair_cnt[my_slot][holder_slot].fetch_add(1, std::memory_order_relaxed);
                }
                if (t_lr_ptr != nullptr) record_prof_lr(*t_lr_ptr, wns);
            }
        }
    }
    t_depth = depth;
    t_since = now;
}
inline void acquire(Site site = Site::kOther) { acquire_n(1, site); }

inline void release() {
    if (!enabled() || t_depth <= 0) return;
    if (--t_depth > 0) return;
    const bool prof = lockprof_enabled();
    if (n60_times_enabled() || prof) {
        const auto held_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t_since).count();
        if (held_ns > 0) {
            const uint64_t hns = static_cast<uint64_t>(held_ns);
            if (n60_times_enabled() && t_lock >= 0 && t_lock < 3) {
                n60_glock_times().hold_ns[t_lock].fetch_add(hns, std::memory_order_relaxed);
            }
            if (prof && t_prof_slot < kMaxProfThreads) {
                lockprof().threads[t_prof_slot].hold_ns.fetch_add(hns, std::memory_order_relaxed);
            }
        }
    }
    State& s = state();
    if (n60_glock_direct_enabled()) {
        constexpr uint32_t kMaxRtBurst = 4;
        std::unique_lock<std::mutex> l(s.m);
        DirectWaiter* next = nullptr;
        if (!s.direct_rt.empty() && (s.rt_streak < kMaxRtBurst || s.direct_norm.empty())) {
            next = s.direct_rt.front();
            s.direct_rt.erase(s.direct_rt.begin());
            ++s.rt_serving;
            s.rt_streak = !s.direct_norm.empty() ? (s.rt_streak + 1) : 0;
        } else if (!s.direct_norm.empty()) {
            size_t best = 0;
            if (prio_enabled()) {
                for (size_t i = 1; i < s.direct_norm.size(); ++i) {
                    const DirectWaiter* a = s.direct_norm[i];
                    const DirectWaiter* b = s.direct_norm[best];
                    if (a->prio < b->prio || (a->prio == b->prio && a->ticket < b->ticket)) best = i;
                }
            }
            next = s.direct_norm[best];
            s.direct_norm.erase(s.direct_norm.begin() + static_cast<std::ptrdiff_t>(best));
            ++s.serving;
            s.rt_streak = 0;
        } else {
            s.busy = false;
            s.owner_slot = 0xFF;
            return;
        }
        // Keep s.busy = true (direct handoff) and notify while holding s.m so
        // next cannot exit wait() / destroy its thread_local waiter before notify_one returns.
        s.owner_slot = next->slot;
        next->granted = true;
        next->cv.notify_one();
        l.unlock();
        record_n60_direct(true);
        return;
    }
    {
        std::lock_guard<std::mutex> l(s.m);
        s.busy = false;
        s.owner_slot = 0xFF;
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
inline void yield(Site site = Site::kOther) {
    if (!enabled() || t_depth <= 0) return;
    State& s = state();
    {
        std::lock_guard<std::mutex> l(s.m);
        if (s.serving == s.next && s.rt_serving == s.rt_next) return; // nobody waiting
    }
    acquire_n(release_all(), site);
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
        yield(Site::kYieldSpin);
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
        // NFS_BT_JOB_YIELD=1: do not put a solo spinning thread (notably job workers in
        // sub_0328FD14 before OSWaitSemaphore) to sleep for 50-200 us when nobody is waiting
        // on its lock. Contended backoff (others_waiting == true) stays unchanged.
        if (bt_job_yield_enabled()) {
            record_bt_job_yield_skip();
            return;
        }
        const long step = backoff_us > 0 ? std::min(backoff_us, 50L) : 50L;
        const long delay = std::min<long>(step * static_cast<long>(std::min(t_spin_streak - 1u, 4u)), 200L);
        const int depth = release_all();
        std::this_thread::sleep_for(std::chrono::microseconds(delay));
        if (lockprof_enabled()) record_guest_block(Site::kYieldSpin, static_cast<uint64_t>(delay) * 1000ull);
        acquire_n(depth, Site::kYieldSpin);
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
            if (lockprof_enabled()) record_guest_block(Site::kYieldSpin, static_cast<uint64_t>(delay) * 1000ull);
            if (cross_backoff) record_lock_backoff(delay, false);
        }
    }
    acquire_n(depth, Site::kYieldSpin);
    if (cross_backoff) t_last_yield = std::chrono::steady_clock::now();
}

// From the time calls spin loops poll: hands over only once this thread has held the lock for a time slice
// (NFS_YIELD_US; default 0 = every call. 250 tinted the road/grass yellow-green on PC 2026-12-06: the game
// times its lighting/exposure through these time reads; keep 0 unless re-verified with screenshots).

inline void yield_timed(Site site = Site::kGetSysTime) {
    if (!enabled() || t_depth <= 0) return;
    static const long quantum_us = [] { const char* v = std::getenv("NFS_YIELD_US"); return v ? std::atol(v) : 0L; }();
    if (quantum_us > 0 && std::chrono::steady_clock::now() - t_since < std::chrono::microseconds(quantum_us)) return;
    yield(site);
}

// Holds the lock for a scope on a host thread that runs guest code (no-op when already held).
struct Scope {
    int took = 0;
    explicit Scope(Site site = Site::kOther) {
        if (enabled() && t_depth == 0) {
            acquire(site);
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
