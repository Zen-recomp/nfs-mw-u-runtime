#include "kernel.h"
#include "jobwait.h"
#include "host/thread_name.h"

#include "cafe/export.h"
#include "cafe/ppc_ops.h"
#include "cafe/sysmem.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <string>
#include <thread>
#include <unordered_map>

namespace cafe::os {
namespace {

using namespace osthread;

std::mutex g_kernel;
std::unordered_map<uint32_t, Thread*> g_threads; // OSThread address -> host thread
thread_local Thread* t_current = nullptr;
uint16_t g_next_thread_id = 1;
uint32_t g_sda_base = 0;
uint32_t g_sda2_base = 0;

// Guest work that must run on a thread other than the requester (thread
// deallocators run after their thread is gone).
std::deque<std::function<void(PPCContext&)>> g_deferred;
Thread* g_system_thread = nullptr;

// Guest threads may recurse deeply; give each host thread room for it.
constexpr size_t kHostStackSize = 64u << 20;

uint8_t state_of(uint32_t thread) { return *guest<uint8_t>(thread + kState); }
void set_state(uint32_t thread, uint8_t state) { *guest<uint8_t>(thread + kState) = state; }

void init_guest_thread(uint32_t thread, uint32_t entry, uint32_t stack_top, uint32_t stack_size,
                       int32_t priority, uint8_t attr) {
    std::memset(guest_pointer(thread), 0, kSize);
    // Default quantization formats, as the kernel sets for every thread.
    field<uint32_t>(thread, kGqr + 2 * 4) = 0x00040004u;
    field<uint32_t>(thread, kGqr + 3 * 4) = 0x00050005u;
    field<uint32_t>(thread, kGqr + 4 * 4) = 0x00060006u;
    field<uint32_t>(thread, kGqr + 5 * 4) = 0x00070007u;
    field<uint32_t>(thread, kMagic) = kMagicValue;
    set_state(thread, kReady);
    *guest<uint8_t>(thread + kAttr) = attr;
    field<uint16_t>(thread, kId) = g_next_thread_id++;
    field<int32_t>(thread, kSuspend) = 1;
    field<int32_t>(thread, kEffectivePriority) = priority;
    field<int32_t>(thread, kBasePriority) = priority;
    field<uint32_t>(thread, kStackBase) = stack_top;
    field<uint32_t>(thread, kStackEnd) = stack_top - stack_size;
    field<uint32_t>(thread, kEntry) = entry;
    field<uint32_t>(thread, kType) = 2; // application thread
}

int core_for(uint8_t attr, int fallback) {
    const uint8_t mask = attr & kAffinityMask;
    if (mask == 0 || mask == kAffinityMask) return fallback;
    for (int core = 0; core < 3; ++core) {
        if (mask & (1 << core)) return core;
    }
    return fallback;
}

void prepare_context(Thread* t, uint32_t argc, uint32_t argv) {
    const uint32_t thread = t->guest;
    PPCContext& ctx = t->ctx;
    ctx = PPCContext{};
    // The ABI wants a terminated back chain at the top of the stack.
    const uint32_t sp = (field<uint32_t>(thread, kStackBase) - 8) & ~7u;
    ppc::st32(guest_base(), sp, 0);
    ctx.r[1] = sp;
    ctx.r[2] = g_sda2_base;
    ctx.r[13] = g_sda_base;
    ctx.r[3] = argc;
    ctx.r[4] = argv;
    for (int i = 0; i < 8; ++i) ctx.gqr[i] = field<uint32_t>(thread, kGqr + i * 4);
    field<uint32_t>(thread, kUpir) = static_cast<uint32_t>(t->core);
    ctx.host_thread = t;
}

void finish(Thread* t, uint32_t exit_value) {
    KernelLock lock(g_kernel);
    const uint32_t thread = t->guest;
    t->finished = true;
    if (t->interrupts_disabled) {
        bool held = false;
        release_interrupt_lock_for_wait(t, held);
    }
    field<uint32_t>(thread, kExitValue) = exit_value;
    const bool detached = (*guest<uint8_t>(thread + kAttr) & kDetached) != 0;
    if (detached) {
        set_state(thread, kNone);
        const uint32_t deallocator = field<uint32_t>(thread, kDeallocator);
        if (deallocator != 0) {
            const uint32_t stack = field<uint32_t>(thread, kStackEnd);
            g_deferred.push_back([deallocator, thread, stack](PPCContext& ctx) {
                call_guest(ctx, deallocator, {thread, stack});
            });
            wake(kWaitDeferred);
        }
        g_threads.erase(thread);
    } else {
        set_state(thread, kMoribund);
    }
    wake(thread); // joiners
}


// NFS probe: NFS MW U breaks when its threads run truly in parallel (Cafe OS runs one thread per core at a
// time; Tekken's runtime does not model that yet). Until a per-core scheduler exists, every host thread
// that runs guest code is pinned to one CPU when CAFE_RPX is set (NFS_GUEST_CPU picks it, default 2).
#ifdef _WIN32
extern "C" __declspec(dllimport) void* __stdcall GetCurrentThread();
extern "C" __declspec(dllimport) unsigned long long __stdcall SetThreadAffinityMask(void*, unsigned long long);
#endif
// NFS_GUEST_CPU=n: base host CPU (default 2). NFS_PIN_MODE=core: Cafe core k -> host CPU base+2k (one host
// CPU per emulated core) CRASHES at boot 6/6 like unpinned: a cross-CPU race remains (atomics/locks); default
// NFS_PIN_MODE=one: every guest thread on the base CPU (stable; ~0.5-0.9 of one core at 30 fps on the PC).
void pin_guest_host_thread(int cafe_core) {
#ifdef _WIN32
    static const int base = [] {
        if (!std::getenv("CAFE_RPX")) return -1;
        const char* v = std::getenv("NFS_GUEST_CPU");
        return v ? std::atoi(v) : 2;
    }();
    static const bool one = [] { const char* m = std::getenv("NFS_PIN_MODE"); return !(m && std::strcmp(m, "core") == 0); }();
    if (base < 0) return;
    // With the guest lock (portable: the Mac has no affinity API) pinning is off unless NFS_PIN_MODE asks for it.
    static const bool pin_requested = std::getenv("NFS_PIN_MODE") != nullptr && std::strcmp(std::getenv("NFS_PIN_MODE"), "none") != 0;
    if (glock::enabled() && !pin_requested) return;
    const int core = cafe_core < 0 || cafe_core > 2 ? 1 : cafe_core;
    const int cpu = one ? base : base + 2 * core;
    SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
#else
    (void)cafe_core;
#endif
}

// NFS: NFS_LOCK_APART="CgsFileSystem,Load Thread" gives guest threads whose names contain one of these their own
// guest lock (index 2, unused by the single lock and by g100), so the game's streaming threads load the world while
// the main thread runs instead of queueing behind it (map pieces arriving late on the Mac's single-lock mode).
int apart_lock(uint32_t name_address) {
    if (name_address == 0) return -1;
    const std::string_view name = guest_string(name_address);
    if (glock::split_job1_enabled() && name.find("General Job Thread 1") != std::string_view::npos) {
        return 2;
    }
    static const std::string list = [] { const char* v = std::getenv("NFS_LOCK_APART"); return std::string(v ? v : ""); }();
    if (list.empty()) return -1;
    size_t at = 0;
    while (at <= list.size()) {
        const size_t comma = std::min(list.find(',', at), list.size());
        const std::string_view item(list.data() + at, comma - at);
        if (!item.empty() && name.find(item) != std::string_view::npos) return 2;
        at = comma + 1;
    }
    return -1;
}

#ifdef _WIN32
extern "C" __declspec(dllimport) int __stdcall SetThreadPriority(void*, int);
#endif

// Apple's existing NFS_THREAD_QOS already requests interactive/0 on workers.
// Leave that class's top level to MAIN and move named job workers down one
// relative notch. Do the same for audio only if it inherited interactive/0
// before it named itself. Never promote a default-QoS audio worker.
void job_priority(std::string_view name) {
    if (!jobwait::priority_enabled()) return;
    const bool main = jobwait::main_name(name);
    const bool worker = name.starts_with("General Job Thread") || name.starts_with("RWAC Job Thread");
#ifdef __APPLE__
    const bool audio = name.find("Audio") != std::string_view::npos || name.find("Sound") != std::string_view::npos ||
                       name.find("Snd") != std::string_view::npos || name.starts_with("AX");
    if (!main && !worker && !audio) return;
    if (!main && !cafe_thread_qos_enabled()) return;
    if (!main) {
        qos_class_t current{};
        int relative = 0;
        if (pthread_get_qos_class_np(pthread_self(), &current, &relative) != 0 ||
            current != QOS_CLASS_USER_INTERACTIVE || relative < 0) return;
    }
    const int rel = main ? 0 : -1;
    const int rc = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, rel);
    std::fprintf(stderr, "nfs: n60j prio %.*s interactive rel=%d rc=%d\n",
                 int(name.size()), name.data(), rel, rc);
#elif defined(_WIN32)
    (void)worker;
    if (main) {
        const int ok = SetThreadPriority(GetCurrentThread(), 1); // THREAD_PRIORITY_ABOVE_NORMAL
        std::fprintf(stderr, "nfs: n60j prio MAIN above_normal ok=%d\n", ok);
    }
#else
    (void)worker;
    if (main) std::fprintf(stderr, "nfs: n60j prio unsupported host\n");
#endif
}


void* host_main(void* argument) {
    Thread* t = static_cast<Thread*>(argument);
    pin_guest_host_thread(t->core);
    glock::t_lock = glock::lock_for_core(static_cast<int>(t->core));
    glock::set_desired_lock_ptr(&t->desired_lock);
    glock::set_lr_ptr(&t->ctx.lr);
    const uint32_t init_name_addr = field<uint32_t>(t->guest, kName);
    if (const int apart = apart_lock(init_name_addr); apart >= 0) {
        glock::t_lock = apart;
        if (glock::split_job1_enabled()) glock::record_split_job1_moved();
        std::fprintf(stderr, "ttt2: thread 0x%08X starts with its own guest lock (lock %d)\n", t->guest, apart);
    }
    bool keep_default_qos = false;
    char prof_name[32]{};
    if (init_name_addr != 0) {
        const std::string_view n = guest_string(init_name_addr);
        std::snprintf(prof_name, sizeof(prof_name), "%.*s", static_cast<int>(std::min<size_t>(n.size(), 31)), n.data());
        if (n.find("Audio") != std::string_view::npos || n.find("Sound") != std::string_view::npos ||
            n.find("Snd") != std::string_view::npos || n.find("AX") != std::string_view::npos) {
            glock::set_realtime(true);
            keep_default_qos = true;
        } else if (n.find("Input") != std::string_view::npos || n.find("Pad") != std::string_view::npos ||
                   n.find("VPAD") != std::string_view::npos || n.find("KPAD") != std::string_view::npos) {
            keep_default_qos = true;
        }
    } else {
        std::snprintf(prof_name, sizeof(prof_name), "%08X/c%d", t->guest, t->core);
    }
    glock::register_thread(prof_name, t->core);
    glock::set_priority(field<int32_t>(t->guest, kBasePriority));
    glock::acquire();
    // "OSThread address/core", for debuggers and profilers.
    char name[16];
    std::snprintf(name, sizeof(name), "%08X/%d", t->guest, t->core);
    cafe_set_thread_name(name);
    if (!keep_default_qos) cafe_set_thread_qos(name, CafeThreadQos::kUserInteractive);
    job_priority(prof_name);
    track_thread_cpu(name, t->guest);
    t_current = t;
    set_current_context(&t->ctx);
    uint32_t exit_value;
    if (setjmp(t->exit_jump) == 0) {
        const uint32_t entry = field<uint32_t>(t->guest, kEntry);
        cafe_ppc_lookup(entry)(t->ctx, guest_base());
        exit_value = t->ctx.r[3];
    } else {
        exit_value = t->ctx.r[3]; // OSExitThread left its argument here
    }
    untrack_thread_cpu();
    finish(t, exit_value);
    while (glock::held()) glock::release();
    return nullptr;
}

void start_host_thread(Thread* t) {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, kHostStackSize);
    if (pthread_create(&t->host, &attr, host_main, t) != 0) {
        fatal("cannot create a host thread for guest thread 0x%08X", t->guest);
    }
    pthread_attr_destroy(&attr);
    pthread_detach(t->host);
    t->host_started = true;
}

// Runs deferred guest work (thread deallocators) in its own context.
void* system_thread_main(void*) {
    pin_guest_host_thread(2);
    Thread* t = g_system_thread;
    track_thread_cpu(nullptr, t->guest);
    t_current = t;
    set_current_context(&t->ctx);
    glock::set_lr_ptr(&t->ctx.lr);
    glock::register_thread("cafe system", t->core);
    for (;;) {
        std::function<void(PPCContext&)> work;
        {
            KernelLock lock(g_kernel);
            ChannelWaiterGuard wg(kWaitDeferred);
            wait_channel(kWaitDeferred).wait(lock, [] { return !g_deferred.empty(); });
            work = std::move(g_deferred.front());
            g_deferred.pop_front();
        }
        {
            glock::Scope scope;
            work(t->ctx);
        }
    }
    return nullptr;
}

// A guest thread for runtime-internal work: OSThread structure and stack in
// system memory, its own context, not visible in the game's thread lists.
Thread* make_internal_thread(const char* name, uint32_t stack_size, int core) {
    const uint32_t thread = system_alloc(kSize, 8);
    const uint32_t stack = system_alloc(stack_size, 16);
    init_guest_thread(thread, 0, stack + stack_size, stack_size, 0, static_cast<uint8_t>(1u << core));
    const uint32_t name_address = system_alloc(static_cast<uint32_t>(std::strlen(name) + 1));
    std::memcpy(guest_pointer(name_address), name, std::strlen(name) + 1);
    field<uint32_t>(thread, kName) = name_address;
    set_state(thread, kRunning);
    field<int32_t>(thread, kSuspend) = 0;
    auto* t = new Thread;
    t->guest = thread;
    t->core = core;
    prepare_context(t, 0, 0);
    return t;
}

} // namespace

void bind_current_thread(Thread* t) {
    pin_guest_host_thread(t->core);
    t_current = t;
    set_current_context(&t->ctx);
    glock::set_lr_ptr(&t->ctx.lr);
}

std::mutex& kernel_mutex() { return g_kernel; }
Thread* current_thread() { return t_current; }

namespace {
constexpr size_t kChannelCount = 256;
std::atomic<uint32_t> g_channel_waiters[kChannelCount]{};
inline size_t channel_index(uint32_t key) { return static_cast<size_t>((key * 0x9E3779B1u) >> 24); }
} // namespace

std::condition_variable& wait_channel(uint32_t key) {
    static std::condition_variable channels[kChannelCount];
    return channels[channel_index(key)];
}

void add_channel_waiter(uint32_t key) {
    g_channel_waiters[channel_index(key)].fetch_add(1, std::memory_order_seq_cst);
}

void sub_channel_waiter(uint32_t key) {
    g_channel_waiters[channel_index(key)].fetch_sub(1, std::memory_order_release);
}

bool has_channel_waiters(uint32_t key) {
    return g_channel_waiters[channel_index(key)].load(std::memory_order_acquire) != 0;
}

void wake(uint32_t key) {
    if (glock::fast_sync_enabled() && !has_channel_waiters(key)) {
        glock::record_wake_skipped();
        return;
    }
    wait_channel(key).notify_all();
}

Thread* thread_for(uint32_t guest_thread) {
    const auto it = g_threads.find(guest_thread);
    return it == g_threads.end() ? nullptr : it->second;
}

Thread* create_internal_thread(const char* name, int core) {
    KernelLock lock(g_kernel);
    return make_internal_thread(name, 0x10000, core);
}


// NFS probe: NFS_DUMP_THREADS="60,90" prints every guest thread (name, state, LR, guest stack backtrace)
// at those seconds after start - for finding what a stalled title waits on.
void start_thread_dumper() {
    const char* spec = std::getenv("NFS_DUMP_THREADS");
    if (!spec) return;
    std::string times = spec;
    std::thread([times] {
        const auto start = std::chrono::steady_clock::now();
        size_t pos = 0;
        while (pos < times.size()) {
            const double at = std::atof(times.c_str() + pos);
            const size_t comma = times.find(',', pos);
            pos = comma == std::string::npos ? times.size() : comma + 1;
            std::this_thread::sleep_until(start + std::chrono::milliseconds(int64_t(at * 1000)));
            KernelLock lock(g_kernel);
            std::fprintf(stderr, "=== threads at %.0f s ===\n", at);
            for (const auto& [guest_thread, t] : g_threads) {
                const uint32_t name = field<uint32_t>(guest_thread, kName);
                std::fprintf(stderr, "thread %08X '%s' state %u core %d finished %d lr %08X sp %08X bt:", guest_thread,
                             name ? reinterpret_cast<const char*>(guest_pointer(name)) : "?", state_of(guest_thread),
                             t->core, int(t->finished), t->ctx.lr, t->ctx.r[1]);
                uint32_t sp = t->ctx.r[1];
                for (int depth = 0; depth < 12 && sp && sp < 0x50000000u; ++depth) {
                    const uint32_t next = field<uint32_t>(sp, 0);
                    if (!next || next <= sp) break;
                    std::fprintf(stderr, " %08X", static_cast<uint32_t>(field<uint32_t>(next, 4)));
                    sp = next;
                }
                std::fputc('\n', stderr);
            }
        }
    }).detach();
}

int run_main_thread(uint32_t entry, uint32_t argc, uint32_t argv, uint32_t stack_size,
                    uint32_t sda_base, uint32_t sda2_base) {
    start_thread_dumper();
    g_sda_base = sda_base;
    g_sda2_base = sda2_base;
    {
        KernelLock lock(g_kernel);
        g_system_thread = make_internal_thread("cafe system", 0x10000, 2);
        pthread_t system;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, kHostStackSize);
        pthread_create(&system, &attr, system_thread_main, nullptr);
        pthread_attr_destroy(&attr);
        pthread_detach(system);
    }

    // The main thread runs on core 1 with the stack size from the RPX file
    // info, but at least kMainStackMin: TTT2's says 64 KB, yet its main
    // thread nests two functions with 501 KB frames each (sub_02668F50 calls
    // sub_0266D4E0, reached from the menus), so the console's default thread
    // stacks must be larger (emulators that run the title give 1 MB).
    constexpr uint32_t kMainStackMin = 2u << 20;
    stack_size = std::max(stack_size, kMainStackMin);
    const uint32_t thread = system_alloc(kSize, 8);
    const uint32_t stack = system_alloc(stack_size, 16);
    auto* t = new Thread;
    {
        KernelLock lock(g_kernel);
        init_guest_thread(thread, entry, stack + stack_size, stack_size, 16, 1u << 1);
        t->guest = thread;
        t->core = 1;
        prepare_context(t, argc, argv);
        field<int32_t>(thread, kSuspend) = 0;
        set_state(thread, kRunning);
        g_threads[thread] = t;
    }
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, kHostStackSize);
    pthread_t host;
    pthread_create(&host, &attr, host_main, t);
    pthread_attr_destroy(&attr);
    pthread_join(host, nullptr);
    // Returning from the RPX entry point ends the process with its result.
    return static_cast<int32_t>(field<uint32_t>(thread, kExitValue));
}

} // namespace cafe::os

// ===================================================================== exports
namespace cafe::os {
namespace {

// TTT2_TRACE_THREADS=1 logs thread creation and changes to priorities,
// affinities and names.
bool trace_threads() {
    static const bool enabled = [] {
        const char* v = std::getenv("TTT2_TRACE_THREADS");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    return enabled;
}

GuestAddress OSGetCurrentThread() { return GuestAddress{current_thread()->guest}; }

uint32_t OSGetCoreId() { return static_cast<uint32_t>(current_thread()->core); }

bool OSCreateThread(GuestAddress thread, uint32_t entry, uint32_t argc, uint32_t argv,
                    uint32_t stack_top, uint32_t stack_size, int32_t priority, uint32_t attr) {
    KernelLock lock(g_kernel);
    if (thread_for(thread.value) != nullptr) {
        fatal("OSCreateThread on 0x%08X, which is still a live thread", thread.value);
    }
    init_guest_thread(thread.value, entry, stack_top, stack_size, priority,
                      static_cast<uint8_t>(attr));
    auto* t = new Thread;
    t->guest = thread.value;
    t->core = core_for(static_cast<uint8_t>(attr), current_thread()->core);
    prepare_context(t, argc, argv);
    g_threads[thread.value] = t;
    if (trace_threads()) {
        std::fprintf(stderr, "ttt2: thread 0x%08X created: entry 0x%08X, priority %d, attributes 0x%02X, core %d, "
                     "by 0x%08X\n", thread.value, entry, priority, attr, t->core, current_thread()->guest);
    }
    return true;
}

int32_t OSResumeThread(GuestAddress thread) {
    KernelLock lock(g_kernel);
    Thread* t = thread_for(thread.value);
    if (t == nullptr) {
        fatal("OSResumeThread on 0x%08X, which is not a thread", thread.value);
    }
    be<int32_t>& suspend = field<int32_t>(thread.value, kSuspend);
    const int32_t previous = suspend;
    if (previous > 0) {
        suspend = previous - 1;
        if (previous == 1 && !t->host_started) {
            set_state(thread.value, kRunning);
            start_host_thread(t);
        }
    }
    return previous;
}

void OSExitThread(PPCContext& ctx, uint32_t value) {
    Thread* t = current_thread();
    if (&ctx != &t->ctx) {
        fatal("OSExitThread called from a context that is not a guest thread");
    }
    ctx.r[3] = value;
    std::longjmp(t->exit_jump, 1);
}

bool OSJoinThread(PPCContext& ctx, GuestAddress thread, uint32_t* exit_value) {
    uint32_t deallocator = 0;
    {
        KernelLock lock(g_kernel);
        Thread* t = thread_for(thread.value);
        if (t == nullptr || (*guest<uint8_t>(thread.value + kAttr) & kDetached)) {
            return false;
        }
        wait_until(lock, thread.value, [&] { return t->finished; });
        if (exit_value != nullptr) {
            *reinterpret_cast<be<uint32_t>*>(exit_value) = field<uint32_t>(thread.value, kExitValue);
        }
        set_state(thread.value, kNone);
        deallocator = field<uint32_t>(thread.value, kDeallocator);
        g_threads.erase(thread.value);
        delete t;
    }
    if (deallocator != 0) {
        call_guest(ctx, deallocator, {thread.value, field<uint32_t>(thread.value, kStackEnd)});
    }
    return true;
}

void OSDetachThread(GuestAddress thread) {
    KernelLock lock(g_kernel);
    *guest<uint8_t>(thread.value + kAttr) |= kDetached;
    Thread* t = thread_for(thread.value);
    if (t != nullptr && t->finished) {
        set_state(thread.value, kNone);
        g_threads.erase(thread.value);
    }
}

bool OSIsThreadTerminated(GuestAddress thread) {
    KernelLock lock(g_kernel);
    const uint8_t state = state_of(thread.value);
    return state == kNone || state == kMoribund;
}

void OSSetThreadName(GuestAddress thread, uint32_t name) {
    Thread* target = nullptr;
    {
        KernelLock lock(g_kernel);
        field<uint32_t>(thread.value, kName) = name;
        target = thread_for(thread.value);
    }
    const int apart = apart_lock(name);
    if (t_current && t_current->guest == thread.value) {
        if (name != 0) {
            const std::string_view sv = guest_string(name);
            char buf[32]{};
            std::snprintf(buf, sizeof(buf), "%.*s", static_cast<int>(std::min<size_t>(sv.size(), 31)), sv.data());
            glock::register_thread(buf, t_current->core);
            job_priority(sv);
        }
        // A running thread naming itself: move it to its own lock now (host_main covers threads named before they start).
        if (apart >= 0 && glock::t_lock != apart) {
            const int depth = glock::release_all();
            glock::t_lock = apart;
            glock::acquire_n(depth);
            if (glock::split_job1_enabled()) glock::record_split_job1_moved();
            std::fprintf(stderr, "ttt2: thread 0x%08X has its own guest lock (lock %d)\n", thread.value, apart);
        }
    } else if (apart >= 0 && target != nullptr) {
        // Another thread named `target` after it started: schedule lock migration on its next top-level acquire.
        const int prev = target->desired_lock.exchange(apart, std::memory_order_release);
        if (prev != apart && glock::split_job1_enabled()) glock::record_split_job1_moved();
    }
    if (trace_threads()) {
        std::fprintf(stderr, "ttt2: thread 0x%08X is \"%.*s\"\n", thread.value,
                     static_cast<int>(guest_string(name).size()), guest_string(name).data());
    }
}

bool OSSetThreadPriority(GuestAddress thread, int32_t priority) {
    if (priority < 0 || priority > 31) return false;
    if (trace_threads()) std::fprintf(stderr, "ttt2: thread 0x%08X priority %d\n", thread.value, priority);
    KernelLock lock(g_kernel);
    field<int32_t>(thread.value, kBasePriority) = priority;
    field<int32_t>(thread.value, kEffectivePriority) = priority;
    if (t_current && t_current->guest == thread.value) glock::set_priority(priority);
    return true;
}

int32_t OSGetThreadPriority(GuestAddress thread) {
    KernelLock lock(g_kernel);
    return field<int32_t>(thread.value, kBasePriority);
}

bool OSSetThreadAffinity(GuestAddress thread, uint32_t affinity) {
    if (trace_threads()) std::fprintf(stderr, "ttt2: thread 0x%08X affinity 0x%X\n", thread.value, affinity);
    int new_lock = -1;
    {
        KernelLock lock(g_kernel);
        uint8_t& attr = *guest<uint8_t>(thread.value + kAttr);
        attr = static_cast<uint8_t>((attr & ~kAffinityMask) | (affinity & kAffinityMask));
        if (Thread* t = thread_for(thread.value)) {
            t->core = core_for(attr, t->core);
            field<uint32_t>(thread.value, kUpir) = static_cast<uint32_t>(t->core);
            if (t == t_current && apart_lock(field<uint32_t>(thread.value, kName)) < 0) {
                new_lock = glock::lock_for_core(t->core);
            }
        }
    }
    if (new_lock >= 0 && glock::t_lock != new_lock) {
        const int depth = glock::release_all();
        glock::t_lock = new_lock;
        glock::acquire_n(depth);
    }
    return true;
}

uint32_t OSGetThreadAffinity(GuestAddress thread) {
    KernelLock lock(g_kernel);
    return *guest<uint8_t>(thread.value + kAttr) & kAffinityMask;
}

void OSSetThreadSpecific(uint32_t slot, uint32_t value) {
    if (slot < 16) field<uint32_t>(current_thread()->guest, kSpecific + slot * 4) = value;
}

uint32_t OSSetThreadDeallocator(GuestAddress thread, uint32_t deallocator) {
    KernelLock lock(g_kernel);
    be<uint32_t>& slot = field<uint32_t>(thread.value, kDeallocator);
    const uint32_t previous = slot;
    slot = deallocator;
    return previous;
}

void OSSleepTicks(uint64_t ticks) {
    const uint64_t ns = ticks / 62156250u * 1000000000u + ticks % 62156250u * 1000000000u / 62156250u;
    KernelLock lock = lock_kernel();
    wait_until_for(lock, kWaitNothing, ns, [] { return false; }, glock::Site::kSleepTicks);
}

void OSYieldThread() {
    if (jobwait::poll_yield && jobwait::poll_yield()) return;
    if (glock::enabled()) glock::yield_spin();
    else std::this_thread::yield();
}

// Called before exit; other threads must stop touching shared state. The
// process exits right after, so there is nothing to block on.
void OSBlockThreadsOnExit() {}

} // namespace

CAFE_EXPORT(coreinit, OSGetCurrentThread, OSGetCurrentThread);
CAFE_EXPORT(coreinit, OSGetCoreId, OSGetCoreId);
CAFE_EXPORT(coreinit, OSCreateThread, OSCreateThread);
CAFE_EXPORT(coreinit, OSResumeThread, OSResumeThread);
CAFE_EXPORT(coreinit, OSExitThread, OSExitThread);
CAFE_EXPORT(coreinit, OSJoinThread, OSJoinThread);
CAFE_EXPORT(coreinit, OSDetachThread, OSDetachThread);
CAFE_EXPORT(coreinit, OSIsThreadTerminated, OSIsThreadTerminated);
CAFE_EXPORT(coreinit, OSSetThreadName, OSSetThreadName);
CAFE_EXPORT(coreinit, OSSetThreadPriority, OSSetThreadPriority);
CAFE_EXPORT(coreinit, OSGetThreadPriority, OSGetThreadPriority);
CAFE_EXPORT(coreinit, OSSetThreadAffinity, OSSetThreadAffinity);
CAFE_EXPORT(coreinit, OSGetThreadAffinity, OSGetThreadAffinity);
CAFE_EXPORT(coreinit, OSSetThreadSpecific, OSSetThreadSpecific);
CAFE_EXPORT(coreinit, OSSetThreadDeallocator, OSSetThreadDeallocator);
CAFE_EXPORT(coreinit, OSSleepTicks, OSSleepTicks);
CAFE_EXPORT(coreinit, OSYieldThread, OSYieldThread);
CAFE_EXPORT(coreinit, OSBlockThreadsOnExit, OSBlockThreadsOnExit);

} // namespace cafe::os
