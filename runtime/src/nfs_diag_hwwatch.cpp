// NFS probe diagnostic (Windows): NFS_HWWATCH=<hex guest address>[,...up to 4] + NFS_HWWATCH_AT=<seconds> sets
// CPU debug-register write breakpoints on those guest words in every thread at that time, then logs each distinct
// writer once: host code offset (map with llvm-nm to the recompiled sub_), guest LR, value written. Used to find the
// code that stores the game's throttle value. Off unless set.
#ifdef _WIN32
#include "cafe/runtime.h"
#include "cafe/ppc_context.h"

#include <windows.h>
#include <tlhelp32.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace {
std::vector<uint32_t> g_watch;
std::mutex g_seen_lock;
std::set<uintptr_t> g_seen;
std::atomic<int> g_hits{0};

LONG WINAPI on_step(EXCEPTION_POINTERS* e) {
    if (e->ExceptionRecord->ExceptionCode != EXCEPTION_SINGLE_STEP) return EXCEPTION_CONTINUE_SEARCH;
    const DWORD64 dr6 = e->ContextRecord->Dr6;
    if ((dr6 & 0xF) == 0) return EXCEPTION_CONTINUE_SEARCH;
    int which = 0;
    while (which < 4 && !(dr6 & (1u << which))) ++which;
    e->ContextRecord->Dr6 = 0;
    const uintptr_t rip = static_cast<uintptr_t>(e->ContextRecord->Rip);
    const uintptr_t module = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
    bool fresh;
    {
        std::lock_guard<std::mutex> l(g_seen_lock);
        fresh = g_seen.insert(rip).second && g_seen.size() < 64;
    }
    g_hits.fetch_add(1, std::memory_order_relaxed);
    if (fresh && which < static_cast<int>(g_watch.size())) {
        uint32_t raw;
        std::memcpy(&raw, cafe::guest_pointer(g_watch[which]), 4);
        raw = __builtin_bswap32(raw);
        float f;
        std::memcpy(&f, &raw, 4);
        const cafe::PPCContext* c = cafe::current_context();
        std::fprintf(stderr, "hwwatch %08X written: host+0x%llX lr %08X value %08X (%g)%c", g_watch[which],
                     static_cast<unsigned long long>(rip - module), c ? c->lr : 0u, raw, f, 10);
    }
    return EXCEPTION_CONTINUE_EXECUTION;
}

void arm_all_threads() {
    const DWORD self = GetCurrentThreadId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    THREADENTRY32 te{sizeof(te)};
    int armed = 0;
    for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te)) {
        if (te.th32OwnerProcessID != GetCurrentProcessId() || te.th32ThreadID == self) continue;
        HANDLE h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT, FALSE, te.th32ThreadID);
        if (!h) continue;
        SuspendThread(h);
        CONTEXT ctx{};
        ctx.ContextFlags = CONTEXT_DEBUG_REGISTERS;
        if (GetThreadContext(h, &ctx)) {
            DWORD64 dr7 = 0;
            for (size_t i = 0; i < g_watch.size() && i < 4; ++i) {
                (&ctx.Dr0)[i] = reinterpret_cast<DWORD64>(cafe::guest_pointer(g_watch[i]));
                dr7 |= 1ull << (2 * i);                 // local enable
                dr7 |= 0x1ull << (16 + 4 * i);          // break on write
                dr7 |= 0x3ull << (18 + 4 * i);          // 4 bytes
            }
            ctx.Dr7 = dr7;
            if (SetThreadContext(h, &ctx)) ++armed;
        }
        ResumeThread(h);
        CloseHandle(h);
    }
    CloseHandle(snap);
    std::fprintf(stderr, "hwwatch armed in %d threads%c", armed, 10);
}

struct Starter {
    Starter() {
        const char* v = std::getenv("NFS_HWWATCH");
        if (!v) return;
        for (const char* p = v; p && *p && g_watch.size() < 4;) {
            g_watch.push_back(static_cast<uint32_t>(std::strtoul(p, nullptr, 16)));
            p = std::strchr(p, ',');
            if (p) ++p;
        }
        const char* at = std::getenv("NFS_HWWATCH_AT");
        const double seconds = at ? std::strtod(at, nullptr) : 40.0;
        AddVectoredExceptionHandler(1, on_step);
        std::thread([seconds] {
            std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
            arm_all_threads();
            for (int i = 0; i < 6; ++i) {
                std::this_thread::sleep_for(std::chrono::seconds(10));
                std::fprintf(stderr, "hwwatch hits so far %d%c", g_hits.load(), 10);
            }
        }).detach();
    }
} g_starter;
} // namespace
#endif
