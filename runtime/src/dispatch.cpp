#include "cafe/generated.h"
#include "cafe/layout.h"
#include "cafe/runtime.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace cafe {
namespace {

// Open-addressing map from guest code address to native function, sized for
// a load factor under one half. Indirect calls are hot (the game makes ~470k
// static virtual calls), so a lookup is one multiply and usually one probe.
// Compact 16-byte Slot (function == nullptr marks an uncompiled guest entry).
struct Slot {
    uint32_t address;
    PPCFunc* function;
};

std::vector<Slot> g_slots;
uint64_t g_mask = 0;
std::mutex g_host_mutex;
uint32_t g_next_host_thunk = layout::kHostThunkBase;
std::vector<std::string> g_host_names;

bool fast_dispatch_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_N60L_FAST_DISPATCH");
        const bool enabled = v != nullptr && v[0] == '1';
        if (enabled) {
            std::fprintf(stderr, "nfs: n60l_fast_dispatch: NFS_N60L_FAST_DISPATCH=1 active (256-entry TLS L1 cache + 16B slots)\n");
        }
        return enabled;
    }();
    return on;
}

void record_fast_dispatch(uint32_t hits, uint32_t misses) {
    static std::atomic<uint64_t> g_hits{0}, g_misses{0};
    static std::atomic<int64_t> last_log_ms{0};
    g_hits.fetch_add(hits, std::memory_order_relaxed);
    g_misses.fetch_add(misses, std::memory_order_relaxed);
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t prev = last_log_ms.load(std::memory_order_relaxed);
    if ((prev == 0 || now_ms - prev >= 10000) &&
        last_log_ms.compare_exchange_strong(prev, now_ms, std::memory_order_relaxed)) {
        const uint64_t h = g_hits.exchange(0, std::memory_order_relaxed);
        const uint64_t m = g_misses.exchange(0, std::memory_order_relaxed);
        const double pct = (h + m) ? (100.0 * static_cast<double>(h) / static_cast<double>(h + m)) : 0.0;
        std::fprintf(stderr, "nfs: n60l_fast_dispatch: l1_hits=%llu l1_misses=%llu (hit_rate=%.1f%%)\n",
                     static_cast<unsigned long long>(h), static_cast<unsigned long long>(m), pct);
    }
}

size_t home(uint32_t address) {
    return static_cast<size_t>(((address >> 2) * 0x9E3779B97F4A7C15ull) >> 40) & g_mask;
}

void insert(uint32_t address, PPCFunc* function) {
    for (size_t i = home(address);; i = (i + 1) & g_mask) {
        Slot& slot = g_slots[i];
        if (slot.address == 0 || slot.address == address) {
            slot = {address, function};
            return;
        }
    }
}

} // namespace

void build_dispatch_table() {
    const size_t wanted = (cafe_guest_function_count + cafe_guest_import_count + 0x10000) * 2;
    size_t capacity = 1;
    while (capacity < wanted) {
        capacity <<= 1;
    }
    g_slots.assign(capacity, Slot{0, nullptr});
    g_mask = capacity - 1;
    for (size_t i = 0; i < cafe_guest_function_count; ++i) {
        const GuestFunction& f = cafe_guest_functions[i];
        insert(f.address, f.function);
    }
    // Code may take the address of an OS function (lis/addi on its stub).
    for (size_t i = 0; i < cafe_guest_import_count; ++i) {
        const GuestImport& import = cafe_guest_imports[i];
        if (!import.is_data) {
            insert(import.stub_address, import.function);
        }
    }
    (void)fast_dispatch_enabled();
}

uint32_t register_host_function(PPCFunc* function, const char* name) {
    std::lock_guard lock(g_host_mutex);
    if (g_next_host_thunk >= layout::kHostThunkLimit) {
        fatal("out of host function addresses");
    }
    const uint32_t address = g_next_host_thunk;
    g_next_host_thunk += 4;
    g_host_names.emplace_back(name);
    insert(address, function);
    return address;
}

const char* host_function_name(uint32_t address) {
    std::lock_guard lock(g_host_mutex);
    if (address < layout::kHostThunkBase || address >= g_next_host_thunk || (address & 3) != 0) return nullptr;
    return g_host_names[(address - layout::kHostThunkBase) / 4].c_str();
}

} // namespace cafe

extern "C" cafe::PPCFunc* cafe_ppc_lookup(uint32_t address) {
    using namespace cafe;
    if (fast_dispatch_enabled()) {
        struct L1Entry {
            uint32_t address;
            PPCFunc* fn;
        };
        static thread_local L1Entry t_cache[256]{};
        static thread_local uint32_t t_hits = 0, t_misses = 0;
        const uint32_t idx = ((address >> 2) ^ (address >> 10)) & 255u;
        L1Entry& entry = t_cache[idx];
        if (__builtin_expect(entry.address == address && entry.fn != nullptr, 1)) {
            if (++t_hits >= 65536u) {
                record_fast_dispatch(t_hits, t_misses);
                t_hits = t_misses = 0;
            }
            return entry.fn;
        }
        for (size_t i = home(address);; i = (i + 1) & g_mask) {
            const Slot& slot = g_slots[i];
            if (slot.address == address) {
                if (slot.function == nullptr) {
                    fatal("guest function 0x%08X was called indirectly but was not "
                          "compiled: static analysis judged it unreachable. Regenerate "
                          "with --all and report this address.",
                          address);
                }
                entry = {address, slot.function};
                if (++t_misses >= 4096u) {
                    record_fast_dispatch(t_hits, t_misses);
                    t_hits = t_misses = 0;
                }
                return slot.function;
            }
            if (slot.address == 0) {
                fatal("indirect call to 0x%08X, which is not the start of any guest "
                      "function",
                      address);
            }
        }
    }
    for (size_t i = home(address);; i = (i + 1) & g_mask) {
        const Slot& slot = g_slots[i];
        if (slot.address == address) {
            if (slot.function == nullptr) {
                fatal("guest function 0x%08X was called indirectly but was not "
                      "compiled: static analysis judged it unreachable. Regenerate "
                      "with --all and report this address.",
                      address);
            }
            return slot.function;
        }
        if (slot.address == 0) {
            fatal("indirect call to 0x%08X, which is not the start of any guest "
                  "function",
                  address);
        }
    }
}
