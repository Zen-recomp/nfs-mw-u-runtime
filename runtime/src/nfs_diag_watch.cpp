// NFS probe diagnostic: NFS_WATCH_WORD=<hex guest address>[,<hex>...] polls those 32-bit guest words every 5 ms on
// a host thread and logs each change (big-endian value, seconds since start). Used to follow the Origin-dialog
// crash field (object 0x3CBF44C0 + 0x358). Off unless set.
#include "cafe/runtime.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {
struct Starter {
    Starter() {
        const char* v = std::getenv("NFS_WATCH_WORD");
        if (!v) return;
        std::vector<uint32_t> addresses;
        for (const char* p = v; p && *p;) {
            addresses.push_back(static_cast<uint32_t>(std::strtoul(p, nullptr, 16)));
            p = std::strchr(p, ',');
            if (p) ++p;
        }
        std::thread([addresses] {
            const auto start = std::chrono::steady_clock::now();
            std::vector<uint32_t> last(addresses.size(), 0xDEADBEEFu);
            for (;;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                for (size_t i = 0; i < addresses.size(); ++i) {
                    if (!cafe::guest_memory_committed(addresses[i], 4)) continue;
                    uint32_t raw;
                    std::memcpy(&raw, cafe::guest_pointer(addresses[i]), 4);
                    const uint32_t value = __builtin_bswap32(raw);
                    if (value != last[i]) {
                        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                        std::fprintf(stderr, "watchword %.3f s %08X: %08X -> %08X%c", t, addresses[i], last[i], value, 10);
                        last[i] = value;
                    }
                }
            }
        }).detach();
    }
} g_starter;
} // namespace
