// NFS probe diagnostic: NFS_MEMSNAP="40,60,72" + NFS_MEMSNAP_DIR=<dir> writes the committed guest memory in
// 0x10000000..0x50000000 to <dir>/snap_<seconds>.bin at those seconds after start (records of a big-endian-free
// header {uint32 address} followed by 64 KiB). Used to find the game's throttle value by diffing snapshots taken
// with ZR held and released (tools/wiiu/memsnap_diff.py). Off unless set; the game keeps running while it copies.
#include "cafe/runtime.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {
struct Starter {
    Starter() {
        const char* v = std::getenv("NFS_MEMSNAP");
        const char* d = std::getenv("NFS_MEMSNAP_DIR");
        if (!v || !d) return;
        std::vector<double> times;
        for (const char* p = v; p && *p;) {
            times.push_back(std::strtod(p, nullptr));
            p = std::strchr(p, ',');
            if (p) ++p;
        }
        const std::string dir = d;
        std::thread([times, dir] {
            const auto start = std::chrono::steady_clock::now();
            constexpr uint32_t kChunk = 0x10000;
            std::vector<uint8_t> copy(kChunk);
            for (const double t : times) {
                std::this_thread::sleep_until(start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                          std::chrono::duration<double>(t)));
                const std::string path = dir + "/snap_" + std::to_string(static_cast<int>(t)) + ".bin";
                FILE* f = std::fopen(path.c_str(), "wb");
                if (!f) continue;
                size_t chunks = 0;
                for (uint64_t a = 0x10000000; a < 0x50000000; a += kChunk) {
                    const uint32_t address = static_cast<uint32_t>(a);
                    if (!cafe::guest_memory_committed(address, kChunk)) continue;
                    std::memcpy(copy.data(), cafe::guest_pointer(address), kChunk);
                    std::fwrite(&address, 4, 1, f);
                    std::fwrite(copy.data(), 1, kChunk, f);
                    ++chunks;
                }
                std::fclose(f);
                std::fprintf(stderr, "nfs: memsnap %s (%zu chunks)%c", path.c_str(), chunks, 10);
            }
        }).detach();
    }
} g_starter;
} // namespace
