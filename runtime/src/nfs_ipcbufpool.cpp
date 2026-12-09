// coreinit IPCBufPool for the NFS MW U probe. The game's statically linked HID/keyboard library carves
// fixed-size IPC messages out of a buffer it supplies. Pool handle = the buffer itself (as on the console,
// the header lives at its start); the free list is kept on the host.
#include "cafe/export.h"
#include "cafe/runtime.h"

#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

using namespace cafe;

namespace {
struct Pool { uint32_t first, size, count; std::vector<bool> used; };
std::mutex g_lock;
std::map<uint32_t, Pool> g_pools;
constexpr uint32_t kHeader = 0x44;
void wr(uint32_t a, uint32_t v) { *reinterpret_cast<uint32_t*>(guest_pointer(a)) = __builtin_bswap32(v); }
} // namespace

// IPCBufPool* IPCBufPoolCreate(void* buffer, u32 size, u32 messageSize, u32* outNumMessages, u32 unk)
CAFE_EXPORT_RAW(coreinit, IPCBufPoolCreate) {
    const uint32_t buf = ctx.r[3], size = ctx.r[4], msg = (ctx.r[5] + 0x3F) & ~0x3Fu, out = ctx.r[6];
    const uint32_t first = (buf + kHeader + 0x3F) & ~0x3Fu;
    if (!buf || !msg || first >= buf + size) { if (out) wr(out, 0); ctx.r[3] = 0; return; }
    const uint32_t count = (buf + size - first) / msg;
    std::lock_guard<std::mutex> l(g_lock);
    g_pools[buf] = Pool{first, msg, count, std::vector<bool>(count, false)};
    if (out) wr(out, count);
    ctx.r[3] = buf;
}

// void* IPCBufPoolAllocate(IPCBufPool* pool, u32 size)
CAFE_EXPORT_RAW(coreinit, IPCBufPoolAllocate) {
    std::lock_guard<std::mutex> l(g_lock);
    auto it = g_pools.find(ctx.r[3]);
    if (it == g_pools.end() || ctx.r[4] > it->second.size) { ctx.r[3] = 0; return; }
    Pool& p = it->second;
    for (uint32_t i = 0; i < p.count; ++i) {
        if (!p.used[i]) { p.used[i] = true; ctx.r[3] = p.first + i * p.size; return; }
    }
    ctx.r[3] = 0;
}

// s32 IPCBufPoolFree(IPCBufPool* pool, void* message)
CAFE_EXPORT_RAW(coreinit, IPCBufPoolFree) {
    std::lock_guard<std::mutex> l(g_lock);
    auto it = g_pools.find(ctx.r[3]);
    if (it != g_pools.end() && ctx.r[4] >= it->second.first) {
        const uint32_t i = (ctx.r[4] - it->second.first) / it->second.size;
        if (i < it->second.count) it->second.used[i] = false;
    }
    ctx.r[3] = 0;
}
