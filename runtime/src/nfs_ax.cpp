// AX aux-callback registry for the NFS MW U probe (device-level API: AXRegisterAuxCallback /
// AXGetAuxCallback). Callbacks are recorded (and logged) but not yet run by the mixer.
#include "cafe/export.h"
#include "cafe/runtime.h"

#include <cstdio>
#include <mutex>

using namespace cafe;

namespace {
std::mutex g_lock;
uint32_t g_callbacks[3][4][3][2]; // device (TV, DRC, RMT) x device id x aux (A, B, C) x {callback, user}
bool in_range(uint32_t dev, uint32_t id, uint32_t aux) { return dev < 3 && id < 4 && aux < 3; }
} // namespace

// AXResult AXRegisterAuxCallback(device, deviceId, auxId, callback, userData)
CAFE_EXPORT_RAW(snd_core, AXRegisterAuxCallback) {
    const uint32_t dev = ctx.r[3], id = ctx.r[4], aux = ctx.r[5];
    std::fprintf(stderr, "ax: aux callback dev %u id %u aux %u -> %08X user %08X", dev, id, aux, ctx.r[6], ctx.r[7]);
    std::fputc('\n', stderr);
    if (!in_range(dev, id, aux)) { ctx.r[3] = uint32_t(-1); return; }
    std::lock_guard<std::mutex> l(g_lock);
    g_callbacks[dev][id][aux][0] = ctx.r[6];
    g_callbacks[dev][id][aux][1] = ctx.r[7];
    ctx.r[3] = 0;
}
// AXResult AXGetAuxCallback(device, deviceId, auxId, u32* callback, u32* userData)
CAFE_EXPORT_RAW(snd_core, AXGetAuxCallback) {
    const uint32_t dev = ctx.r[3], id = ctx.r[4], aux = ctx.r[5];
    if (!in_range(dev, id, aux)) { ctx.r[3] = uint32_t(-1); return; }
    std::lock_guard<std::mutex> l(g_lock);
    if (ctx.r[6]) *reinterpret_cast<uint32_t*>(guest_pointer(ctx.r[6])) = __builtin_bswap32(g_callbacks[dev][id][aux][0]);
    if (ctx.r[7]) *reinterpret_cast<uint32_t*>(guest_pointer(ctx.r[7])) = __builtin_bswap32(g_callbacks[dev][id][aux][1]);
    ctx.r[3] = 0;
}

// Runs every registered aux callback once per AX frame (3 ms, 96 samples at 32 kHz), as AX does after
// mixing: callback(s32** channelBuffers, void* userData, AXAuxCallbackInfo* {channels, samples}).
// EA's audio engine drives its DSP thread from its TV aux-B callback (it signals the "Dac" event), so
// without this the game's sound never starts and movies wait forever. Buses are fed silence for now.
#include "cafe/sysmem.h"
#include <cstring>
namespace {
constexpr uint32_t kAuxSamples = 96;
uint32_t g_bufs[3][3]; // device x aux bus -> guest buffer (channels * samples s32)
uint32_t g_ptrs = 0, g_info = 0;
void w32g(uint32_t a, uint32_t v) { *reinterpret_cast<uint32_t*>(guest_pointer(a)) = __builtin_bswap32(v); }
} // namespace

void nfs_add_aux_return(int device, uint32_t channel, uint32_t guest_samples); // os/ax.cpp
void nfs_run_aux_callbacks(PPCContext& ctx) {
    uint32_t calls[3][3][2];
    {
        std::lock_guard<std::mutex> l(g_lock);
        for (int d = 0; d < 3; ++d)
            for (int b = 0; b < 3; ++b) { calls[d][b][0] = g_callbacks[d][0][b][0]; calls[d][b][1] = g_callbacks[d][0][b][1]; }
    }
    if (!g_ptrs) { g_ptrs = system_alloc(4 * 8, 16); g_info = system_alloc(16, 16); }
    for (int d = 0; d < 2; ++d) {
        const uint32_t channels = d == 0 ? 6 : 4;
        for (int b = 0; b < 3; ++b) {
            if (!calls[d][b][0]) continue;
            uint32_t& buf = g_bufs[d][b];
            if (!buf) buf = system_alloc(channels * kAuxSamples * 4, 64);
            std::memset(guest_pointer(buf), 0, channels * kAuxSamples * 4);
            for (uint32_t ch = 0; ch < channels; ++ch) w32g(g_ptrs + 4 * ch, buf + 4 * ch * kAuxSamples);
            w32g(g_info, channels);
            w32g(g_info + 4, kAuxSamples);
            call_guest(ctx, calls[d][b][0], {g_ptrs, calls[d][b][1], g_info});
            for (uint32_t ch = 0; ch < channels; ++ch) nfs_add_aux_return(d, ch, buf + 4 * ch * kAuxSamples);
        }
    }
}
