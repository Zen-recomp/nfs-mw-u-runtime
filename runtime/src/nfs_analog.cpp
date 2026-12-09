// NFS: analog accelerate / brake. EA's input layer maps each raw input channel to an action value with
// value = max(0, (raw - deadzone) * scale) in sub_02CA865C (r5 = mapping {+4 u16 channel index, +8 deadzone,
// +16 scale}, r6 = device {+8 channel table, 12 bytes a channel, float raw first}, r7 = action record). The Wii U
// GamePad's ZL/ZR are digital, so their channels only ever hold 0.0 / 1.0.
// Measured (PC, 2026-12-07): the GamePad device's table carries ZL in channel 10 and ZR in channel 11, each feeding
// 5-8 actions with deadzone 0, scale 1, so a raw value between 0 and 1 passes straight through.
// NFS_ANALOG_TRIGGERS=1 writes the host gamepad's real trigger position (host/window.cpp) into those two channels.
// NFS_ANALOG_FAKE=<0..1> (test): a digital ZL/ZR press (input script, keyboard) reads as that value instead of 1.
// NFS_DIAG_ANALOG=1 logs every change of a raw channel value seen here (to find the ZL/ZR channels).
#include "cafe/ppc_ops.h"
#include "os/kernel.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

extern "C" void sub_02CA865C_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {
uint32_t be32(uint8_t* base, uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); }
float bef(uint8_t* base, uint32_t a) {
    const uint32_t v = be32(base, a);
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}
std::mutex g_log;
std::unordered_map<uint64_t, uint32_t> g_last;
int g_lines = 0;
const auto g_start = std::chrono::steady_clock::now();
std::atomic<float> g_trigger[2] = {-1.0f, -1.0f}; // ZL, ZR; -1 = no gamepad

bool analog_on() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_ANALOG_TRIGGERS");
        return v == nullptr || v[0] != '0'; // default ON; =0 = digital ZL/ZR
    }();
    return on;
}
float fake_value() {
    static const float f = [] {
        const char* v = std::getenv("NFS_ANALOG_FAKE");
        return v ? static_cast<float>(std::atof(v)) : -1.0f;
    }();
    return f;
}

// The raw value for a ZL/ZR channel holding `raw` (0 or 1 from the digital button) when the host trigger is at `t`.
float analog_value(float raw, float t) {
    const float fake = fake_value();
    if (fake >= 0.0f) return raw >= 1.0f ? fake : raw;
    if (t < 0.0f) return raw;                // no gamepad: keyboard / script stay digital
    // (keyboard / script presses are already folded into t by host/window.cpp; trusting a stale digital 1 here
    // gave a one-frame full-throttle spike when releasing the trigger past halfway)
    return t > 0.03f ? std::min(t, 1.0f) : 0.0f;
}
} // namespace

void nfs_set_triggers(float left, float right) {
    g_trigger[0].store(left, std::memory_order_relaxed);
    g_trigger[1].store(right, std::memory_order_relaxed);
}

PPC_FUNC(sub_02CA865C) {
    static const bool diag = std::getenv("NFS_DIAG_ANALOG") != nullptr;
    if (analog_on() || fake_value() >= 0.0f) {
        const uint32_t channel = be32(base, ctx.r[5] + 4) >> 16;
        if (channel == 10 || channel == 11) {
            const uint32_t at = be32(base, ctx.r[6] + 8) + channel * 12;
            const float raw = bef(base, at);
            if (raw == 0.0f || raw == 1.0f) {
                const float v = analog_value(raw, g_trigger[channel - 10].load(std::memory_order_relaxed));
                uint32_t bits;
                std::memcpy(&bits, &v, 4);
                *reinterpret_cast<uint32_t*>(base + at) = __builtin_bswap32(bits);
            }
        }
    }
    if (diag) {
        const uint32_t map = ctx.r[5], dev = ctx.r[6];
        const uint32_t channel = be32(base, map + 4) >> 16;
        const uint32_t table = be32(base, dev + 8);
        const uint32_t raw = be32(base, table + channel * 12);
        const uint64_t key = (uint64_t{table} << 32) | (uint64_t{channel} << 16) | (ctx.r[7] & 0xFFFF);
        std::lock_guard<std::mutex> l(g_log);
        auto [it, fresh] = g_last.try_emplace(key, raw);
        if ((fresh || it->second != raw) && g_lines < 3000) {
            ++g_lines;
            it->second = raw;
            float f;
            std::memcpy(&f, &raw, 4);
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_start).count();
            std::fprintf(stderr, "analog %.2f map=%08X dev=%08X table=%08X ch=%u raw=%g dz=%g scale=%g out=%08X lr=%08X\n",
                         t, map, dev, table, channel, f, bef(base, map + 8), bef(base, map + 16), ctx.r[7], ctx.lr);
        }
    }
    sub_02CA865C_orig(ctx, base);
}
