#pragma once

// NFS: MetalFX quality presets, sub-1.0 render scales (0.75 / 0.5), pre-upscale AA,
// and post-upscale RCAS sharpening env helpers (all default OFF).
// Header-only inline helpers so every library/test target links cleanly without extra deps.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

enum class NfsMetalFxPreset : uint8_t {
    kOff = 0,
    kQuality = 1,     // 1.5x internal (1920x1080 / 1920x1200) -> native swapchain (2560x1600)
    kBalanced = 2,    // 1.0x internal (1280x720 / 1280x800)   -> 1080p (1728x1080 / 1920x1080)
    kPerformance = 3, // 0.75x internal (960x540 / 960x600)    -> 1080p (1728x1080 / 1920x1080)
    kUltra = 4,       // 0.5x internal (640x360 / 640x400)     -> 1080p (1728x1080 / 1920x1080)
};

inline bool nfs_ieq(const char* a, const char* b) {
    if (a == nullptr || b == nullptr) return false;
    while (*a && *b) {
        const char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a - 'A' + 'a') : *a;
        const char cb = (*b >= 'A' && *b <= 'Z') ? static_cast<char>(*b - 'A' + 'a') : *b;
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

inline NfsMetalFxPreset nfs_metalfx_preset() {
    static const NfsMetalFxPreset cached = []() -> NfsMetalFxPreset {
        const char* e = std::getenv("NFS_METALFX_PRESET");
        if (e == nullptr || e[0] == '\0' || nfs_ieq(e, "0") || nfs_ieq(e, "off")) return NfsMetalFxPreset::kOff;
        NfsMetalFxPreset p = NfsMetalFxPreset::kOff;
        if (nfs_ieq(e, "quality")) p = NfsMetalFxPreset::kQuality;
        else if (nfs_ieq(e, "balanced")) p = NfsMetalFxPreset::kBalanced;
        else if (nfs_ieq(e, "performance") || nfs_ieq(e, "perf")) p = NfsMetalFxPreset::kPerformance;
        else if (nfs_ieq(e, "ultra") || nfs_ieq(e, "ultra_performance") || nfs_ieq(e, "ultraperformance"))
            p = NfsMetalFxPreset::kUltra;
        if (p != NfsMetalFxPreset::kOff) {
            std::fprintf(stderr, "nfs: graphics: NFS_METALFX_PRESET=%s active\n", e);
        }
        return p;
    }();
    return cached;
}

inline float nfs_metalfx_preset_scale() {
    switch (nfs_metalfx_preset()) {
    case NfsMetalFxPreset::kQuality: return 1.5f;
    case NfsMetalFxPreset::kBalanced: return 1.0f;
    case NfsMetalFxPreset::kPerformance: return 0.75f;
    case NfsMetalFxPreset::kUltra: return 0.5f;
    default: return 0.0f;
    }
}

inline bool nfs_metalfx_preset_native_out() {
    return nfs_metalfx_preset() == NfsMetalFxPreset::kQuality;
}

// Optional sub-1.0 TTT2_SCALE values ("0.75" or "0.5") handled outside host::display::resolve
// so display_settings_test's fixed resolution table remains unchanged.
inline float nfs_sub1_scale(const char* env) {
    if (env == nullptr || env[0] == '\0') return 0.0f;
    char* end = nullptr;
    const double v = std::strtod(env, &end);
    if (end == env || (end && *end != '\0') || !std::isfinite(v)) return 0.0f;
    if (std::fabs(v - 0.75) < 1e-4) return 0.75f;
    if (std::fabs(v - 0.5) < 1e-4) return 0.5f;
    return 0.0f;
}

// Fractional TTT2_SCALE support (e.g. 1.25 = 1600x900 / 1600x1000) gated behind
// NFS_HD60_METALFX=1 so host::display::resolve and display_settings_test remain unchanged.
inline float nfs_hd60_scale(const char* env) {
    const char* on = std::getenv("NFS_HD60_METALFX");
    if (on == nullptr || on[0] != '1') return 0.0f;
    if (env == nullptr || env[0] == '\0') return 0.0f;
    char* end = nullptr;
    const double v = std::strtod(env, &end);
    if (end == env || (end && *end != '\0') || !std::isfinite(v)) return 0.0f;
    if (v < 0.5 || v > 4.0) return 0.0f;
    return static_cast<float>(v);
}
