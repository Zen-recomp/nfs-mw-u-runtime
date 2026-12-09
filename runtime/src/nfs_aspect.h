#pragma once

// NFS: True arbitrary aspect ratio (e.g. NFS_ASPECT=16:10, 21:9, 1.6; default OFF).
// Header-only inline helpers so every library target (cafe_runtime, windows_runtime_core,
// host smoke tests, and final executables) can query NFS_ASPECT without extra link deps.
//
// When unset / empty / "0" / "off" / "16:9", nfs_aspect_ratio() returns 0.0f and every
// runtime and guest path behaves identically to the stock 16:9 build.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

inline constexpr float kNfsBaseAspect = 16.0f / 9.0f;

// Returns the target aspect ratio (> 0) when NFS_ASPECT is enabled and differs from 16:9,
// or 0.0f when disabled (default OFF).
inline float nfs_aspect_ratio() {
    static const float cached = []() -> float {
        const char* env = std::getenv("NFS_ASPECT");
        if (env == nullptr || env[0] == '\0') return 0.0f;
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "OFF") == 0) return 0.0f;
        double a = 0.0;
        const char* sep = std::strchr(env, ':');
        if (sep == nullptr) sep = std::strchr(env, '/');
        if (sep != nullptr) {
            const double w = std::strtod(env, nullptr);
            const double h = std::strtod(sep + 1, nullptr);
            if (w > 0.0 && h > 0.0) a = w / h;
        } else {
            a = std::strtod(env, nullptr);
        }
        if (!(a > 0.0) || !std::isfinite(a)) return 0.0f;
        a = std::clamp(a, 1.0, 4.0);
        if (std::fabs(a - static_cast<double>(kNfsBaseAspect)) < 0.002) return 0.0f;
        std::fprintf(stderr, "nfs: aspect: NFS_ASPECT=%s -> %.4f (%s)\n", env, a,
                     a < static_cast<double>(kNfsBaseAspect) ? "Vert+" : "Hor+");
        return static_cast<float>(a);
    }();
    return cached;
}

// Computes anisotropic (scale_x, scale_y) from the base uniform scale:
// - Disabled (0): out_x = base_scale, out_y = base_scale.
// - Taller than 16:9 (e.g. 16:10): keeps horizontal density (1280 * scale) and expands vertical
//   (720 * scale * (16/9)/A -> 1280x800 @1x, 1920x1200 @1.5x, 2560x1600 @2x).
// - Wider than 16:9 (e.g. 21:9): keeps vertical density (720 * scale) and expands horizontal
//   (1280 * scale * A/(16/9) -> 1680x720 @1x, 2520x1080 @1.5x, 3360x1440 @2x).
inline void nfs_aspect_scales(float base_scale, float& out_x, float& out_y) {
    const float a = nfs_aspect_ratio();
    if (a <= 0.0f) {
        out_x = base_scale;
        out_y = base_scale;
        return;
    }
    const double ratio = static_cast<double>(a) / (16.0 / 9.0);
    if (ratio < 1.0) {
        out_x = base_scale;
        out_y = static_cast<float>(static_cast<double>(base_scale) / ratio);
    } else {
        out_x = static_cast<float>(static_cast<double>(base_scale) * ratio);
        out_y = base_scale;
    }
}

// --- camera publisher for MetalFX frame interpolation ---
// Latest 3D TV perspective camera published by sub_02BB1BA0 (nfs_aspect.cpp),
// used by NFS_METALFX_INTERP=1 / NFS_METALFX_TEMPORAL=1 to compute exact camera motion vectors from depth.
struct NfsCameraSnapshot {
    uint64_t seq = 0;
    float view[16]{}; // row-vector world -> view (cam + 0x00)
    float vp[16]{};   // unjittered row-vector world -> clip (cam + 0x80)
    float near_plane = 0.25f;
    float far_plane = 2000.0f;
    float fov_y_deg = 60.0f;
    float aspect = kNfsBaseAspect;
    float jitter_x = 0.0f; // input-pixel subpixel sample offset in [-0.5, +0.5]
    float jitter_y = 0.0f;
};

inline bool nfs_temporal_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("NFS_METALFX_TEMPORAL");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

inline float nfs_halton(uint32_t index, uint32_t base) {
    float f = 1.0f;
    float r = 0.0f;
    while (index > 0u) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(index % base);
        index /= base;
    }
    return r;
}

namespace nfs_camera_detail {
inline std::mutex& mutex() {
    static std::mutex m;
    return m;
}
inline NfsCameraSnapshot& state() {
    static NfsCameraSnapshot s;
    return s;
}
inline std::atomic<uint32_t>& render_w() {
    static std::atomic<uint32_t> v{640};
    return v;
}
inline std::atomic<uint32_t>& render_h() {
    static std::atomic<uint32_t> v{360};
    return v;
}
inline std::atomic<uint32_t>& jitter_phase() {
    static std::atomic<uint32_t> v{0};
    return v;
}
} // namespace nfs_camera_detail

inline void nfs_camera_set_render_size(uint32_t w, uint32_t h) {
    if (w >= 64u && h >= 64u) {
        nfs_camera_detail::render_w().store(w, std::memory_order_relaxed);
        nfs_camera_detail::render_h().store(h, std::memory_order_relaxed);
    }
}

inline void nfs_camera_advance_jitter() {
    nfs_camera_detail::jitter_phase().fetch_add(1u, std::memory_order_relaxed);
}

inline void nfs_camera_current_jitter(float& jx, float& jy, uint32_t& rw, uint32_t& rh) {
    rw = nfs_camera_detail::render_w().load(std::memory_order_relaxed);
    rh = nfs_camera_detail::render_h().load(std::memory_order_relaxed);
    if (!nfs_temporal_enabled()) {
        jx = jy = 0.0f;
        return;
    }
    const uint32_t idx = (nfs_camera_detail::jitter_phase().load(std::memory_order_relaxed) % 16u) + 1u;
    jx = nfs_halton(idx, 2u) - 0.5f;
    jy = nfs_halton(idx, 3u) - 0.5f;
}

inline void nfs_camera_publish(const float view[16], const float vp[16], float near_plane, float far_plane,
                               float fov_y_deg, float aspect, float jitter_x = 0.0f, float jitter_y = 0.0f) {
    std::lock_guard<std::mutex> lock(nfs_camera_detail::mutex());
    NfsCameraSnapshot& s = nfs_camera_detail::state();
    // NFS draws a second, short-range camera (near 0.1, far 1000; measured 2026-12-09) between the scene camera's
    // (near 0.15, far 15000) publishes. Taken as the latest, it made the interpolation's camera motion garbage.
    // Keep the long-range one; take a short-range one only after a long run without it (another scene).
    static uint32_t skipped = 0;
    if (s.seq != 0 && far_plane < 0.5f * s.far_plane && skipped < 256) {
        ++skipped;
        return;
    }
    skipped = 0;
    std::memcpy(s.view, view, sizeof(s.view));
    std::memcpy(s.vp, vp, sizeof(s.vp));
    s.near_plane = near_plane;
    s.far_plane = far_plane;
    s.fov_y_deg = fov_y_deg;
    s.aspect = aspect;
    s.jitter_x = jitter_x;
    s.jitter_y = jitter_y;
    ++s.seq;
}

inline NfsCameraSnapshot nfs_camera_latest() {
    std::lock_guard<std::mutex> lock(nfs_camera_detail::mutex());
    return nfs_camera_detail::state();
}
