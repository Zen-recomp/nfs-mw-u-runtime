// NFS: True arbitrary aspect ratio hooks (NFS_ASPECT=16:10, 21:9, ...; default OFF).
//
// Three minimal, verified Criterion Chameleon camera/UI hooks:
// 1. sub_02BB1BA0 (3D perspective projection + frustum builder):
//    Intercepts cameras with widescreen TV aspect (~16/9 = 1.7778 or 1280/704 = 1.8182),
//    skipping square cubemap/shadow cameras (aspect ~1.0).
//    - Target < 16:9 (e.g. 16:10): Vert+ (keeps horizontal FOV fixed, widens vertical FOV).
//    - Target > 16:9 (e.g. 21:9):  Hor+  (keeps vertical FOV fixed, widens horizontal FOV).
//    Saves/restores camera parameter fields (+0x140..+0x158) around sub_02BB1BA0_orig so
//    the built projection matrix (+0x40), VP matrix (+0x80), and frustum planes (sub_02BB16D8)
//    are exact while repeated calls on the same camera and FOV lerps remain 100% idempotent.
// 2. sub_02BB3208 (orthographic projection builder, called with 6.4x3.6 for the 2D HUD camera):
//    Widens half_h (for < 16:9, e.g. 3.6 -> 4.0 on 16:10) or half_w (for > 16:9, e.g. 6.4 -> 8.4
//    on 21:9) while skipping square shadow-map ortho cameras (sub_02BB32A8, aspect == 1.0).
//    Keeps all HUD gauges, minimap, icons, and fonts 1:1 square-pixel (zero stretching).
//    Disable with NFS_ASPECT_HUD=0 for A/B comparison.
// 3. sub_026D0764 (HudAspectCorrection 9-anchor TV matrix table at 0x101DC940, DRC at 0x101DCB80):
//    Optional edge-snapping (NFS_ASPECT_HUD_EDGE=1, default OFF) shifts top/bottom (or left/right)
//    TV HUD anchors out to the expanded screen edges while leaving center (anchor 8) and DRC untouched.
//
// Diagnostics: NFS_ASPECT_DIAG=1 prints intercepted cameras/HUD overrides once to stderr.

#include "cafe/ppc_ops.h"
#include "nfs_aspect.h"
#include "os/kernel.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_set>

extern "C" uint64_t cafe_ppc_timebase(void);

extern "C" void sub_02BB1BA0_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_02BB3208_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_026D0764_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

namespace {

inline uint32_t bswap32(uint32_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
    return _byteswap_ulong(v);
#else
    return __builtin_bswap32(v);
#endif
}

inline float load_bef(const uint8_t* base, uint32_t ea) {
    uint32_t raw;
    std::memcpy(&raw, base + ea, 4);
    raw = bswap32(raw);
    float f;
    std::memcpy(&f, &raw, 4);
    return f;
}

inline void store_bef(uint8_t* base, uint32_t ea, float f) {
    uint32_t raw;
    std::memcpy(&raw, &f, 4);
    raw = bswap32(raw);
    std::memcpy(base + ea, &raw, 4);
}

inline bool aspect_hud_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("NFS_ASPECT_HUD");
        return e == nullptr || e[0] != '0';
    }();
    return on;
}

inline bool aspect_hud_edge_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("NFS_ASPECT_HUD_EDGE");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

inline bool aspect_diag_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("NFS_ASPECT_DIAG");
        return e != nullptr && e[0] != '0';
    }();
    return on;
}

std::mutex g_diag_mutex;
std::unordered_set<uint32_t> g_diag_cams;

// MetalFX frame interpolation (NFS_METALFX_INTERP=1) reads the scene camera; off, nothing here runs.
bool camera_publish_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("NFS_METALFX_INTERP");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

bool is_tv_camera_at(uint8_t* base, uint32_t cam) {
    const float a = load_bef(base, cam + 344);
    return a >= 1.70f && a <= 1.86f && load_bef(base, cam + 324) > 0.0f && load_bef(base, cam + 336) > 0.0f &&
           load_bef(base, cam + 328) > 0.0f && load_bef(base, cam + 340) > 0.0f;
}

// Called after sub_02BB1BA0_orig rebuilt the matrices, before the aspect fields are restored.
void publish_camera(uint8_t* base, uint32_t cam) {
    const float near_plane = load_bef(base, cam + 348);
    const float far_plane = load_bef(base, cam + 352);
    if (!std::isfinite(near_plane) || !std::isfinite(far_plane) || near_plane <= 0.001f || far_plane <= near_plane) return;
    float view[16], vp[16];
    for (uint32_t i = 0; i < 16; ++i) {
        view[i] = load_bef(base, cam + i * 4u);
        vp[i] = load_bef(base, cam + 128u + i * 4u);
    }
    // Not the sky's camera (at the origin) nor a reflection's (positive determinant; NFS's scene camera is negative).
    const bool at_origin = std::fabs(view[12]) < 1e-3f && std::fabs(view[13]) < 1e-3f && std::fabs(view[14]) < 1e-3f;
    const float det = view[0] * (view[5] * view[10] - view[6] * view[9]) - view[1] * (view[4] * view[10] - view[6] * view[8]) +
                      view[2] * (view[4] * view[9] - view[5] * view[8]);
    if (at_origin || det >= 0.0f) return;
    const float tany = load_bef(base, cam + 340);
    nfs_camera_publish(view, vp, near_plane, far_plane, 2.0f * std::atan(tany) * 57.29577951308232f,
                       load_bef(base, cam + 344));
}

} // namespace

PPC_FUNC(sub_02BB1BA0) {
    const float target = nfs_aspect_ratio();
    if (target <= 0.0f) {
        const uint32_t cam = ctx.r[3];
        const bool publish = camera_publish_enabled() && is_tv_camera_at(base, cam); // (judged before the call, as below)
        sub_02BB1BA0_orig(ctx, base);
        if (publish) publish_camera(base, cam);
        return;
    }

    const uint32_t cam = ctx.r[3];
    const float orig_fovx = load_bef(base, cam + 320);
    const float orig_p00 = load_bef(base, cam + 324);
    const float orig_tanx = load_bef(base, cam + 328);
    const float orig_fovy = load_bef(base, cam + 332);
    const float orig_p11 = load_bef(base, cam + 336);
    const float orig_tany = load_bef(base, cam + 340);
    const float orig_aspect = load_bef(base, cam + 344);

    // Match widescreen TV perspective cameras (~16:9 = 1.7778 or 1280/704 = 1.8182),
    // leaving square cubemap/shadow cameras (aspect == 1.0) untouched.
    const bool is_tv_camera = orig_aspect >= 1.70f && orig_aspect <= 1.86f && orig_p00 > 0.0f && orig_p11 > 0.0f &&
                              orig_tanx > 0.0f && orig_tany > 0.0f;
    if (!is_tv_camera) {
        sub_02BB1BA0_orig(ctx, base);
        return;
    }

    const float ratio = target / kNfsBaseAspect;
    const float new_aspect = orig_aspect * ratio;
    if (target < kNfsBaseAspect) {
        // Vert+ (e.g. 16:10): keep horizontal FOV fixed, widen vertical FOV.
        const float new_tany = orig_tanx / new_aspect;
        const float new_p11 = 1.0f / new_tany;
        const float new_fovy = 2.0f * std::atan(new_tany);
        store_bef(base, cam + 332, new_fovy);
        store_bef(base, cam + 336, new_p11);
        store_bef(base, cam + 340, new_tany);
        store_bef(base, cam + 344, new_aspect);
    } else {
        // Hor+ (e.g. 21:9): keep vertical FOV fixed, widen horizontal FOV.
        const float new_tanx = orig_tany * new_aspect;
        const float new_p00 = 1.0f / new_tanx;
        const float new_fovx = 2.0f * std::atan(new_tanx);
        store_bef(base, cam + 320, new_fovx);
        store_bef(base, cam + 324, new_p00);
        store_bef(base, cam + 328, new_tanx);
        store_bef(base, cam + 344, new_aspect);
    }

    if (aspect_diag_enabled()) {
        std::lock_guard<std::mutex> lock(g_diag_mutex);
        if (g_diag_cams.size() < 16 && g_diag_cams.insert(cam).second) {
            std::fprintf(stderr, "nfs: aspect: 3D cam 0x%08X aspect %.4f -> %.4f (P00 %.4f->%.4f P11 %.4f->%.4f)\n",
                         cam, orig_aspect, new_aspect, orig_p00, load_bef(base, cam + 324), orig_p11,
                         load_bef(base, cam + 336));
        }
    }

    sub_02BB1BA0_orig(ctx, base);
    if (camera_publish_enabled()) publish_camera(base, cam);

    // Restore original parameter fields so consecutive calls and per-frame FOV lerps are idempotent
    // while keeping the rebuilt projection matrix (+0x40), VP (+0x80), and frustum planes active.
    store_bef(base, cam + 320, orig_fovx);
    store_bef(base, cam + 324, orig_p00);
    store_bef(base, cam + 328, orig_tanx);
    store_bef(base, cam + 332, orig_fovy);
    store_bef(base, cam + 336, orig_p11);
    store_bef(base, cam + 340, orig_tany);
    store_bef(base, cam + 344, orig_aspect);
}

PPC_FUNC(sub_02BB3208) {
    const float target = nfs_aspect_ratio();
    if (target <= 0.0f || !aspect_hud_enabled()) {
        sub_02BB3208_orig(ctx, base);
        return;
    }

    const float half_w = static_cast<float>(ctx.f[1].ps0);
    const float half_h = static_cast<float>(ctx.f[2].ps0);
    if (half_w > 0.0f && half_h > 0.0f) {
        const float ortho_aspect = half_w / half_h;
        // Match the 16:9 2D HUD ortho camera (6.4 x 3.6); skip square shadow-map ortho cameras (aspect == 1.0).
        if (ortho_aspect >= 1.70f && ortho_aspect <= 1.86f) {
            float new_w = half_w;
            float new_h = half_h;
            if (target < kNfsBaseAspect) {
                new_h = half_h * (kNfsBaseAspect / target);
            } else {
                new_w = half_w * (target / kNfsBaseAspect);
            }
            ctx.f[1].ps0 = ctx.f[1].ps1 = new_w;
            ctx.f[2].ps0 = ctx.f[2].ps1 = new_h;
            if (aspect_diag_enabled()) {
                static bool logged = false;
                if (!logged) {
                    logged = true;
                    std::fprintf(stderr, "nfs: aspect: HUD ortho cam 0x%08X half (%.3f, %.3f) -> (%.3f, %.3f)\n",
                                 ctx.r[3], half_w, half_h, new_w, new_h);
                }
            }
        }
    }

    sub_02BB3208_orig(ctx, base);
}

PPC_FUNC(sub_026D0764) {
    sub_026D0764_orig(ctx, base);

    const float target = nfs_aspect_ratio();
    if (target <= 0.0f || !aspect_hud_enabled() || !aspect_hud_edge_enabled()) return;

    // 9 TV HUD anchor 4x4 matrices at 0x101DC940 (64 bytes each; translation tx at +48, ty at +52).
    // Indices: 0=MidLeft, 1=TopLeft, 2=TopCenter, 3=TopRight, 4=MidRight,
    //          5=BotRight, 6=BotCenter, 7=BotLeft, 8=Center. DRC table at 0x101DCB80 is untouched.
    constexpr uint32_t kTvAnchorBase = 0x101DC940u;
    if (target < kNfsBaseAspect) {
        const float dy = 360.0f * (kNfsBaseAspect / target - 1.0f);
        for (uint32_t idx : {1u, 2u, 3u}) {
            const uint32_t ea = kTvAnchorBase + idx * 64u + 52u;
            store_bef(base, ea, load_bef(base, ea) - dy);
        }
        for (uint32_t idx : {5u, 6u, 7u}) {
            const uint32_t ea = kTvAnchorBase + idx * 64u + 52u;
            store_bef(base, ea, load_bef(base, ea) + dy);
        }
    } else {
        const float dx = 640.0f * (target / kNfsBaseAspect - 1.0f);
        for (uint32_t idx : {0u, 1u, 7u}) {
            const uint32_t ea = kTvAnchorBase + idx * 64u + 48u;
            store_bef(base, ea, load_bef(base, ea) - dx);
        }
        for (uint32_t idx : {3u, 4u, 5u}) {
            const uint32_t ea = kTvAnchorBase + idx * 64u + 48u;
            store_bef(base, ea, load_bef(base, ea) + dx);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// NFS_TRUE60=1 (experimental): the game's own frame at 60 Hz instead of 30.
// The Wii U build steps its simulation with a fixed 1/30 s (.rodata 0x1000791C, read once, by sub_020BDDC4, to set
// up the frame clock: sub_02CA0EC4 stores it, sub_02CA09F8 turns it into timebase ticks) and shows a frame every 2nd
// display refresh (GX2SetSwapInterval(2), see gx2/display.cpp). The PC version of the game steps at 1/60 s.
// The frame clock sub_02CA0B3C tracks real time: each frame it hands out 1 step plus the whole steps of lag beyond a
// 10% margin, capped (max_steps, doubled at 1/60 s below), so game time stays real time down to 30 frames/s.
// 2026-12-09, M1 Air at 1280x720: 58-60 game frames/s while driving, game time 1.00 s per real second, the same
// full-throttle speed curve as at 30 fps (within ~2 km/h each second).
// NFS_TRUE60_DIAG=1 logs game frames/s, game time per real second and the step counts every 300 frames.
// ---------------------------------------------------------------------------------------------
extern "C" void sub_020BDDC4_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);
extern "C" void sub_02CA0B3C_orig(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base);

bool nfs_true60() {
    static const bool on = [] {
        const char* e = std::getenv("NFS_TRUE60");
        const bool v = e != nullptr && e[0] == '1';
        if (v) std::fprintf(stderr, "nfs: true60: game frame 1/60 s, swap interval 1 (experimental)\n");
        return v;
    }();
    return on;
}

PPC_FUNC(sub_020BDDC4) {
    if (nfs_true60()) {
        constexpr uint32_t kFrameStep = 0x1000791Cu; // 1/30.0f in the shipped game
        const float was = load_bef(base, kFrameStep);
        if (std::fabs(was - 1.0f / 30.0f) < 1e-6f) {
            store_bef(base, kFrameStep, 1.0f / 60.0f);
            std::fprintf(stderr, "nfs: true60: frame step %.6f -> %.6f\n", was, 1.0f / 60.0f);
        } else if (std::fabs(was - 1.0f / 60.0f) > 1e-6f) {
            std::fprintf(stderr, "nfs: true60: unexpected frame step %.6f, left alone\n", was);
        }
    }
    sub_020BDDC4_orig(ctx, base);
}

// Called by sub_02CA0B3C (nfs_diag_timer.cpp, which owns that hook). The steps the game uses are the return value
// (r3); *out (r6) holds the count before the cap.
void nfs_true60_clock_wait(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base) {
    // max_steps (r5) caps the game time one frame may cover: 1 step in menus and most of play, so a frame that runs
    // late slows the game down (the Wii U's slow-motion below 30). At 1/60 s steps the same cap would slow the game
    // below 60: doubled, a frame covers what it did at 30 fps (2 x 1/60 s), and below 30 the game slows as on the Wii U.
    const bool true60 = nfs_true60();
    if (true60 && ctx.r[5] > 0 && ctx.r[5] < 64) ctx.r[5] *= 2;
    const uint32_t cap = ctx.r[5];
    static const bool diag = [] {
        const char* e = std::getenv("NFS_TRUE60_DIAG");
        return e != nullptr && e[0] == '1';
    }();
    const uint32_t clock = ctx.r[3], min_steps = ctx.r[4], max_steps = ctx.r[5];
    static const bool clock_sleep = [] {
        const char* e = std::getenv("NFS_N60L_CLOCK_SLEEP");
        const bool on = e != nullptr && e[0] == '1';
        if (on) {
            std::fprintf(stderr, "nfs: n60l_clock_sleep: NFS_N60L_CLOCK_SLEEP=1 active (sleep outside glock before sub_02CA0B3C spin loop)\n");
        }
        return on;
    }();
    if (clock_sleep && clock >= 0x10000000u && base[clock + 54] == 0 &&
        !(cafe::os::current_thread() && cafe::os::current_thread()->interrupts_disabled)) {
        auto rd32 = [&](uint32_t a) {
            uint32_t raw;
            std::memcpy(&raw, base + a, 4);
            return bswap32(raw);
        };
        auto rd64 = [&](uint32_t a) {
            return (uint64_t{rd32(a)} << 32) | uint64_t{rd32(a + 4)};
        };
        const uint64_t pause_off = rd64(0x10103D70u);
        const uint64_t last_time = rd64(clock + 8u) + pause_off;
        const int64_t accum = static_cast<int64_t>(rd64(clock + 16u));
        const int64_t step_ticks = static_cast<int64_t>(rd64(clock + 32u));
        const int64_t pending = static_cast<int64_t>(static_cast<int32_t>(rd32(clock + 44u)));
        if (step_ticks > 0 && step_ticks < 62156250LL) {
            const uint64_t now_tb = cafe_ppc_timebase();
            const int64_t target = (pending + static_cast<int64_t>(static_cast<int32_t>(min_steps))) * step_ticks;
            const int64_t elapsed = static_cast<int64_t>(now_tb - last_time) + accum + step_ticks;
            const int64_t rem_ticks = target - elapsed;
            if (rem_ticks > 0 && rem_ticks < 62156250LL) {
                const int64_t rem_ns = (rem_ticks * 1000000000LL) / 62156250LL;
                if (rem_ns > 600'000 && rem_ns < 50'000'000) {
                    const int64_t sleep_ns = rem_ns - 400'000;
                    const int depth = cafe::os::glock::release_all();
                    std::this_thread::sleep_for(std::chrono::nanoseconds(sleep_ns));
                    if (cafe::os::glock::lockprof_enabled()) {
                        cafe::os::glock::record_guest_block(cafe::os::glock::Site::kGetSysTime,
                                                            static_cast<uint64_t>(sleep_ns));
                    }
                    cafe::os::glock::acquire_n(depth, cafe::os::glock::Site::kGetSysTime);
                    static std::atomic<uint64_t> sleeps{0}, slept_ns{0};
                    static std::atomic<int64_t> last_log_ms{0};
                    const uint64_t n_sl = sleeps.fetch_add(1, std::memory_order_relaxed) + 1;
                    slept_ns.fetch_add(static_cast<uint64_t>(sleep_ns), std::memory_order_relaxed);
                    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count();
                    int64_t prev = last_log_ms.load(std::memory_order_relaxed);
                    if ((n_sl == 1 || now_ms - prev >= 10000) &&
                        last_log_ms.compare_exchange_strong(prev, now_ms, std::memory_order_relaxed)) {
                        const uint64_t sl = sleeps.exchange(0, std::memory_order_relaxed);
                        const uint64_t ns = slept_ns.exchange(0, std::memory_order_relaxed);
                        std::fprintf(stderr, "nfs: n60l_clock_sleep: sleeps=%llu slept=%.2f ms (%.2f ms/sleep)\n",
                                     static_cast<unsigned long long>(sl), ns * 1e-6,
                                     sl ? (ns * 1e-6) / static_cast<double>(sl) : 0.0);
                    }
                }
            }
        }
    }
    sub_02CA0B3C_orig(ctx, base);
    if (true60) {
        // The clock's own lag does not build up in play (the game slows down when a frame runs late, as on the
        // Wii U below 30). Here: real time against the game time handed out; a whole step behind adds a step (up to
        // the cap). A gap over 0.25 s (loading, a hitch) is forgiven, not fast-forwarded.
        static std::mutex cm;
        // At most one extra step in 3 frames: an extra step costs CPU time, so catching up on every frame locks
        // the game at 30 frames/s x 2 steps (seen after 2 minutes on an M1 Air). Rationed, a Mac whose CPU cannot
        // simulate 60 steps a second settles at 45 frames/s x 1.33 steps at full game speed (M1 Air, 2026-12-09:
        // 60 for the first ~2 minutes, then 45 with and without VSync), and goes back to 60 when it can.
        static const bool n60_pace = [] {
            const char* e = std::getenv("NFS_N60_PACE");
            const bool on = e != nullptr && e[0] == '1';
            if (on) {
                std::fprintf(stderr, "nfs: n60_pace: NFS_N60_PACE=1 active (anti-spiral catchup: lag>=1.5 steps, refill 1/5)\n");
            }
            return on;
        }();
        static const bool pace_fix = [] {
            const char* e = std::getenv("NFS_GPU1080_PACE_FIX");
            const bool on = e != nullptr && e[0] == '1';
            if (on) {
                std::fprintf(stderr, "nfs: gpu1080_pace_fix: NFS_GPU1080_PACE_FIX=1 active (decay lag on 60Hz frames, prevent 50fps latch)\n");
            }
            return on;
        }();
        // NFS_N60_NOCATCHUP=1 (measuring only): no extra steps at all, so frames/s shows the real capacity
        // (the game runs slower than real time below 60) instead of settling at 50 x 1.2 steps.
        static const bool no_catchup = [] {
            const char* e = std::getenv("NFS_N60_NOCATCHUP");
            const bool on = e != nullptr && e[0] == '1';
            if (on) std::fprintf(stderr, "nfs: n60: NFS_N60_NOCATCHUP=1: no catch-up steps (measuring)\n");
            return on;
        }();
        if (no_catchup) goto n60_done; // the game's own step count, nothing added
        static double last = 0, lag = 0, tokens = 0;
        static uint64_t pace_frames = 0, pace_granted = 0, pace_absorbed = 0;
        static uint64_t fix_decayed = 0, fix_prevented = 0;
        std::lock_guard<std::mutex> lock(cm);
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        const double step = 1.0 / 60.0;
        uint32_t n = ctx.r[3];
        if (last > 0) {
            const double dt = now - last;
            lag = dt > 0.25 ? 0 : lag + dt - n * step;
            if (n60_pace) {
                ++pace_frames;
                // At 50 fps and up (dt <= 1.2 steps) keep the 1/5 anti-spiral rationing and the 1.5-step threshold.
                // Below 50 fps refill in proportion to the frame time and keep the fractional carry (cap 2.0),
                // so frames take n=2 often enough that game time matches real time down to 30 fps.
                const bool sustained_slow = dt > 1.2 * step;
                const double refill = sustained_slow ? std::clamp((dt - step) / step, 0.2, 1.0) : (1.0 / 5.0);
                const double token_cap = sustained_slow ? 2.0 : 1.0;
                const double threshold = sustained_slow ? step : (1.5 * step);
                tokens = std::min(token_cap, tokens + refill);
                const bool on_time = pace_fix && dt <= 1.15 * step;
                if (on_time && n == 1 && lag > 0.0) {
                    lag = std::max(0.0, lag - 0.5 * step);
                    ++fix_decayed;
                }
                if (lag >= threshold && n < cap && tokens >= 1.0) {
                    if (on_time) {
                        ++fix_prevented;
                    } else {
                        ++n;
                        lag -= step;
                        tokens -= 1.0;
                        ++pace_granted;
                    }
                } else if (lag >= step && n < cap) {
                    ++pace_absorbed;
                }
                if (pace_frames >= 600) {
                    std::fprintf(stderr, "nfs: n60_pace: true60 catchup granted=%llu absorbed=%llu frames=%llu\n",
                                 static_cast<unsigned long long>(pace_granted),
                                 static_cast<unsigned long long>(pace_absorbed),
                                 static_cast<unsigned long long>(pace_frames));
                    if (pace_fix) {
                        std::fprintf(stderr, "nfs: gpu1080_pace_fix: decayed=%llu prevented=%llu granted=%llu frames=%llu\n",
                                     static_cast<unsigned long long>(fix_decayed),
                                     static_cast<unsigned long long>(fix_prevented),
                                     static_cast<unsigned long long>(pace_granted),
                                     static_cast<unsigned long long>(pace_frames));
                        fix_decayed = fix_prevented = 0;
                    }
                    pace_frames = pace_granted = pace_absorbed = 0;
                }
            } else {
                tokens = std::min(1.0, tokens + 1.0 / 3.0);
                if (lag >= step && n < cap && tokens >= 1.0) {
                    ++n;
                    lag -= step;
                    tokens -= 1.0;
                }
            }
            lag = std::clamp(lag, -0.05, 0.1);
        }
        last = now;
        ctx.r[3] = n;
    }
n60_done:
    if (!diag) return;
    static std::mutex m;
    static uint64_t calls = 0, steps = 0, hist[6] = {};
    static double last = 0;
    std::lock_guard<std::mutex> lock(m);
    const uint32_t n = ctx.r[3];
    ++calls;
    steps += n;
    ++hist[std::min<uint32_t>(n, 5)];
    if (calls % 300 == 0) {
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        const double wall = last > 0 ? now - last : 0;
        last = now;
        const float step = load_bef(base, 0x1000791Cu);
        if (wall > 0)
            std::fprintf(stderr, "nfs: true60: %.1f game frames/s, game time %.3f s per real second\n", 300.0 / wall,
                         double(steps) * step / wall);
        std::fprintf(stderr, "nfs: true60: clock 0x%08X min %u max %u: %.2f steps/frame (1:%llu 2:%llu 3:%llu 4+:%llu)\n",
                     clock, min_steps, max_steps, double(steps) / 300.0, (unsigned long long)hist[1],
                     (unsigned long long)hist[2], (unsigned long long)hist[3],
                     (unsigned long long)(hist[4] + hist[5]));
        steps = 0;
        for (auto& h : hist) h = 0;
    }
}
