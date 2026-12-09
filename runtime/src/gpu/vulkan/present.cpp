#include <pthread.h>
#include "host/thread_name.h"
// Presentation: finished frames go to the window from a thread of their own.
//
// The command processor copies the TV scan buffer into one of a few
// presentation images and queues it with the time it should appear; the
// presentation thread waits until the GPU has finished it and the time has
// come, then scales it, letterboxed, into the swapchain and presents. So
// the command processor never waits for the display, and with frame
// interpolation the extra frames appear between the real ones at even
// intervals: the extra frames of a frame first, its real image last,
// 1/(59.94 * frames_per_frame_) s apart.
//
// When the display refreshes at a multiple of 60 Hz (and the driver tells
// when presents reach the screen: present waits), presentation follows the
// display instead: the thread presents at every refresh in FIFO order, the
// title's vblanks come from every 60th of a second of those refreshes, and
// each frame's images are due at fixed refreshes after the vblank its frame
// started from (present_every_refresh). So on a fixed-rate display every
// image stays on screen for the same number of refreshes, with nothing
// drifting against the display. Otherwise frames are shown at times
// (present_timed).
//
// Presentation runs on a queue of its own, a compute queue (AMD's
// asynchronous compute), with a small compute shader doing the scaling: on
// the rendering queue a present waits for everything submitted before it,
// which by then includes the next frame. Without such a queue it falls back
// to a blit on the rendering queue (queue_mutex_ serialises its use).

#include "gpu/vulkan/renderer.h"

#include "gpu/vulkan/metalfx.h"
#include "gpu/vulkan/metal_present.h"

namespace {
// NFS_METAL_PRESENT=1 (macOS): frames are shown by metal_present.mm (own CAMetalLayer and queue,
// presentDrawable:afterMinimumDuration:) instead of MoltenVK's swapchain. Measured on an M1 Air at 30 fps:
// 0-3 of every 300 frames on screen at the wrong time instead of 30-100, ~25 ms less swap-to-screen latency.
cafe::gpu::vk::MetalPresenter* g_metal_presenter = nullptr;
bool g_metal_present_failed = false;
} // namespace
#include "nfs_graphics.h"
#ifdef __APPLE__
#include <vulkan/vulkan_metal.h>
#endif

#include "gpu/gpu.h"
#include "host/timed_wait.h"
#include "host/touch_screen.h"
#include "host/window.h"

#include "cafe/runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <shaderc/shaderc.h>
#include <thread>
#include <vector>

namespace cafe::gpu::vk {
namespace {

// Enough for every image waiting for its refresh (up to a frame's lead
// ahead), the one showing and the one being copied.
constexpr uint32_t kPresentImages = 12;
// One frame of the title: the console's 59.94 Hz.
constexpr double kFramePeriod = 1001.0 / 60000.0;

double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// NFS probe: the title's own frame period, measured (smoothed) from its swaps. A 30 fps title (NFS MW U) gets its
// slots and in-between images spaced by it, not by 1/59.94 s (which showed both images 8 ms apart, then a long
// gap). Used only when the title is clearly slower than 60; NFS_PACE_FIXED=1 keeps the old spacing.
double g_title_period = 1001.0 / 60000.0;
double title_period(double now) {
    static double last = 0;
    static const bool fixed = std::getenv("NFS_PACE_FIXED") != nullptr;
    if (last != 0) {
        const double d = now - last;
        if (d > 0.005 && d < 0.2) g_title_period = g_title_period * 0.9 + d * 0.1;
    }
    last = now;
    const double base = 1001.0 / 60000.0;
    return (fixed || g_title_period < base * 1.3) ? base : g_title_period;
}
double title_step() { // the current period, without taking a new sample
    const double base = 1001.0 / 60000.0;
    static const bool fixed = std::getenv("NFS_PACE_FIXED") != nullptr;
    return (fixed || g_title_period < base * 1.3) ? base : g_title_period;
}


} // namespace

// The compute shader that scales a presentation image into the swapchain.
constexpr const char* kScaleShader = R"(#version 460
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) uniform sampler2D source;
layout(set = 0, binding = 1) writeonly uniform image2D target;
layout(push_constant) uniform Rect { ivec2 offset; ivec2 size; ivec2 extent; } rect;
void main() {
    const ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(xy, rect.extent))) return;
    const ivec2 p = xy - rect.offset;
    vec4 c = vec4(0.0, 0.0, 0.0, 1.0);
    if (all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, rect.size))) {
        c = vec4(textureLod(source, (vec2(p) + 0.5) / vec2(rect.size), 0.0).rgb, 1.0);
    }
    imageStore(target, xy, c);
}
)";

// Compute present + 5-tap AMD FSR1 RCAS sharpening (for compute_present_ queues on PC).
constexpr const char* kScaleSharpShader = R"(#version 460
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) uniform sampler2D source;
layout(set = 0, binding = 1) writeonly uniform image2D target;
layout(push_constant) uniform Rect {
    ivec2 offset;
    ivec2 size;
    ivec2 extent;
    float sharpness;
    float pad;
} rect;
vec3 fetch_clamped(vec2 uv) { return textureLod(source, clamp(uv, vec2(0.0), vec2(1.0)), 0.0).rgb; }
void main() {
    const ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(xy, rect.extent))) return;
    const ivec2 p = xy - rect.offset;
    if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, rect.size))) {
        imageStore(target, xy, vec4(0.0, 0.0, 0.0, 1.0));
        return;
    }
    const vec2 uv = (vec2(p) + 0.5) / vec2(rect.size);
    const vec2 inv_src = 1.0 / vec2(textureSize(source, 0));
    const vec3 e = fetch_clamped(uv);
    const vec3 b = fetch_clamped(uv + vec2(0.0, -inv_src.y));
    const vec3 d = fetch_clamped(uv + vec2(-inv_src.x, 0.0));
    const vec3 f = fetch_clamped(uv + vec2(inv_src.x, 0.0));
    const vec3 h = fetch_clamped(uv + vec2(0.0, inv_src.y));
    const vec3 mn = min(min(b, d), min(f, h));
    const vec3 mx = max(max(b, d), max(f, h));
    const vec3 mn2 = min(mn, e);
    const vec3 mx2 = max(mx, e);
    const vec3 hit_min = mn2 / (4.0 * mx2 + 1e-5);
    const vec3 hit_max = (1.0 - mx2) / (4.0 * mn2 - 4.0 - 1e-5);
    const vec3 lobe_rgb = max(-hit_min, hit_max);
    const float lobe = max(-0.1875, min(max(lobe_rgb.r, max(lobe_rgb.g, lobe_rgb.b)), 0.0)) * rect.sharpness;
    const vec3 color = (lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0);
    imageStore(target, xy, vec4(clamp(color, 0.0, 1.0), 1.0));
}
)";

// NFS_AA=fxaa: lightweight FXAA 3.11 Quality compute pass (runs pre-upscale at render resolution).
// Conservative thresholds + 0.50 subpix keep HUD text crisp while smoothing diagonal geometry edges.
constexpr const char* kFxaaComputeShader = R"(#version 460
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) uniform sampler2D source;
layout(set = 0, binding = 1, rgba8) writeonly uniform image2D target;
layout(push_constant) uniform Size { ivec2 size; } pc;
float luma(vec3 rgb) { return dot(rgb, vec3(0.299, 0.587, 0.114)); }
void main() {
    const ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(xy, pc.size))) return;
    const vec2 inv_sz = 1.0 / vec2(pc.size);
    const vec2 uv = (vec2(xy) + 0.5) * inv_sz;
    const vec3 rgb_m = textureLod(source, uv, 0.0).rgb;
    const float lm = luma(rgb_m);
    const float ln = luma(textureLod(source, uv + vec2(0.0, -inv_sz.y), 0.0).rgb);
    const float ls = luma(textureLod(source, uv + vec2(0.0,  inv_sz.y), 0.0).rgb);
    const float lw = luma(textureLod(source, uv + vec2(-inv_sz.x, 0.0), 0.0).rgb);
    const float le = luma(textureLod(source, uv + vec2( inv_sz.x, 0.0), 0.0).rgb);
    const float lmin = min(lm, min(min(ln, ls), min(lw, le)));
    const float lmax = max(lm, max(max(ln, ls), max(lw, le)));
    const float lrange = lmax - lmin;
    if (lrange < max(0.0833, lmax * 0.166)) {
        imageStore(target, xy, vec4(rgb_m, 1.0));
        return;
    }
    const float lnw = luma(textureLod(source, uv + vec2(-inv_sz.x, -inv_sz.y), 0.0).rgb);
    const float lne = luma(textureLod(source, uv + vec2( inv_sz.x, -inv_sz.y), 0.0).rgb);
    const float lsw = luma(textureLod(source, uv + vec2(-inv_sz.x,  inv_sz.y), 0.0).rgb);
    const float lse = luma(textureLod(source, uv + vec2( inv_sz.x,  inv_sz.y), 0.0).rgb);
    const float lns = ln + ls;
    const float lwe = lw + le;
    const float edge_h = abs(-2.0 * lw + lnw + lsw) + abs(-2.0 * lm + lns) * 2.0 + abs(-2.0 * le + lne + lse);
    const float edge_v = abs(-2.0 * ln + lnw + lne) + abs(-2.0 * lm + lwe) * 2.0 + abs(-2.0 * ls + lsw + lse);
    const bool horiz = edge_h >= edge_v;
    float l1 = horiz ? ln : lw;
    float l2 = horiz ? ls : le;
    const float g1 = abs(l1 - lm);
    const float g2 = abs(l2 - lm);
    const bool first_steep = g1 >= g2;
    const float g_scaled = 0.25 * max(g1, g2);
    float step_len = horiz ? inv_sz.y : inv_sz.x;
    float l_local_avg = 0.0;
    if (first_steep) {
        step_len = -step_len;
        l_local_avg = 0.5 * (l1 + lm);
    } else {
        l_local_avg = 0.5 * (l2 + lm);
    }
    vec2 cur_uv = uv;
    if (horiz) cur_uv.y += step_len * 0.5;
    else cur_uv.x += step_len * 0.5;
    const vec2 off = horiz ? vec2(inv_sz.x, 0.0) : vec2(0.0, inv_sz.y);
    const float kSteps[5] = float[5](1.0, 1.5, 2.0, 4.0, 12.0);
    vec2 uv1 = cur_uv - off;
    vec2 uv2 = cur_uv + off;
    float d1 = luma(textureLod(source, uv1, 0.0).rgb) - l_local_avg;
    float d2 = luma(textureLod(source, uv2, 0.0).rgb) - l_local_avg;
    bool done1 = abs(d1) >= g_scaled;
    bool done2 = abs(d2) >= g_scaled;
    for (int i = 0; i < 5 && !(done1 && done2); ++i) {
        if (!done1) {
            uv1 -= off * kSteps[i];
            d1 = luma(textureLod(source, uv1, 0.0).rgb) - l_local_avg;
            done1 = abs(d1) >= g_scaled;
        }
        if (!done2) {
            uv2 += off * kSteps[i];
            d2 = luma(textureLod(source, uv2, 0.0).rgb) - l_local_avg;
            done2 = abs(d2) >= g_scaled;
        }
    }
    const float dist1 = horiz ? (uv.x - uv1.x) : (uv.y - uv1.y);
    const float dist2 = horiz ? (uv2.x - uv.x) : (uv2.y - uv.y);
    const bool dir1 = dist1 < dist2;
    const float dist_min = min(dist1, dist2);
    const float span = max(dist1 + dist2, 1e-6);
    const bool good_span = ((dir1 ? d1 : d2) < 0.0) != (lm < l_local_avg);
    const float pix_off = good_span ? (0.5 - dist_min / span) : 0.0;
    const float l_avg = (2.0 * (lns + lwe) + (lnw + lne + lsw + lse)) * (1.0 / 12.0);
    const float sub1 = clamp(abs(l_avg - lm) / lrange, 0.0, 1.0);
    const float sub2 = (-2.0 * sub1 + 3.0) * sub1 * sub1;
    const float sub_off = sub2 * sub2 * 0.50;
    const float final_off = max(pix_off, sub_off);
    vec2 final_uv = uv;
    if (horiz) final_uv.y += final_off * step_len;
    else final_uv.x += final_off * step_len;
    imageStore(target, xy, vec4(textureLod(source, final_uv, 0.0).rgb, 1.0));
}
)";

// NFS_UPSCALE=sharp|fsr: single-pass fullscreen-triangle fragment upscaler directly into the
// swapchain (works on MoltenVK / Apple TBDR with LOAD_OP_DONT_CARE and zero intermediate texture).
constexpr const char* kUpscaleVertShader = R"(#version 460
void main() {
    const vec2 pos[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(pos[gl_VertexIndex], 0.0, 1.0);
}
)";

// Single-pass bilinear + 5-tap AMD FSR1 RCAS (Robust Contrast Adaptive Sharpening).
constexpr const char* kUpscaleSharpFrag = R"(#version 460
layout(set = 0, binding = 0) uniform sampler2D source;
layout(location = 0) out vec4 out_color;
layout(push_constant) uniform Rect {
    ivec2 offset;
    ivec2 size;
    ivec2 extent;
    float sharpness;
    float pad;
} rect;
vec3 fetch_clamped(vec2 uv) { return textureLod(source, clamp(uv, vec2(0.0), vec2(1.0)), 0.0).rgb; }
void main() {
    const vec2 p = gl_FragCoord.xy - vec2(rect.offset);
    if (any(lessThan(p, vec2(0.0))) || any(greaterThanEqual(p, vec2(rect.size)))) {
        out_color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    const vec2 uv = p / vec2(rect.size);
    const vec2 inv_src = 1.0 / vec2(textureSize(source, 0));
    const vec3 e = fetch_clamped(uv);
    const vec3 b = fetch_clamped(uv + vec2(0.0, -inv_src.y));
    const vec3 d = fetch_clamped(uv + vec2(-inv_src.x, 0.0));
    const vec3 f = fetch_clamped(uv + vec2(inv_src.x, 0.0));
    const vec3 h = fetch_clamped(uv + vec2(0.0, inv_src.y));
    // RCAS contrast-adaptive negative lobe (no ringing on hard HUD/text edges).
    const vec3 mn = min(min(b, d), min(f, h));
    const vec3 mx = max(max(b, d), max(f, h));
    const vec3 mn2 = min(mn, e);
    const vec3 mx2 = max(mx, e);
    const vec3 hit_min = mn2 / (4.0 * mx2 + 1e-5);
    const vec3 hit_max = (1.0 - mx2) / (4.0 * mn2 - 4.0 - 1e-5);
    const vec3 lobe_rgb = max(-hit_min, hit_max);
    const float lobe = max(-0.1875, min(max(lobe_rgb.r, max(lobe_rgb.g, lobe_rgb.b)), 0.0)) * rect.sharpness;
    const vec3 color = (lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0);
    out_color = vec4(clamp(color, 0.0, 1.0), 1.0);
}
)";

// Single-pass 12-tap FSR1-style Lanczos-2 (EASU-lite) + lightweight RCAS in one TBDR pass.
constexpr const char* kUpscaleFsrFrag = R"(#version 460
layout(set = 0, binding = 0) uniform sampler2D source;
layout(location = 0) out vec4 out_color;
layout(push_constant) uniform Rect {
    ivec2 offset;
    ivec2 size;
    ivec2 extent;
    float sharpness;
    float pad;
} rect;
vec3 tex(ivec2 ij, ivec2 lim) { return texelFetch(source, clamp(ij, ivec2(0), lim), 0).rgb; }
float lanczos2(float d2) {
    // Fast FSR1 polynomial approximation to Lanczos-2 on squared distance d2 in [0, 4].
    float w = clamp(1.0 - 0.25 * d2, 0.0, 1.0);
    float a = (0.4 * d2 - 1.0);
    return w * w * (a * a * (1.0 - 0.5 * d2));
}
void main() {
    const vec2 p = gl_FragCoord.xy - vec2(rect.offset);
    if (any(lessThan(p, vec2(0.0))) || any(greaterThanEqual(p, vec2(rect.size)))) {
        out_color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    const ivec2 src_sz = textureSize(source, 0);
    const ivec2 lim = src_sz - ivec2(1);
    const vec2 pp = (p / vec2(rect.size)) * vec2(src_sz) - vec2(0.5);
    const ivec2 fp = ivec2(floor(pp));
    const vec2 f = pp - vec2(fp);
    // 12-tap cross (4x4 minus the 4 corners, matching FSR1 EASU footprint).
    const vec3 b = tex(fp + ivec2( 0, -1), lim);
    const vec3 c = tex(fp + ivec2( 1, -1), lim);
    const vec3 e = tex(fp + ivec2(-1,  0), lim);
    const vec3 f0= tex(fp + ivec2( 0,  0), lim);
    const vec3 g = tex(fp + ivec2( 1,  0), lim);
    const vec3 h = tex(fp + ivec2( 2,  0), lim);
    const vec3 i = tex(fp + ivec2(-1,  1), lim);
    const vec3 j = tex(fp + ivec2( 0,  1), lim);
    const vec3 k = tex(fp + ivec2( 1,  1), lim);
    const vec3 l = tex(fp + ivec2( 2,  1), lim);
    const vec3 n = tex(fp + ivec2( 0,  2), lim);
    const vec3 o = tex(fp + ivec2( 1,  2), lim);
    const vec3 min4 = min(min(f0, g), min(j, k));
    const vec3 max4 = max(max(f0, g), max(j, k));
    vec3 acc = vec3(0.0);
    float wsum = 0.0;
    #define TAP(col, dx, dy) { vec2 d = vec2(dx, dy) - f; float w = lanczos2(dot(d, d)); acc += (col) * w; wsum += w; }
    TAP(b,  0.0, -1.0); TAP(c,  1.0, -1.0);
    TAP(e, -1.0,  0.0); TAP(f0, 0.0,  0.0); TAP(g, 1.0, 0.0); TAP(h, 2.0, 0.0);
    TAP(i, -1.0,  1.0); TAP(j,  0.0,  1.0); TAP(k, 1.0, 1.0); TAP(l, 2.0, 1.0);
    TAP(n,  0.0,  2.0); TAP(o,  1.0,  2.0);
    #undef TAP
    vec3 color = clamp(acc / max(wsum, 1e-5), min4, max4); // dering to 2x2 neighborhood
    // Mild contrast-adaptive sharpen against the 2x2 neighborhood average.
    if (rect.sharpness > 0.0) {
        const vec3 avg = 0.25 * (f0 + g + j + k);
        const vec3 hi = color - avg;
        const vec3 headroom = min(color - min4, max4 - color);
        color = clamp(color + clamp(hi * rect.sharpness, -headroom, headroom), 0.0, 1.0);
    }
    out_color = vec4(color, 1.0);
}
)";

void Renderer::start_presenter() {
    // The compute path needs a presenting compute queue and storage writes
    // to the swapchain.
    VkBool32 supported = VK_FALSE;
    if (ctx_.present_queue != VK_NULL_HANDLE) {
        vkGetPhysicalDeviceSurfaceSupportKHR(ctx_.physical, ctx_.present_family, surface_, &supported);
    }
    VkSurfaceCapabilitiesKHR caps;
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx_.physical, surface_, &caps));
    compute_present_ = supported && ctx_.storage_without_format && (caps.supportedUsageFlags & VK_IMAGE_USAGE_STORAGE_BIT) &&
                       !std::getenv("TTT2_PRESENT_BLIT");
    if (const char* u = std::getenv("NFS_UPSCALE")) {
        if (std::strcmp(u, "sharp") == 0) upscale_mode_ = 1;
        else if (std::strcmp(u, "fsr") == 0) upscale_mode_ = 2;
        if (upscale_mode_ != 0) {
            std::fprintf(stderr, "nfs: present: NFS_UPSCALE=%s active\n", u);
        }
    }
    if (const char* aa = std::getenv("NFS_AA")) {
        if (nfs_ieq(aa, "fxaa") || std::strcmp(aa, "1") == 0) {
            aa_mode_ = 1;
            std::fprintf(stderr, "nfs: present: NFS_AA=fxaa active\n");
        }
    }
    if (const char* sh = std::getenv("NFS_SHARPEN"); sh != nullptr && sh[0] != '\0') {
        sharpen_strength_ = std::clamp(static_cast<float>(std::atof(sh)), 0.0f, 1.0f);
        sharpen_explicit_ = true;
        if (sharpen_strength_ > 0.0f) {
            std::fprintf(stderr, "nfs: present: NFS_SHARPEN=%.2f active\n", static_cast<double>(sharpen_strength_));
        }
    }
    if (!compute_present_) {
        const char* why = std::getenv("TTT2_PRESENT_BLIT")      ? "TTT2_PRESENT_BLIT"
                          : ctx_.present_queue == VK_NULL_HANDLE ? "no compute-only queue"
                          : !supported                           ? "the compute queue cannot present to the window"
                          : !ctx_.storage_without_format         ? "no storage writes without a format"
                                                                 : "the swapchain takes no storage writes";
        std::fprintf(stderr, "ttt2: GPU: not presenting from a compute queue: %s\n", why);
    }
    // Whether the surface tells when presents reach the screen (needed to
    // present every refresh; the mode itself is chosen by the presentation
    // thread, for the display the window is on).
    if (ctx_.present_wait) {
        const auto get_caps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR>(
            vkGetInstanceProcAddr(ctx_.instance, "vkGetPhysicalDeviceSurfaceCapabilities2KHR"));
        VkSurfaceCapabilitiesPresentWait2KHR wait2{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR};
        VkSurfaceCapabilitiesPresentId2KHR id2{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR};
        id2.pNext = &wait2;
        VkSurfaceCapabilities2KHR caps2{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR};
        caps2.pNext = &id2;
        VkPhysicalDeviceSurfaceInfo2KHR info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR};
        info.surface = surface_;
        present_waits_ = get_caps2 != nullptr && get_caps2(ctx_.physical, &info, &caps2) == VK_SUCCESS &&
                         id2.presentId2Supported && wait2.presentWait2Supported;
    }
    present_family_ = compute_present_ ? ctx_.present_family : ctx_.queue_family;
    present_queue_handle_ = compute_present_ ? ctx_.present_queue : ctx_.queue;
    choose_presentation(host::window_refresh_rate());
    const auto compile_compute = [&](const char* src, const char* name) {
        shaderc_compile_options_t options = shaderc_compile_options_initialize();
        shaderc_compile_options_set_target_env(options, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
        shaderc_compilation_result_t result =
            shaderc_compile_into_spv(compiler_, src, std::strlen(src), shaderc_compute_shader, name, "main", options);
        shaderc_compile_options_release(options);
        if (shaderc_result_get_compilation_status(result) != shaderc_compilation_status_success) {
            fatal("Vulkan: presentation shader %s failed: %s", name, shaderc_result_get_error_message(result));
        }
        VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mci.codeSize = shaderc_result_get_length(result);
        mci.pCode = reinterpret_cast<const uint32_t*>(shaderc_result_get_bytes(result));
        VkShaderModule module = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(ctx_.device, &mci, nullptr, &module));
        shaderc_result_release(result);
        return module;
    };
    if (compute_present_) {
        VkShaderModule module = compile_compute(kScaleShader, "scale");
        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dli.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        dli.bindingCount = 2;
        dli.pBindings = bindings;
        VkDescriptorSetLayout set_layout;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx_.device, &dli, nullptr, &set_layout));
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &set_layout;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(ctx_.device, &pli, nullptr, &scale_layout_));
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main",
                     nullptr};
        cpi.layout = scale_layout_;
        VK_CHECK(vkCreateComputePipelines(ctx_.device, VK_NULL_HANDLE, 1, &cpi, nullptr, &scale_pipeline_));
        vkDestroyShaderModule(ctx_.device, module, nullptr);
        if (sharpen_strength_ > 0.0f || upscale_mode_ != 0) {
            VkShaderModule smod = compile_compute(kScaleSharpShader, "scale_sharp");
            cpi.stage.module = smod;
            VK_CHECK(vkCreateComputePipelines(ctx_.device, VK_NULL_HANDLE, 1, &cpi, nullptr, &scale_sharp_pipeline_));
            vkDestroyShaderModule(ctx_.device, smod, nullptr);
        }
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(ctx_.device, &sci, nullptr, &scale_sampler_));
    }
    if ((upscale_mode_ != 0 || aa_mode_ != 0 || sharpen_strength_ > 0.0f) && scale_sampler_ == VK_NULL_HANDLE) {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(ctx_.device, &sci, nullptr, &scale_sampler_));
    }
    if (aa_mode_ != 0) {
        VkShaderModule mod = compile_compute(kFxaaComputeShader, "fxaa");
        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dli.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        dli.bindingCount = 2;
        dli.pBindings = bindings;
        VkDescriptorSetLayout set_layout;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx_.device, &dli, nullptr, &set_layout));
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &set_layout;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(ctx_.device, &pli, nullptr, &aa_layout_));
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main",
                     nullptr};
        cpi.layout = aa_layout_;
        VK_CHECK(vkCreateComputePipelines(ctx_.device, VK_NULL_HANDLE, 1, &cpi, nullptr, &aa_pipeline_));
        vkDestroyShaderModule(ctx_.device, mod, nullptr);
    }
    if ((upscale_mode_ != 0 || sharpen_strength_ > 0.0f) && !compute_present_) {
        VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dli.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        dli.bindingCount = 1;
        dli.pBindings = &b;
        VkDescriptorSetLayout set_layout;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx_.device, &dli, nullptr, &set_layout));
        const VkPushConstantRange range{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &set_layout;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(ctx_.device, &pli, nullptr, &upscale_gfx_layout_));
    }
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = present_family_;
    pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    VK_CHECK(vkCreateCommandPool(ctx_.device, &pci, nullptr, &present_pool_));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = present_pool_;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(ctx_.device, &cai, &present_cmd_));
    if (aa_mode_ != 0) {
        VK_CHECK(vkAllocateCommandBuffers(ctx_.device, &cai, &aa_cmd_));
    }
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(ctx_.device, &fci, nullptr, &present_fence_));
    std::thread([this] { presenter_main(); }).detach();
}

// A free presentation image the size and format of the TV scan buffer.
uint32_t Renderer::take_present_image() {
    const Image& scan = scan_[0];
    std::unique_lock lock(present_mutex_);
    // Display-ready values: kept as they are (sRGB data in a UNORM image).
    const VkFormat format = scan.format == VK_FORMAT_R8G8B8A8_SRGB   ? VK_FORMAT_R8G8B8A8_UNORM
                            : scan.format == VK_FORMAT_B8G8R8A8_SRGB ? VK_FORMAT_B8G8R8A8_UNORM
                                                                     : scan.format;
    const bool fits = !present_images_.empty() && present_images_[0].width == scan.width &&
                      present_images_[0].height == scan.height && present_images_[0].format == format;
    if (!fits) {
        // Wait until the presentation thread has let go of the old images
        // (presenting every refresh, it keeps showing one until told).
        present_release_ = true;
        present_cv_.notify_all();
        present_cv_.wait(lock, [&] {
            return present_queue_.empty() && std::all_of(present_free_.begin(), present_free_.end(), [](uint8_t f) { return f; });
        });
        present_release_ = false;
        submit(true);
        for (Image& img : present_images_) destroy_image(img);
        present_images_.clear();
        for (uint32_t i = 0; i < kPresentImages; ++i) {
            present_images_.push_back(create_image(format, VK_IMAGE_ASPECT_COLOR_BIT, scan.width, scan.height, 1, 1,
                                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                                       VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                                   VK_IMAGE_VIEW_TYPE_2D, compute_present_, ctx_.metal_objects));
        }
        present_free_.assign(kPresentImages, 1);
    }
    // None free (the display stalled: a hidden window): the oldest image
    // still waiting to be shown, which a newer one supersedes anyway.
    const auto free = [&] { return std::find(present_free_.begin(), present_free_.end(), 1) != present_free_.end(); };
    if (!host::timed_wait(present_cv_, lock, std::chrono::milliseconds(20), free) && !present_queue_.empty()) {
        const uint32_t i = present_queue_.front().image;
        present_queue_.pop_front();
        stolen_images_.fetch_add(1, std::memory_order_relaxed);
        return i;
    }
    present_cv_.wait(lock, free);
    const uint32_t i = static_cast<uint32_t>(std::find(present_free_.begin(), present_free_.end(), 1) - present_free_.begin());
    present_free_[i] = 0;
    return i;
}

// Copies the TV scan buffer into a presentation image, with the overlay
// over it; `ready` is the timeline value at which the copy has finished.
uint32_t Renderer::copy_scan_to_present_image(uint64_t& ready) {
    const uint32_t i = take_present_image();
    static const bool tbdr_opt = [] {
        const char* e = std::getenv("NFS_TBDR_OPT");
        return e != nullptr && e[0] == '1';
    }();
    if (!end_rendering("present_copy") || !tbdr_opt) barrier(!tbdr_opt);
    VkImageCopy region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {scan_[0].width, scan_[0].height, 1};
    vkCmdCopyImage(cmd(), scan_[0].image, VK_IMAGE_LAYOUT_GENERAL, present_images_[i].image, VK_IMAGE_LAYOUT_GENERAL, 1,
                   &region);
    draw_overlay(present_images_[i]);
    if (overlay_capture_ >= 0) { // the TV capture again, as shown
        char name[64];
        std::snprintf(name, sizeof(name), "/tv_%04u.png", static_cast<uint32_t>(overlay_capture_));
        save_image(present_images_[i], std::string(std::getenv("TTT2_CAPTURE")) + name);
        overlay_capture_ = -1;
    }
    ready = submit(false);
    last_image_ready_ = ready;
    return i;
}

void Renderer::queue_present(const QueuedFrame& f) {
    std::lock_guard lock(present_mutex_);
    present_queue_.push_back(f);
    present_cv_.notify_all();
}

void Renderer::queue_present(uint32_t image, double time, uint64_t ready) {
    QueuedFrame f{};
    f.image = image;
    f.time = time;
    f.ready = ready;
    f.reference = slot_reference_;
    queue_present(f);
}

// Presenting every refresh: image `n` of the frame (its extra frames first,
// its real image last) is due n refresh steps after the frame's first
// image, which is due a lead after the title vblank the frame started from.
int64_t Renderer::frame_due() {
    frame_base_tick_ = tick_refresh_.load();
    if (const double tick_time = tick_time_.load(); tick_time != 0) {
        swap_delays_.push_back(static_cast<float>((now_seconds() - tick_time) * 1000.0));
    }
    return frame_base_tick_ + refresh_lead_.load();
}

void Renderer::queue_frame_image(uint32_t image, uint64_t ready, uint32_t n, bool first) {
    QueuedFrame f{};
    f.image = image;
    f.ready = ready;
    f.offset = static_cast<int32_t>(n * (refreshes_per_frame_.load() / frames_per_frame_));
    f.due = frame_base_due_ + f.offset;
    f.tick = frame_base_tick_;
    f.first = first;
    queue_present(f);
}

// Frame pacing. Every frame the title renders gets a display slot: one
// title frame (1/59.94 s) after the previous slot, or, if the title fell
// behind, a lead time after its swap. Its extra frames show in the slot at
// even steps and its real image last, so the screen gets a frame every
// 1/(59.94 K) s however unevenly the frames finish. The lead time is the
// time a frame needs to finish on the GPU: it grows when the presentation
// thread finds a frame not ready at its time and shrinks slowly while every
// frame is early.
double Renderer::frame_slot() {
    const double now = now_seconds();
    slot_reference_ = now;
    const double lead = present_lead_.load();
    const double period = title_period(now);
    double slot = last_slot_ + period;
    if (slot < now + lead - period / 2 || slot > now + lead + period) slot = now + lead; // behind, or a stall
    slot = std::max(slot, now + lead * 0.5);
    last_slot_ = slot;
    return slot;
}

// The title finished a frame (swap): shown in its slot, or, with
// interpolation, after the extra frames the replays render.
void Renderer::show_frame() {
    previous_frame_ready_ = last_image_ready_;
    if (!scan_valid_[0]) return;
    sequence_saving_ = sequence_left_ > 0;
    if (sequence_saving_) {
        --sequence_left_;
        ++sequence_frame_;
        save_sequence_image(frames_per_frame_);
    }
    uint64_t ready = 0;
    const uint32_t image = copy_scan_to_present_image(ready);
    if (frames_per_frame_ == 1) {
        if (every_refresh_) {
            frame_base_due_ = frame_due();
            queue_frame_image(image, ready, 0, true);
        } else {
            queue_present(image, frame_slot(), ready);
        }
        return;
    }
    if (pending_real_ != UINT32_MAX) { // a frame without replays
        if (every_refresh_) {
            frame_base_due_ = frame_due();
            queue_frame_image(pending_real_, pending_ready_, frames_per_frame_ - 1, true);
        } else {
            queue_present(pending_real_, frame_slot() + (frames_per_frame_ - 1) * title_step() / frames_per_frame_,
                          pending_ready_);
        }
    }
    pending_real_ = image;
    pending_ready_ = ready;
    extra_frames_ = 0;
}

// A replay finished: the extra frames go out first in the frame's slot,
// 1/K of a frame apart.
void Renderer::show_extra_frame() {
    if (!scan_valid_[0]) return;
    // TTT2_CAPTURE: the extra frames of a captured frame as tvx_<index>_<n>.png.
    if (captured_frame_ >= 0 && static_cast<uint64_t>(captured_frame_) + 1 == frame_number_) {
        if (const char* dir = std::getenv("TTT2_CAPTURE")) {
            char name[64];
            std::snprintf(name, sizeof(name), "/tvx_%04u_%u.png", captured_index_, extra_frames_ + 1);
            save_image(scan_[0], std::string(dir) + name);
        }
    }
    if (sequence_saving_) save_sequence_image(extra_frames_ + 1);
    uint64_t ready = 0;
    const uint32_t image = copy_scan_to_present_image(ready);
    if (every_refresh_) {
        if (extra_frames_ == 0) frame_base_due_ = frame_due();
        queue_frame_image(image, ready, extra_frames_, extra_frames_ == 0);
    } else {
        if (extra_frames_ == 0) frame_base_time_ = frame_slot();
        queue_present(image, frame_base_time_ + extra_frames_ * title_step() / frames_per_frame_, ready);
    }
    ++extra_frames_;
}

void Renderer::finish_frame_presentation() {
    if (pending_real_ == UINT32_MAX) return;
    if (every_refresh_) {
        if (extra_frames_ == 0) frame_base_due_ = frame_due();
        queue_frame_image(pending_real_, pending_ready_, frames_per_frame_ - 1, extra_frames_ == 0);
    } else {
        // (Without extra frames the real image still comes last in its slot.)
        const double start = extra_frames_ ? frame_base_time_ : frame_slot();
        const double time = start + (frames_per_frame_ - 1) * title_step() / frames_per_frame_;
        queue_present(pending_real_, time, pending_ready_);
    }
    pending_real_ = UINT32_MAX;
}

// ---------------------------------------------------------- presentation thread

// Pacing statistics, every ten seconds: the spacing of presents and how late
// they are against their scheduled time (presentation thread only).
void Renderer::note_presentation(double scheduled, double presented) {
    static std::vector<double> intervals;
    static double last = 0, window = presented, late_total = 0;
    static uint32_t late = 0;
    if (last != 0) intervals.push_back((presented - last) * 1000.0);
    last = presented;
    const double lateness = (presented - scheduled) * 1000.0;
    late_total += std::max(lateness, 0.0);
    if (lateness > 2.0) ++late;
    if (presented - window < 10.0 || intervals.empty()) return;
    std::vector<double> sorted = intervals;
    std::sort(sorted.begin(), sorted.end());
    double mean = 0;
    for (double v : sorted) mean += v;
    mean /= sorted.size();
    const auto pct = [&](double p) { return sorted[std::min(sorted.size() - 1, static_cast<size_t>(p * sorted.size()))]; };
    std::fprintf(stderr,
                 "ttt2: present: %.1f/s, interval mean %.2f ms, 5%% %.2f, 50%% %.2f, 95%% %.2f, max %.2f; "
                 "%u more than 2 ms late, %.2f ms late on average; lead %.1f ms\n",
                 sorted.size() / (presented - window), mean, pct(0.05), pct(0.5), pct(0.95), sorted.back(), late,
                 late_total / (sorted.size() + 1), present_lead_.load() * 1000.0);
    intervals.clear();
    late = 0;
    late_total = 0;
    window = presented;
}

// How to present on a display refreshing `hz` times a second: at every
// refresh when the surface tells when presents reach the screen, the
// display refreshes a whole number of times (two or more) per title frame
// and the frame's images divide them evenly; else at times. (At 60 Hz
// presenting every refresh would only add its queue's latency.)
void Renderer::choose_presentation(double hz) {
    const uint32_t per_frame = static_cast<uint32_t>(std::lround(hz / 60.0));
    const bool every = present_waits_ && compute_present_ && per_frame >= 2 &&
                       std::fabs(hz / 60.0 - per_frame) < 0.01 * per_frame && per_frame % frames_per_frame_ == 0 &&
                       !std::getenv("TTT2_PRESENT_TIMED");
    if (every) {
        refreshes_per_frame_.store(per_frame);
        refresh_period_ = 1.0 / hz;
    }
    every_refresh_.store(every);
    static double printed_hz = 0;
    static bool printed_every = false;
    if (hz == printed_hz && every == printed_every) return;
    printed_hz = hz;
    printed_every = every;
    std::fprintf(stderr, "ttt2: GPU: presenting from %s", compute_present_ ? "a compute queue" : "the rendering queue");
    if (every) {
        std::fprintf(stderr, ", every refresh of a %.2f Hz display (%u per title frame)\n", hz, per_frame);
    } else {
        std::fprintf(stderr, " at times (a %.2f Hz display%s)\n", hz, present_waits_ ? "" : ", no present waits");
    }
}

void Renderer::presenter_main() {
    cafe_set_thread_name("present");
    track_thread_cpu("present");
    // The mode follows the window's display: chosen again when the window
    // moves to another display or its mode changes, or when the display
    // turns out to refresh at another rate than reported.
    for (;;) {
        const float reported = host::window_refresh_rate();
        choose_presentation(measured_hz_ > 0 ? measured_hz_ : reported);
        if (every_refresh_) {
            present_every_refresh(reported);
        } else {
            gpu::host_vsync_stopped(); // the title's timer takes over at once
            present_timed(reported);
        }
        if (host::window_refresh_rate() != reported) measured_hz_ = 0;
    }
}

void Renderer::present_timed(float reported_hz) {
    while (host::window_refresh_rate() == reported_hz) {
        QueuedFrame f;
        {
            std::unique_lock lock(present_mutex_);
            present_cv_.wait(lock, [&] { return !present_queue_.empty(); });
            f = present_queue_.front();
            present_queue_.pop_front();
        }
        // Finished on the GPU first, then shown at its time.
        uint64_t done = 0;
        VK_CHECK(vkGetSemaphoreCounterValue(ctx_.device, timeline_, &done));
        const bool waited = done < f.ready;
        if (waited) {
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.semaphoreCount = 1;
            wi.pSemaphores = &timeline_;
            wi.pValues = &f.ready;
            VK_CHECK(vkWaitSemaphores(ctx_.device, &wi, 10'000'000'000ull));
        }
        const double ready_at = now_seconds();
        // The lead is how long frames take from their swap until the GPU has
        // finished them: the 98th percentile of the last 240, plus a
        // millisecond (stalls over 30 ms, such as loading, are not measures).
        static std::vector<double> needs;
        static size_t next_need = 0;
        // (A frame already finished when its turn came needed no more lead.)
        const double need = waited ? ready_at - f.reference : 0.0;
        if (need >= 0 && need < 0.030) {
            if (needs.size() < 240) needs.push_back(need);
            else needs[next_need++ % needs.size()] = need;
            if (needs.size() >= 30 && next_need % 30 == 0) {
                std::vector<double> sorted = needs;
                std::sort(sorted.begin(), sorted.end());
                const double p98 = sorted[sorted.size() * 98 / 100];
                present_lead_.store(std::clamp(p98 + 0.001, 0.001, 0.0167));
                static const bool trace = std::getenv("TTT2_TRACE_PACING") != nullptr;
                if (trace && next_need % 240 == 0) {
                    const auto at = [&](int p) { return sorted[std::min(sorted.size() - 1, sorted.size() * p / 100)] * 1000; };
                    size_t zero = 0;
                    for (double v : sorted) zero += v == 0;
                    std::fprintf(stderr, "pacing: need 50%% %.2f 90%% %.2f 98%% %.2f 99%% %.2f max %.2f ms; %zu/%zu ready in time\n",
                                 at(50), at(90), at(98), at(99), sorted.back() * 1000, zero, sorted.size());
                }
            }
        }
        if (f.time == 0) f.time = now_seconds(); // queued while presenting every refresh: now
        const double wait = f.time - now_seconds();
        if (wait > 0) std::this_thread::sleep_for(std::chrono::duration<double>(std::min(wait, 0.1)));
        present_image(f.image, f.ready);
        note_presentation(f.time, now_seconds());
        {
            std::lock_guard lock(present_mutex_);
            present_free_[f.image] = 1;
            present_cv_.notify_all();
        }
    }
}

// Presenting every refresh. FIFO presentation shows one image per refresh
// and drops none; the thread keeps a few presents ahead of the screen and,
// each time the oldest reaches it (a present wait), queues the next: the
// newest complete image due at the refresh it will show at, else the one
// already showing again. Every refreshes_per_frame_-th refresh is a title
// vblank; a frame's images are due a lead after the vblank its frame
// started from, the lead being what frames have needed (all but the
// slowest 1% over the last ten seconds, more at once when frames keep
// coming late). Refreshes are counted one per present, and by time from
// the last present the thread waited for (a refresh the screen showed
// twice because a present came late); the time between such presents also
// checks the display's rate. It returns when the mode should be chosen
// again.
void Renderer::present_every_refresh(float reported_hz) {
    const int64_t per_frame = refreshes_per_frame_.load();
    const double period = refresh_period_;
    // Presents kept ahead: enough for about 8 ms, what KWin needs between a
    // commit and the refresh that shows it plus how late it tells (3 at
    // 240 Hz, 2 at 120 Hz).
    static const char* queue_override = std::getenv("TTT2_PRESENT_QUEUE");
    const size_t queued = queue_override ? static_cast<size_t>(std::clamp(std::atoi(queue_override), 1, 4))
                                         : static_cast<size_t>(std::clamp(1 + std::ceil(0.008 / period), 2.0, 4.0));
    const uint64_t stall_ns = static_cast<uint64_t>(std::max(0.025, (queued + 1) * period) * 1e9);
    refresh_lead_.store(static_cast<int32_t>(per_frame + queued - 1));
    {
        // Images queued in the other mode: due at once.
        std::lock_guard lock(present_mutex_);
        for (QueuedFrame& f : present_queue_) {
            f.due = INT64_MIN;
            f.first = false;
        }
    }
    std::deque<uint64_t> in_flight; // presents not yet seen on screen
    uint64_t generation = swapchain_generation_;
    int64_t& refresh = refresh_count_;
    int64_t& last_tick = last_tick_;
    int64_t anchor_refresh = 0;
    double anchor_time = 0; // the last present waited for: its refresh and when it was seen (0: none)
    double last_waited = 0;  // when the last present waited for was seen
    uint32_t since_waited = 0;
    bool behind = false;     // the last present waited for came a refresh late: so far unconfirmed
    bool unanchored = true;  // no count by time since the last title vblank
    std::vector<double> periods; // one refresh, between presents waited for one after the other
    uint32_t faster_windows = 0; // windows in a row measuring a faster display than reported
    uint32_t showing = UINT32_MAX; // the image presented last
    uint64_t showing_ready = 0;
    int64_t showing_from = 0;
    // Statistics, every ten seconds.
    uint32_t refreshes = 0, images = 0, late = 0, missed = 0, dropped = 0, stalls = 0;
    uint32_t lengths[4] = {};
    double window = now_seconds();
    std::vector<int32_t> needs;      // refreshes from a frame's vblank until its first image was complete
    std::deque<int64_t> late_frames; // when frames needed more than the lead
    static const bool trace = std::getenv("TTT2_TRACE_PACING") != nullptr;
    // Shows the newest complete image at once (presents failing or not
    // reaching the screen), so the queue keeps draining. Under present_mutex_.
    const auto drain = [&] {
        uint64_t done = 0;
        VK_CHECK(vkGetSemaphoreCounterValue(ctx_.device, timeline_, &done));
        bool first = true;
        while (!present_queue_.empty() && done >= present_queue_.front().ready) {
            if (showing != UINT32_MAX) {
                present_free_[showing] = 1;
                if (first) {
                    ++lengths[std::clamp<int64_t>(refresh + 1 - showing_from, 1, 4) - 1];
                    ++images;
                } else {
                    ++dropped;
                }
            }
            first = false;
            showing = present_queue_.front().image;
            showing_ready = present_queue_.front().ready;
            showing_from = refresh + 1;
            present_queue_.pop_front();
        }
        present_cv_.notify_all();
    };
    while (host::window_refresh_rate() == reported_hz) {
        {
            std::unique_lock lock(present_mutex_);
            // The GPU thread replaces the images: let go of all of them.
            const auto release = [&] {
                if (showing != UINT32_MAX) present_free_[showing] = 1;
                for (const QueuedFrame& f : present_queue_) present_free_[f.image] = 1;
                present_queue_.clear();
                showing = UINT32_MAX;
                present_cv_.notify_all();
            };
            if (present_release_) release();
            // The first image (it sets the swapchain's format and size).
            if (showing == UINT32_MAX) {
                for (;;) {
                    present_cv_.wait(lock, [&] { return !present_queue_.empty(); });
                    if (!present_release_) break;
                    release();
                }
                const QueuedFrame f = present_queue_.front();
                present_queue_.pop_front();
                showing = f.image;
                showing_ready = f.ready;
                showing_from = refresh + 1;
            }
        }
        if (generation != swapchain_generation_) { // presents to an old swapchain are gone
            generation = swapchain_generation_;
            in_flight.clear();
            anchor_time = 0;
            unanchored = true;
        }
        if (in_flight.size() >= queued) {
            VkPresentWait2InfoKHR wi{VK_STRUCTURE_TYPE_PRESENT_WAIT_2_INFO_KHR};
            wi.presentId = in_flight.front();
            wi.timeout = 0;
            VkResult r = ctx_.wait_for_present(ctx_.device, swapchain_, &wi);
            const bool waited = r == VK_TIMEOUT; // else it was on screen already
            if (waited) {
                wi.timeout = stall_ns;
                r = ctx_.wait_for_present(ctx_.device, swapchain_, &wi);
            }
            if (r == VK_TIMEOUT) {
                // Not reaching the screen (a hidden window): the title's own
                // timer takes over its vblanks; show the newest image.
                // (The count by time goes on from the last present seen:
                // the blanks the timer gives meanwhile count against it.)
                ++stalls;
                std::lock_guard lock(present_mutex_);
                drain();
                continue;
            }
            in_flight.pop_front();
            if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_ERROR_SURFACE_LOST_KHR) {
                in_flight.clear();
                anchor_time = 0;
                unanchored = true;
            } else if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
                check_failed("vkWaitForPresent2KHR", r, __FILE__, __LINE__);
            } else {
                const double t = now_seconds();
                int64_t shown = refresh + 1; // FIFO: one refresh per present
                ++since_waited;
                bool reanchor = waited;
                if (anchor_time != 0) {
                    const double elapsed = (t - anchor_time) / period;
                    if (waited) {
                        // Refreshes the screen showed an image again (a present
                        // too late for its refresh) are in the time; a single
                        // late wake-up is too, so it counts once the next
                        // present shows it as well (measured from the same
                        // present: a repeat moves every later present).
                        const int64_t by_time = anchor_refresh + static_cast<int64_t>(std::floor(elapsed + 0.3));
                        if (by_time > shown && !behind) {
                            behind = true;
                            reanchor = false;
                        } else if (by_time > shown) {
                            missed += static_cast<uint32_t>(by_time - shown);
                            shown = by_time;
                            behind = false;
                        } else {
                            behind = false;
                            // One refresh apart, waited for one after the other
                            // with presents queued behind: the display's period.
                            if (since_waited == 1 && last_waited != 0 && t - last_waited < 1.5 * period) {
                                periods.push_back(t - last_waited);
                            }
                        }
                    } else {
                        // Already on screen: the thread fell behind and the
                        // screen may have shown an image again meanwhile; at
                        // least the refreshes since the anchor, less those the
                        // presents still queued may take.
                        const int64_t by_time = anchor_refresh + static_cast<int64_t>(std::floor(elapsed)) -
                                                static_cast<int64_t>(in_flight.size());
                        if (by_time > shown) {
                            missed += static_cast<uint32_t>(by_time - shown);
                            shown = by_time;
                        }
                    }
                }
                if (anchor_time == 0) behind = false; // nothing to confirm it against
                if (reanchor) {
                    // A part of a refresh left over (a display slower than
                    // reported by other than a whole factor) carries over;
                    // small ones (drift, jitter) do not.
                    const double carried = anchor_time + static_cast<double>(shown - anchor_refresh) * period;
                    anchor_time = anchor_time != 0 && t - carried > 0.15 * period ? carried : t;
                    anchor_refresh = shown;
                }
                if (waited) {
                    last_waited = t;
                    since_waited = 0;
                }
                refreshes += static_cast<uint32_t>(shown - refresh);
                refresh = shown;
            }
        }
        // The title's vblanks, at every per_frame-th refresh (each one
        // passed, up to a few after a stall).
        if (const int64_t tick = refresh / per_frame * per_frame; tick > last_tick) {
            // (Rounded up: an old tick from another rate need not be a multiple.)
            const int64_t passed =
                last_tick < 0 ? 1 : std::clamp<int64_t>((tick - last_tick + per_frame - 1) / per_frame, 1, 4);
            last_tick = tick;
            if (anchor_time != 0) tick_time_.store(now_seconds());
            tick_refresh_.store(tick);
            // Counted without time since the last vblank (after a stall, a
            // new swapchain, a mode change): blanks the title's timer gave
            // meanwhile are not in `passed`.
            if (unanchored) gpu::forget_timer_vsyncs();
            unanchored = anchor_time == 0;
            gpu::host_vsync(static_cast<uint32_t>(passed));
        }
        // The refresh the next present shows at, and its image.
        const int64_t at = refresh + static_cast<int64_t>(in_flight.size()) + 1;
        {
            uint64_t done = 0;
            VK_CHECK(vkGetSemaphoreCounterValue(ctx_.device, timeline_, &done));
            std::lock_guard lock(present_mutex_);
            int32_t chosen = -1;
            for (size_t i = 0; i < present_queue_.size(); ++i) {
                QueuedFrame& f = present_queue_[i];
                if (!f.seen_ready && done >= f.ready) {
                    f.seen_ready = true;
                    if (f.first) {
                        const int32_t need = static_cast<int32_t>(std::max<int64_t>(0, at - f.tick - f.offset));
                        // Stalls (loading) over two frames are not measures.
                        if (need <= 3 * per_frame + static_cast<int32_t>(queued)) {
                            needs.push_back(need);
                            // Late more than once in the last second: more lead
                            // now (a single late frame, such as one compiling a
                            // shader, is not worth the latency).
                            if (need > refresh_lead_.load()) {
                                late_frames.push_back(at);
                                while (!late_frames.empty() && late_frames.front() < at - 60 * per_frame) {
                                    late_frames.pop_front();
                                }
                                if (late_frames.size() >= 2) {
                                    refresh_lead_.store(need);
                                    late_frames.clear();
                                }
                            }
                        }
                    }
                }
                if (f.due <= at && !f.seen_ready && !f.counted_late) {
                    f.counted_late = true;
                    ++late;
                }
                if (f.due <= at && f.seen_ready) chosen = static_cast<int32_t>(i);
            }
            if (chosen >= 0) {
                for (int32_t i = 0; i < chosen; ++i) {
                    present_free_[present_queue_[i].image] = 1;
                    ++dropped;
                }
                if (showing != UINT32_MAX) {
                    present_free_[showing] = 1;
                    ++lengths[std::clamp<int64_t>(at - showing_from, 1, 4) - 1];
                    ++images;
                }
                showing = present_queue_[chosen].image;
                showing_ready = present_queue_[chosen].ready;
                showing_from = at;
                present_queue_.erase(present_queue_.begin(), present_queue_.begin() + chosen + 1);
                present_cv_.notify_all();
            }
        }
        if (present_image(showing, showing_ready, present_id_ + 1)) {
            in_flight.push_back(++present_id_);
        } else {
            // Not presented (a new swapchain, a minimised window): keep the
            // queue moving.
            in_flight.clear();
            anchor_time = 0;
            unanchored = true;
            {
                std::lock_guard lock(present_mutex_);
                drain();
            }
            std::this_thread::sleep_for(std::chrono::duration<double>(period));
        }

        // The display's own rate, from presents waited for one after the
        // other: faster than reported (a plausible rate, two windows in a
        // row) chooses the mode again, else the title's vblanks would come
        // too fast. (A slower display, or a compositor skipping refreshes,
        // is counted by time.)
        if (periods.size() >= 240) {
            std::nth_element(periods.begin(), periods.begin() + periods.size() / 2, periods.end());
            const double measured = periods[periods.size() / 2];
            periods.clear();
            faster_windows = measured > 1.0 / 500 && measured < 0.98 * period ? faster_windows + 1 : 0;
            if (faster_windows >= 2) {
                measured_hz_ = 1.0 / measured;
                std::fprintf(stderr, "ttt2: GPU: the display refreshes at %.2f Hz, not %.2f\n", measured_hz_, 1.0 / period);
                break;
            }
        }

        const double now = now_seconds();
        if (now - window >= 10.0) {
            // The lead: what the last ten seconds' frames needed, all but
            // the slowest 1%.
            std::sort(needs.begin(), needs.end());
            if (needs.size() >= 100) refresh_lead_.store(std::max(needs[needs.size() * 99 / 100], 1));
            const uint32_t stolen = stolen_images_.exchange(0, std::memory_order_relaxed);
            const uint32_t shown = std::max(1u, lengths[0] + lengths[1] + lengths[2] + lengths[3]);
            std::fprintf(stderr,
                         "ttt2: present: %.1f refreshes/s, %.1f images/s shown for 1/2/3/4+ refreshes: "
                         "%.1f/%.1f/%.1f/%.1f%%; %u late, %u missed refreshes, %u dropped%s; lead %d refreshes (%.1f ms)\n",
                         refreshes / (now - window), images / (now - window), 100.0 * lengths[0] / shown,
                         100.0 * lengths[1] / shown, 100.0 * lengths[2] / shown, 100.0 * lengths[3] / shown, late, missed,
                         dropped + stolen, stalls ? ", stalled" : "", refresh_lead_.load(),
                         refresh_lead_.load() * period * 1000.0);
            if (trace && !needs.empty()) {
                const auto at_pct = [&](size_t p) { return needs[std::min(needs.size() - 1, needs.size() * p / 100)]; };
                std::fprintf(stderr, "pacing: need 50%% %d, 90%% %d, 99%% %d, max %d refreshes\n", at_pct(50), at_pct(90),
                             at_pct(99), needs.back());
            }
            needs.clear();
            refreshes = images = late = missed = dropped = stalls = 0;
            std::fill(std::begin(lengths), std::end(lengths), 0u);
            window = now;
        }
    }
    // Leaving the mode: the image showing goes back; queued ones stay.
    std::lock_guard lock(present_mutex_);
    if (showing != UINT32_MAX) present_free_[showing] = 1;
    present_cv_.notify_all();
}

void Renderer::create_swapchain(VkFormat image_format, const char* why) {
    VkSurfaceCapabilitiesKHR caps;
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx_.physical, surface_, &caps));
    uint32_t count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(ctx_.physical, surface_, &count, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(ctx_.physical, surface_, &count, formats.data());
    // The TV image holds display-ready values: present them unconverted
    // (a UNORM swapchain written by the scaling shader, or for the blit one
    // of the image's own kind).
    const bool srgb = !compute_present_ && (image_format == VK_FORMAT_R8G8B8A8_SRGB || image_format == VK_FORMAT_B8G8R8A8_SRGB);
    VkSurfaceFormatKHR chosen = formats[0];
    for (const auto& f : formats) {
        const bool f_srgb = f.format == VK_FORMAT_B8G8R8A8_SRGB || f.format == VK_FORMAT_R8G8B8A8_SRGB;
        const bool f_unorm = f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM;
        const bool storage = !compute_present_ || (ctx_.format_features(f.format) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
        if (((srgb && f_srgb) || (!srgb && f_unorm)) && storage) {
            chosen = f;
            break;
        }
    }
    uint32_t mode_count = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(ctx_.physical, surface_, &mode_count, nullptr);
    std::vector<VkPresentModeKHR> modes(mode_count);
    vkGetPhysicalDeviceSurfacePresentModesKHR(ctx_.physical, surface_, &mode_count, modes.data());
    // Presenting every refresh: FIFO, one image per refresh. Else frames are
    // presented at chosen times: show each at the next refresh.
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    swapchain_every_refresh_ = every_refresh_.load();
    // NFS_VSYNC=1 (settings window "VSync on"): always FIFO = wait for the display's refresh, never tear.
    static const bool vsync = [] {
        const char* v = std::getenv("NFS_VSYNC");
        return v != nullptr && v[0] == '1';
    }();
    if (!swapchain_every_refresh_ && !vsync) {
        for (VkPresentModeKHR m : modes) {
            if (m == VK_PRESENT_MODE_MAILBOX_KHR) mode = m;
        }
        if (mode == VK_PRESENT_MODE_FIFO_KHR) {
            for (VkPresentModeKHR m : modes) {
                if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) mode = m;
            }
        }
    }
    uint32_t width, height;
    host::drawable_size(width, height);
    if (caps.currentExtent.width != UINT32_MAX) {
        width = caps.currentExtent.width;
        height = caps.currentExtent.height;
    }
    width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
    height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);

    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    if (swapchain_every_refresh_) {
        sci.flags = VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR | VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR;
    }
    sci.surface = surface_;
    // Every refresh: two queued, one on screen, one being written.
    sci.minImageCount = std::max(caps.minImageCount, swapchain_every_refresh_ ? 5u : 3u);
    if (caps.maxImageCount) sci.minImageCount = std::min(sci.minImageCount, caps.maxImageCount);
    sci.imageFormat = chosen.format;
    sci.imageColorSpace = chosen.colorSpace;
    sci.imageExtent = {width, height};
    sci.imageArrayLayers = 1;
    sci.imageUsage = compute_present_ ? VK_IMAGE_USAGE_STORAGE_BIT
                                      : VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = mode;
    sci.clipped = VK_TRUE;
    sci.oldSwapchain = swapchain_;
    VkSwapchainKHR swapchain;
    VK_CHECK(vkCreateSwapchainKHR(ctx_.device, &sci, nullptr, &swapchain));
    if (swapchain_) {
        if (compute_present_) {
            vkQueueWaitIdle(present_queue_handle_);
        } else {
            std::lock_guard lock(queue_mutex_);
            vkQueueWaitIdle(present_queue_handle_);
        }
        for (VkImageView v : swapchain_views_) vkDestroyImageView(ctx_.device, v, nullptr);
        swapchain_views_.clear();
        vkDestroySwapchainKHR(ctx_.device, swapchain_, nullptr);
    }
    swapchain_ = swapchain;
    ++swapchain_generation_;
    swapchain_format_ = chosen.format;
    swapchain_extent_ = sci.imageExtent;
    vkGetSwapchainImagesKHR(ctx_.device, swapchain_, &count, nullptr);
    // Logged when its size, mode or image count differs from the last line's;
    // one just like it at most once a second (a driver that calls every
    // present suboptimal re-creates it each time), the ones left out counted.
    static double logged = -1;
    static uint32_t unlogged = 0;
    static uint32_t logged_width = 0, logged_height = 0, logged_count = 0;
    static VkPresentModeKHR logged_mode = VK_PRESENT_MODE_FIFO_KHR;
    const bool repeat = logged >= 0 && width == logged_width && height == logged_height && mode == logged_mode &&
                        count == logged_count;
    if (const double now = now_seconds(); !repeat || now - logged >= 1.0) {
        const char* const name = mode == VK_PRESENT_MODE_MAILBOX_KHR     ? "mailbox"
                                 : mode == VK_PRESENT_MODE_IMMEDIATE_KHR ? "immediate"
                                                                         : "FIFO";
        std::fprintf(stderr, "ttt2: GPU: swapchain %ux%u, %s, %u images (%s", width, height, name, count, why);
        if (unlogged) std::fprintf(stderr, "; %u more like the last line", unlogged);
        std::fprintf(stderr, ")\n");
        logged = now;
        unlogged = 0;
        logged_width = width;
        logged_height = height;
        logged_mode = mode;
        logged_count = count;
    } else {
        ++unlogged;
    }
    swapchain_images_.resize(count);
    vkGetSwapchainImagesKHR(ctx_.device, swapchain_, &count, swapchain_images_.data());
    if (compute_present_ || upscale_mode_ != 0 || sharpen_strength_ > 0.0f) {
        for (VkImage image : swapchain_images_) {
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vci.image = image;
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vci.format = chosen.format;
            vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageView view;
            VK_CHECK(vkCreateImageView(ctx_.device, &vci, nullptr, &view));
            swapchain_views_.push_back(view);
        }
    }
    VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    if (acquired_ == VK_NULL_HANDLE) VK_CHECK(vkCreateSemaphore(ctx_.device, &semaphore, nullptr, &acquired_));
    while (rendered_.size() < count) {
        VkSemaphore s;
        VK_CHECK(vkCreateSemaphore(ctx_.device, &semaphore, nullptr, &s));
        rendered_.push_back(s);
    }
}

bool Renderer::present_image(uint32_t i, uint64_t ready, uint64_t present_id) {
    const Image& src = present_images_[i];
    uint32_t width, height;
    host::drawable_size(width, height);
    if (width == 0 || height == 0) return false; // minimised
    const bool srgb_image = src.format == VK_FORMAT_R8G8B8A8_SRGB || src.format == VK_FORMAT_B8G8R8A8_SRGB;
    const bool srgb_chain = swapchain_format_ == VK_FORMAT_B8G8R8A8_SRGB || swapchain_format_ == VK_FORMAT_R8G8B8A8_SRGB;
    char why[80] = "";
    if (swapchain_ == VK_NULL_HANDLE) {
        std::snprintf(why, sizeof why, "the first");
    } else if (width != swapchain_extent_.width || height != swapchain_extent_.height) {
        std::snprintf(why, sizeof why, "window %ux%u, swapchain %ux%u", width, height, swapchain_extent_.width,
                      swapchain_extent_.height);
    } else if (!compute_present_ && srgb_image != srgb_chain) {
        std::snprintf(why, sizeof why, "the image's format");
    } else if (swapchain_every_refresh_ != every_refresh_.load()) {
        std::snprintf(why, sizeof why, "presenting %s", every_refresh_.load() ? "every refresh" : "at times");
    }
    if (why[0] != '\0') create_swapchain(src.format, why);
    // NFS_METAL_PRESENT=1: the picture goes to an image of our own, which metal_present.mm shows; MoltenVK's
    // swapchain (still made, for its size and format) is then never acquired or presented.
    static const bool metal_present_wanted = [] {
        const char* e = std::getenv("NFS_METAL_PRESENT");
        return e != nullptr && e[0] == '1';
    }();
    static Image native_image;
    bool native = false;
    if (metal_present_wanted && ctx_.metal_objects && !compute_present_) {
        if (g_metal_presenter == nullptr && !g_metal_present_failed) {
            g_metal_presenter = metal_present_create(ctx_.device, nullptr);
            g_metal_present_failed = g_metal_presenter == nullptr;
        }
        if (g_metal_presenter != nullptr) {
            if (native_image.image == VK_NULL_HANDLE || native_image.width != swapchain_extent_.width ||
                native_image.height != swapchain_extent_.height || native_image.format != swapchain_format_) {
                if (native_image.image != VK_NULL_HANDLE) {
                    vkQueueWaitIdle(present_queue_handle_);
                    destroy_image(native_image);
                }
                // (Made here, not with create_image: this is the presentation thread, which must not touch
                // the GPU thread's command buffer.)
                Image out{};
                out.format = swapchain_format_;
                out.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                out.width = swapchain_extent_.width;
                out.height = swapchain_extent_.height;
                out.view_type = VK_IMAGE_VIEW_TYPE_2D;
                VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
                VkExportMetalObjectCreateInfoEXT exp_tex{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT};
                exp_tex.exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_TEXTURE_BIT_EXT;
                ici.pNext = &exp_tex;
                ici.imageType = VK_IMAGE_TYPE_2D;
                ici.format = out.format;
                ici.extent = {out.width, out.height, 1};
                ici.mipLevels = 1;
                ici.arrayLayers = 1;
                ici.samples = VK_SAMPLE_COUNT_1_BIT;
                ici.tiling = VK_IMAGE_TILING_OPTIMAL;
                ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
                ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                VK_CHECK(vkCreateImage(ctx_.device, &ici, nullptr, &out.image));
                out.memory = ctx_.allocate_image_memory(out.image);
                VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                vci.image = out.image;
                vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                vci.format = out.format;
                vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VK_CHECK(vkCreateImageView(ctx_.device, &vci, nullptr, &out.view));
                native_image = out;
                std::fprintf(stderr, "nfs: Metal present: image %ux%u\n", native_image.width, native_image.height);
            }
            native = native_image.image != VK_NULL_HANDLE;
        }
    }
    uint32_t index = 0;
    VkResult r = VK_SUCCESS;
    if (!native) {
        r = vkAcquireNextImageKHR(ctx_.device, swapchain_, 100'000'000, acquired_, VK_NULL_HANDLE, &index);
        if (r == VK_ERROR_OUT_OF_DATE_KHR) {
            create_swapchain(src.format, "out of date when acquired");
            return false;
        }
        if (r == VK_TIMEOUT || r == VK_NOT_READY) return false;
        if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) check_failed("vkAcquireNextImageKHR", r, __FILE__, __LINE__);
    }
    VkImage image = native ? native_image.image : swapchain_images_[index];

    // Optional pre-upscale FXAA (NFS_AA=fxaa) and MetalFX spatial upscale (NFS_METALFX=1 or
    // NFS_METALFX_PRESET=... on Apple): FXAA runs at internal render resolution before MetalFX
    // so MetalFX spatial receives clean anti-aliased edges.
    const Image* present_src = &src;
    VkSemaphore wait_sem = timeline_;
    uint64_t wait_val = ready;
    static const bool metalfx_enabled = [] {
        const char* e = std::getenv("NFS_METALFX");
        if (e != nullptr && e[0] != '\0') return e[0] == '1';
        return nfs_metalfx_preset() != NfsMetalFxPreset::kOff;
    }();
    static const uint32_t metalfx_out_cap = [] {
        // Output height of the MetalFX upscale (launcher "Output resolution"). Native (default, 2026-12-07):
        // the screen's own size (2560x1440 picture on the M1 Air's 2560x1600 panel). NFS_METALFX_OUT=<lines>
        // (e.g. 1080, 1200, 1440) caps it; the width follows the picture's aspect, never past the screen, and
        // the last step to the screen is the plain present blit. Less output = less GPU work, a bit softer.
        uint32_t cap = 0;
        if (const char* e = std::getenv("NFS_METALFX_OUT"); e != nullptr && e[0] >= '0' && e[0] <= '9') {
            const int v = std::atoi(e);
            if (v >= 360 && v <= 8640) cap = static_cast<uint32_t>(v);
        }
        if (cap != 0) std::fprintf(stderr, "nfs: present: MetalFX output capped at %u lines\n", cap);
        return cap;
    }();
    const bool metalfx_native = metalfx_out_cap == 0;
    static const bool fill_stretch = [] {
        const char* e = std::getenv("NFS_FILL");
        return e != nullptr && e[0] == '1';
    }();
    uint32_t mfx_out_w = swapchain_extent_.width;
    uint32_t mfx_out_h = swapchain_extent_.height;
    if (!metalfx_native) {
        // Capped output: that many lines, the render's aspect (or the screen's when stretching).
        mfx_out_h = std::min(swapchain_extent_.height, metalfx_out_cap);
        if (fill_stretch || src.width == 0 || src.height == 0) {
            mfx_out_w = std::max(2u, (mfx_out_h * swapchain_extent_.width / std::max(1u, swapchain_extent_.height)) & ~1u);
        } else {
            mfx_out_w = std::max(2u, static_cast<uint32_t>(uint64_t{mfx_out_h} * src.width / src.height) & ~1u);
        }
        if (mfx_out_w > swapchain_extent_.width) {
            mfx_out_w = swapchain_extent_.width & ~1u;
            if (!fill_stretch && src.width > 0 && src.height > 0) {
                mfx_out_h = std::max(2u, static_cast<uint32_t>(uint64_t{mfx_out_w} * src.height / src.width) & ~1u);
            }
        }
    } else if (!fill_stretch && src.width > 0 && src.height > 0) {
        // Keep the picture's own shape: the largest rectangle of the render's aspect that fits the screen
        // (16:9 into 2560x1600 = 2560x1440), so MetalFX output is not squeezed and then re-scaled by the blit.
        if (uint64_t{swapchain_extent_.width} * src.height > uint64_t{swapchain_extent_.height} * src.width) {
            mfx_out_w = std::max(2u, static_cast<uint32_t>(uint64_t{swapchain_extent_.height} * src.width / src.height) & ~1u);
        } else {
            mfx_out_h = std::max(2u, static_cast<uint32_t>(uint64_t{swapchain_extent_.width} * src.height / src.width) & ~1u);
        }
    }
    const bool want_metalfx =
        metalfx_enabled && !metalfx_failed_ && ctx_.metal_objects && mfx_out_w > src.width && mfx_out_h > src.height;

    const auto ensure_aa_image = [&]() {
        constexpr VkFormat kAaFmt = VK_FORMAT_R8G8B8A8_UNORM;
        if (aa_image_.image != VK_NULL_HANDLE && aa_image_.width == src.width && aa_image_.height == src.height &&
            aa_image_.format == kAaFmt) {
            return;
        }
        if (aa_image_.image != VK_NULL_HANDLE) destroy_image(aa_image_);
        Image out{};
        out.format = kAaFmt;
        out.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        out.width = src.width;
        out.height = src.height;
        out.layers = 1;
        out.levels = 1;
        out.view_type = VK_IMAGE_VIEW_TYPE_2D;
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
#ifdef __APPLE__
        VkExportMetalObjectCreateInfoEXT exp_tex{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT};
        if (ctx_.metal_objects) {
            exp_tex.exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_TEXTURE_BIT_EXT;
            ici.pNext = &exp_tex;
        }
#endif
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = kAaFmt;
        ici.extent = {src.width, src.height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(ctx_.device, &ici, nullptr, &out.image));
        out.memory = ctx_.allocate_image_memory(out.image);
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = out.image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = kAaFmt;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(ctx_.device, &vci, nullptr, &out.view));
        aa_image_ = out;
    };
    const auto record_fxaa = [&](VkCommandBuffer cb) {
        VkImageMemoryBarrier2 pre{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        pre.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        pre.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        pre.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        pre.dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        pre.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        pre.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        pre.srcQueueFamilyIndex = pre.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre.image = aa_image_.image;
        pre.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo pre_di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        pre_di.imageMemoryBarrierCount = 1;
        pre_di.pImageMemoryBarriers = &pre;
        vkCmdPipelineBarrier2(cb, &pre_di);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, aa_pipeline_);
        VkDescriptorImageInfo sinfo{scale_sampler_, src.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo tinfo{VK_NULL_HANDLE, aa_image_.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[2]{};
        w[0].sType = w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].dstBinding = 0;
        w[0].descriptorCount = 1;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[0].pImageInfo = &sinfo;
        w[1].dstBinding = 1;
        w[1].descriptorCount = 1;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[1].pImageInfo = &tinfo;
        ctx_.cmd_push_descriptor_set(cb, VK_PIPELINE_BIND_POINT_COMPUTE, aa_layout_, 0, 2, w);
        const int32_t sz[2] = {static_cast<int32_t>(src.width), static_cast<int32_t>(src.height)};
        vkCmdPushConstants(cb, aa_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof sz, sz);
        vkCmdDispatch(cb, (src.width + 15) / 16, (src.height + 15) / 16, 1);

        VkImageMemoryBarrier2 post{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        post.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        post.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        post.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        post.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT;
        post.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        post.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        post.srcQueueFamilyIndex = post.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post.image = aa_image_.image;
        post.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo post_di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        post_di.imageMemoryBarrierCount = 1;
        post_di.pImageMemoryBarriers = &post;
        vkCmdPipelineBarrier2(cb, &post_di);
    };

    if (aa_mode_ != 0 && want_metalfx) {
        ensure_aa_image();
        if (aa_semaphore_ == VK_NULL_HANDLE) {
            VkSemaphoreTypeCreateInfo tci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
            tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
#ifdef __APPLE__
            VkExportMetalObjectCreateInfoEXT exp{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT};
            if (ctx_.metal_objects) {
                exp.exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_SHARED_EVENT_BIT_EXT;
                tci.pNext = &exp;
            }
#endif
            VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            sci.pNext = &tci;
            VK_CHECK(vkCreateSemaphore(ctx_.device, &sci, nullptr, &aa_semaphore_));
        }
        VkCommandBufferBeginInfo abi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        abi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(aa_cmd_, &abi));
        record_fxaa(aa_cmd_);
        VK_CHECK(vkEndCommandBuffer(aa_cmd_));
        const uint64_t next_aa = ++aa_value_;
        const VkPipelineStageFlags ws = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkTimelineSemaphoreSubmitInfo ati{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        ati.waitSemaphoreValueCount = 1;
        ati.pWaitSemaphoreValues = &wait_val;
        ati.signalSemaphoreValueCount = 1;
        ati.pSignalSemaphoreValues = &next_aa;
        VkSubmitInfo asi{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        asi.pNext = &ati;
        asi.waitSemaphoreCount = 1;
        asi.pWaitSemaphores = &wait_sem;
        asi.pWaitDstStageMask = &ws;
        asi.commandBufferCount = 1;
        asi.pCommandBuffers = &aa_cmd_;
        asi.signalSemaphoreCount = 1;
        asi.pSignalSemaphores = &aa_semaphore_;
        if (compute_present_) {
            VK_CHECK(vkQueueSubmit(present_queue_handle_, 1, &asi, VK_NULL_HANDLE));
        } else {
            std::lock_guard lock(queue_mutex_);
            VK_CHECK(vkQueueSubmit(present_queue_handle_, 1, &asi, VK_NULL_HANDLE));
        }
        present_src = &aa_image_;
        wait_sem = aa_semaphore_;
        wait_val = next_aa;
    }

    if (want_metalfx) {
        const uint32_t out_w = mfx_out_w;
        const uint32_t out_h = mfx_out_h;
        const Image& mfx_in = *present_src;
        if (out_w > mfx_in.width && out_h > mfx_in.height) {
            const bool need_rebuild = metalfx_ == nullptr || metalfx_in_w_ != mfx_in.width ||
                                      metalfx_in_h_ != mfx_in.height || metalfx_image_.width != out_w ||
                                      metalfx_image_.height != out_h || metalfx_image_.format != mfx_in.format;
            if (need_rebuild) {
                if (metalfx_ != nullptr) {
                    metalfx_destroy(metalfx_);
                    metalfx_ = nullptr;
                }
                if (metalfx_image_.image != VK_NULL_HANDLE) {
                    // The presenter waits on present_fence_ after every frame, so the previous
                    // upscale image is idle here and safe to destroy.
                    destroy_image(metalfx_image_);
                }
                if (metalfx_semaphore_ == VK_NULL_HANDLE) {
                    VkSemaphoreTypeCreateInfo tci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
                    tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
#ifdef __APPLE__
                    VkExportMetalObjectCreateInfoEXT exp{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT};
                    exp.exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_SHARED_EVENT_BIT_EXT;
                    tci.pNext = &exp;
#endif
                    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
                    sci.pNext = &tci;
                    VK_CHECK(vkCreateSemaphore(ctx_.device, &sci, nullptr, &metalfx_semaphore_));
                }
                // Created directly here (without Renderer::create_image) because we are on the
                // presentation thread and must not touch the GPU thread's command buffer.
                Image out{};
                out.format = mfx_in.format;
                out.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                out.width = out_w;
                out.height = out_h;
                out.layers = 1;
                out.levels = 1;
                out.view_type = VK_IMAGE_VIEW_TYPE_2D;
                VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
#ifdef __APPLE__
                VkExportMetalObjectCreateInfoEXT exp_tex{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT};
                exp_tex.exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_TEXTURE_BIT_EXT;
                ici.pNext = &exp_tex;
#endif
                ici.imageType = VK_IMAGE_TYPE_2D;
                ici.format = mfx_in.format;
                ici.extent = {out_w, out_h, 1};
                ici.mipLevels = 1;
                ici.arrayLayers = 1;
                ici.samples = VK_SAMPLE_COUNT_1_BIT;
                ici.tiling = VK_IMAGE_TILING_OPTIMAL;
                ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                VK_CHECK(vkCreateImage(ctx_.device, &ici, nullptr, &out.image));
                out.memory = ctx_.allocate_image_memory(out.image);
                VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                vci.image = out.image;
                vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                vci.format = mfx_in.format;
                vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VK_CHECK(vkCreateImageView(ctx_.device, &vci, nullptr, &out.view));
                metalfx_image_ = out;
                metalfx_in_w_ = mfx_in.width;
                metalfx_in_h_ = mfx_in.height;
                metalfx_ = metalfx_create(ctx_.device, present_queue_handle_, ctx_.physical, mfx_in.width,
                                          mfx_in.height, out_w, out_h, mfx_in.format);
                if (metalfx_ == nullptr) {
                    destroy_image(metalfx_image_);
                    metalfx_failed_ = true;
                }
            }
            if (metalfx_ != nullptr) {
                const uint64_t next_val = metalfx_value_ + 1;
                const uint64_t sig = metalfx_encode(metalfx_, mfx_in.image, metalfx_image_.image, wait_sem, wait_val,
                                                    metalfx_semaphore_, next_val);
                if (sig != 0) {
                    metalfx_value_ = sig;
                    present_src = &metalfx_image_;
                    wait_sem = metalfx_semaphore_;
                    wait_val = sig;
                } else {
                    std::fprintf(stderr, "ttt2: GPU: MetalFX disabled: encode failed, falling back\n");
                    metalfx_destroy(metalfx_);
                    metalfx_ = nullptr;
                    destroy_image(metalfx_image_);
                    metalfx_failed_ = true;
                }
            }
        }
    }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(present_cmd_, &bi));
    if (aa_mode_ != 0 && !want_metalfx) {
        ensure_aa_image();
        record_fxaa(present_cmd_);
        present_src = &aa_image_;
    }
    const Image& blit_src = *present_src;
    const auto transition = [&](VkImageLayout from, VkImageLayout to) {
        VkImageMemoryBarrier2 ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        ib.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        ib.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        ib.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        ib.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        ib.oldLayout = from;
        ib.newLayout = to;
        ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = image;
        ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &ib;
        vkCmdPipelineBarrier2(present_cmd_, &di);
    };
    // Letterboxed to the TV image's aspect ratio (host/touch_screen.h: 1:1
    // within 2 pixels of the image). The window's mouse finds the picture
    // where it was shown last (host::note_picture).
    const int32_t extent_w = static_cast<int32_t>(swapchain_extent_.width);
    const int32_t extent_h = static_cast<int32_t>(swapchain_extent_.height);
    bool one_to_one = false;
    host::touch::Rect shown = host::touch::letterbox(extent_w, extent_h, static_cast<int32_t>(blit_src.width),
                                                     static_cast<int32_t>(blit_src.height), &one_to_one);
    // NFS: NFS_FILL modes (default 0 = 16:9 letterbox bars):
    //   0 = 16:9 with bars (no crop, no distortion)
    //   1 = stretch over the whole window (no bars, HUD stays whole)
    //   2 = zoom-to-fill (uniform aspect-preserving scale; crops excess sides on 16:10 or top/bottom on 21:9)
    static const int fill_mode = [] {
        const char* e = std::getenv("NFS_FILL");
        const int m = e ? std::atoi(e) : 0;
        if (m == 1 || m == 2) {
            std::fprintf(stderr, "nfs: present: NFS_FILL=%d (%s)\n", m, m == 2 ? "zoom-fill" : "stretch");
        }
        return (m == 1 || m == 2) ? m : 0;
    }();
    if (fill_mode != 0 && (!one_to_one || fill_mode == 1)) {
        // NFS MW U draws 704 of its 720 TV lines: 8 black lines above and below. Filling pushes them off the screen
        // (the rectangle grows past the swapchain; the compute/upscale paths draw only the swapchain's pixels, the
        // blit path below cuts them from the source instead). NFS_FILL_CROP=<lines of 720> overrides (0 = keep).
        static const int32_t crop720 = [] { const char* e = std::getenv("NFS_FILL_CROP"); return e ? std::atoi(e) : 8; }();
        const int32_t raw_crop = static_cast<int32_t>(blit_src.height) * crop720 / 720;
        const int32_t crop = (raw_crop > 0 && static_cast<int32_t>(blit_src.height) > 4 * raw_crop) ? raw_crop : 0;
        const int32_t active_h = static_cast<int32_t>(blit_src.height) - 2 * crop;
        if (fill_mode == 1) {
            if (crop > 0) one_to_one = false;
            const int32_t h = crop > 0 ? static_cast<int32_t>(int64_t{extent_h} * blit_src.height / active_h) : extent_h;
            shown = host::touch::Rect{0, -(h - extent_h) / 2, extent_w, h};
        } else {
            const double scale = std::max(double(extent_w) / blit_src.width, double(extent_h) / active_h);
            const int32_t w = std::max(extent_w, static_cast<int32_t>(std::lround(blit_src.width * scale)));
            const int32_t h = std::max(extent_h, static_cast<int32_t>(std::lround(blit_src.height * scale)));
            shown = host::touch::Rect{(extent_w - w) / 2, (extent_h - h) / 2, w, h};
        }
    }
    const int32_t x = shown.x, y = shown.y, w = shown.w, h = shown.h; // x, y -1 to 1 when 1:1
    host::note_picture(shown, extent_w, extent_h);
    static const float legacy_sharp = [] {
        const char* e = std::getenv("NFS_SHARP");
        return e ? std::clamp(static_cast<float>(std::atof(e)), 0.0f, 1.0f) : 0.45f;
    }();
    const float eff_sharp = sharpen_explicit_ ? sharpen_strength_ : (upscale_mode_ != 0 ? legacy_sharp : 0.0f);
    if (compute_present_) {
        transition(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        const bool use_sharp = scale_sharp_pipeline_ != VK_NULL_HANDLE &&
                               (eff_sharp > 0.0f || (upscale_mode_ != 0 && !one_to_one));
        vkCmdBindPipeline(present_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                          use_sharp ? scale_sharp_pipeline_ : scale_pipeline_);
        VkDescriptorImageInfo source{scale_sampler_, blit_src.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo target{VK_NULL_HANDLE, native ? native_image.view : swapchain_views_[index], VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[0].pImageInfo = &source;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[1].pImageInfo = &target;
        ctx_.cmd_push_descriptor_set(present_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scale_layout_, 0, 2, writes);
        if (use_sharp) {
            struct Push { int32_t offset[2]; int32_t size[2]; int32_t extent[2]; float sharpness; float pad; } push{
                {x, y}, {w, h}, {extent_w, extent_h}, eff_sharp, 0.0f
            };
            vkCmdPushConstants(present_cmd_, scale_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        } else {
            // Texel centres: 1:1 is an exact copy, whatever the offset.
            const int32_t rect[6] = {x, y, w, h, extent_w, extent_h};
            vkCmdPushConstants(present_cmd_, scale_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof rect, rect);
        }
        vkCmdDispatch(present_cmd_, (swapchain_extent_.width + 15) / 16, (swapchain_extent_.height + 15) / 16, 1);
        transition(VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    } else if (((upscale_mode_ != 0 && !one_to_one) || eff_sharp > 0.0f) && index < swapchain_views_.size()) {
        if (upscale_gfx_pipeline_ == VK_NULL_HANDLE || upscale_gfx_format_ != swapchain_format_) {
            if (upscale_gfx_pipeline_ != VK_NULL_HANDLE) {
                vkDestroyPipeline(ctx_.device, upscale_gfx_pipeline_, nullptr);
                upscale_gfx_pipeline_ = VK_NULL_HANDLE;
            }
            const auto compile = [&](const char* src, shaderc_shader_kind kind, const char* name) {
                shaderc_compile_options_t opt = shaderc_compile_options_initialize();
                shaderc_compile_options_set_target_env(opt, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
                shaderc_compilation_result_t res = shaderc_compile_into_spv(compiler_, src, std::strlen(src), kind, name, "main", opt);
                shaderc_compile_options_release(opt);
                if (shaderc_result_get_compilation_status(res) != shaderc_compilation_status_success) {
                    fatal("Vulkan: NFS_UPSCALE shader %s failed: %s", name, shaderc_result_get_error_message(res));
                }
                VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
                mci.codeSize = shaderc_result_get_length(res);
                mci.pCode = reinterpret_cast<const uint32_t*>(shaderc_result_get_bytes(res));
                VkShaderModule m = VK_NULL_HANDLE;
                VK_CHECK(vkCreateShaderModule(ctx_.device, &mci, nullptr, &m));
                shaderc_result_release(res);
                return m;
            };
            VkShaderModule vs = compile(kUpscaleVertShader, shaderc_vertex_shader, "upscale_vs");
            VkShaderModule fs = compile(upscale_mode_ == 2 ? kUpscaleFsrFrag : kUpscaleSharpFrag,
                                        shaderc_fragment_shader, "upscale_fs");
            VkPipelineShaderStageCreateInfo stages[2]{};
            stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
            stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
            ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL;
            rs.cullMode = VK_CULL_MODE_NONE;
            rs.lineWidth = 1.0f;
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
            ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
            VkPipelineColorBlendAttachmentState ba{};
            ba.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cb.attachmentCount = 1;
            cb.pAttachments = &ba;
            const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
            VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn_states};
            VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
            ri.colorAttachmentCount = 1;
            ri.pColorAttachmentFormats = &swapchain_format_;
            VkGraphicsPipelineCreateInfo gci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gci.pNext = &ri;
            gci.stageCount = 2;
            gci.pStages = stages;
            gci.pVertexInputState = &vi;
            gci.pInputAssemblyState = &ia;
            gci.pViewportState = &vp;
            gci.pRasterizationState = &rs;
            gci.pMultisampleState = &ms;
            gci.pColorBlendState = &cb;
            gci.pDynamicState = &dyn;
            gci.layout = upscale_gfx_layout_;
            VK_CHECK(vkCreateGraphicsPipelines(ctx_.device, VK_NULL_HANDLE, 1, &gci, nullptr, &upscale_gfx_pipeline_));
            vkDestroyShaderModule(ctx_.device, vs, nullptr);
            vkDestroyShaderModule(ctx_.device, fs, nullptr);
            upscale_gfx_format_ = swapchain_format_;
        }
        transition(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = native ? native_image.view : swapchain_views_[index];
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, swapchain_extent_};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(present_cmd_, &ri);
        const VkViewport vp{0.0f, 0.0f, static_cast<float>(swapchain_extent_.width), static_cast<float>(swapchain_extent_.height), 0.0f, 1.0f};
        const VkRect2D sc{{0, 0}, swapchain_extent_};
        vkCmdSetViewport(present_cmd_, 0, 1, &vp);
        vkCmdSetScissor(present_cmd_, 0, 1, &sc);
        vkCmdBindPipeline(present_cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, upscale_gfx_pipeline_);
        VkDescriptorImageInfo source{scale_sampler_, blit_src.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &source;
        ctx_.cmd_push_descriptor_set(present_cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, upscale_gfx_layout_, 0, 1, &write);
        struct Push { int32_t offset[2]; int32_t size[2]; int32_t extent[2]; float sharpness; float pad; } push{
            {x, y}, {w, h}, {extent_w, extent_h}, eff_sharp, 0.0f
        };
        vkCmdPushConstants(present_cmd_, upscale_gfx_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof push, &push);
        vkCmdDraw(present_cmd_, 3, 1, 0, 0);
        vkCmdEndRendering(present_cmd_);
        transition(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    } else {
        transition(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        // NFS probe (Mac black window): NFS_PRESENT_DEBUG=red clears red and skips the blit; =copy copies instead
        // of blitting (same-size 32-bit formats; R/B may swap).
        static const char* debug = std::getenv("NFS_PRESENT_DEBUG");
        const bool dbg_red = debug && std::strcmp(debug, "red") == 0, dbg_copy = debug && std::strcmp(debug, "copy") == 0;
        static const bool tbdr_opt = [] {
            const char* e = std::getenv("NFS_TBDR_OPT");
            return e != nullptr && e[0] == '1';
        }();
        const bool covers_full = !dbg_red && !dbg_copy && !one_to_one &&
                                 x <= 0 && y <= 0 && x + w >= extent_w && y + h >= extent_h;
        if (!tbdr_opt || !covers_full) {
            VkClearColorValue black{};
            if (dbg_red) black.float32[0] = black.float32[3] = 1.0f;
            VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(present_cmd_, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
            transition(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        }
        if (dbg_red || dbg_copy) {
            if (dbg_copy) {
                VkImageCopy c{};
                c.srcSubresource = c.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                c.extent = {std::min(blit_src.width, swapchain_extent_.width), std::min(blit_src.height, swapchain_extent_.height), 1};
                vkCmdCopyImage(present_cmd_, blit_src.image, VK_IMAGE_LAYOUT_GENERAL, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
            }
            transition(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        } else {
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {static_cast<int32_t>(blit_src.width), static_cast<int32_t>(blit_src.height), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[0] = {x, y, 0};
        blit.dstOffsets[1] = {x + w, y + h, 1};
        if (!one_to_one && (x < 0 || y < 0 || x + w > extent_w || y + h > extent_h)) {
            // A fill larger than the window (cropped bars or zoom-fill): blit offsets must lie inside both images,
            // so compute the exact visible source sub-rect and fill the swapchain.
            const int32_t src_w = static_cast<int32_t>(blit_src.width);
            const int32_t src_h = static_cast<int32_t>(blit_src.height);
            const int32_t sx0 = std::clamp(static_cast<int32_t>(std::lround(double(std::max(0, -x)) * src_w / w)),
                                           0, std::max(0, src_w - 1));
            const int32_t sy0 = std::clamp(static_cast<int32_t>(std::lround(double(std::max(0, -y)) * src_h / h)),
                                           0, std::max(0, src_h - 1));
            const int32_t sx1 = std::clamp(static_cast<int32_t>(std::lround(double(std::max(0, -x) + extent_w) * src_w / w)),
                                           sx0 + 1, src_w);
            const int32_t sy1 = std::clamp(static_cast<int32_t>(std::lround(double(std::max(0, -y) + extent_h) * src_h / h)),
                                           sy0 + 1, src_h);
            blit.srcOffsets[0] = {sx0, sy0, 0};
            blit.srcOffsets[1] = {sx1, sy1, 1};
            blit.dstOffsets[0] = {0, 0, 0};
            blit.dstOffsets[1] = {extent_w, extent_h, 1};
        }
        if (one_to_one) {
            // A blit's offsets must lie inside both images: the part of the
            // image the window shows, to the same size (nothing filtered).
            const int32_t copy_w = std::min(w, extent_w), copy_h = std::min(h, extent_h);
            blit.srcOffsets[0] = {std::max(0, -x), std::max(0, -y), 0};
            blit.srcOffsets[1] = {blit.srcOffsets[0].x + copy_w, blit.srcOffsets[0].y + copy_h, 1};
            blit.dstOffsets[0] = {std::max(0, x), std::max(0, y), 0};
            blit.dstOffsets[1] = {blit.dstOffsets[0].x + copy_w, blit.dstOffsets[0].y + copy_h, 1};
        }
        vkCmdBlitImage(present_cmd_, blit_src.image, VK_IMAGE_LAYOUT_GENERAL, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                       &blit, one_to_one ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
        transition(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        }
    }
    VK_CHECK(vkEndCommandBuffer(present_cmd_));

    // After the swapchain image is free and the frame's copy has finished.
    const VkPipelineStageFlags wait_stages[2] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
    const VkSemaphore waits[2] = {acquired_, wait_sem};
    const uint64_t wait_values[2] = {0, wait_val};
    VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ti.waitSemaphoreValueCount = 2;
    ti.pWaitSemaphoreValues = wait_values;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.pNext = &ti;
    si.waitSemaphoreCount = 2;
    si.pWaitSemaphores = waits;
    si.pWaitDstStageMask = wait_stages;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &present_cmd_;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &rendered_[index];
    if (native) { // (no swapchain image to wait for or hand on)
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = waits + 1;
        si.pWaitDstStageMask = wait_stages + 1;
        ti.waitSemaphoreValueCount = 1;
        ti.pWaitSemaphoreValues = wait_values + 1;
        si.signalSemaphoreCount = 0;
    }
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &rendered_[index];
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &index;
    VkPresentId2KHR id{VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR};
    if (present_id != 0) {
        id.swapchainCount = 1;
        id.pPresentIds = &present_id;
        pi.pNext = &id;
    }
    if (compute_present_) {
        VK_CHECK(vkQueueSubmit(present_queue_handle_, 1, &si, present_fence_));
        r = vkQueuePresentKHR(present_queue_handle_, &pi);
    } else {
        std::lock_guard lock(queue_mutex_);
        VK_CHECK(vkQueueSubmit(present_queue_handle_, 1, &si, present_fence_));
        r = native ? VK_SUCCESS : vkQueuePresentKHR(present_queue_handle_, &pi);
    }
    VK_CHECK(vkWaitForFences(ctx_.device, 1, &present_fence_, VK_TRUE, UINT64_MAX));
    if (native) {
        // At least the frame's interval after the previous frame reached the screen, less half a refresh
        // so it lands on the refresh at the interval (the rule of WWHD's display.mm).
        const double interval = title_step() / std::max<uint32_t>(1, frames_per_frame_);
        const double hz = host::window_refresh_rate();
        const double minimum = hz > 20 ? interval - 0.5 / hz : interval * 0.75;
        if (!metal_present_frame(g_metal_presenter, native_image.image, native_image.width, native_image.height,
                                 swapchain_format_, minimum, interval * 1000.0)) {
            static int said = 0;
            if (said++ < 5) std::fprintf(stderr, "nfs: Metal present: frame not shown\n");
        }
    }
    VK_CHECK(vkResetFences(ctx_.device, 1, &present_fence_));
    VK_CHECK(vkResetCommandPool(ctx_.device, present_pool_, 0));
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) {
        create_swapchain(src.format,
                         r == VK_SUBOPTIMAL_KHR ? "suboptimal when presented" : "out of date when presented");
        return r == VK_SUBOPTIMAL_KHR; // (presented; an id on the old swapchain is gone with it)
    }
    if (r != VK_SUCCESS) check_failed("vkQueuePresentKHR", r, __FILE__, __LINE__);
    return true;
}

} // namespace cafe::gpu::vk
