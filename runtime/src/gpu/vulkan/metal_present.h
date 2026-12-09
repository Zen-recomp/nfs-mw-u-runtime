#pragma once
// NFS: native Metal presentation (metal_present.mm, NFS_METAL_PRESENT=1): own CAMetalLayer + command queue,
// presentDrawable:afterMinimumDuration: pacing. Non-Apple builds get no-op stubs.
#include <vulkan/vulkan.h>

namespace cafe::gpu::vk {
struct MetalPresenter;
#ifdef __APPLE__
MetalPresenter* metal_present_create(VkDevice device, void* ns_window);
void metal_present_destroy(MetalPresenter* p);
// The next frame's swap time (mach seconds; CACurrentMediaTime's clock), for the latency statistics.
void metal_present_note_swap(double mach_seconds);
// Shows `image` (finished on the GPU, its own size = the drawable's) at least `min_duration` seconds after
// the previous present reached the screen. False if it could not.
bool metal_present_frame(MetalPresenter* p, VkImage image, uint32_t width, uint32_t height, VkFormat format,
                         double min_duration, double target_ms);
#else
inline MetalPresenter* metal_present_create(VkDevice, void*) { return nullptr; }
inline void metal_present_destroy(MetalPresenter*) {}
inline void metal_present_note_swap(double) {}
inline bool metal_present_frame(MetalPresenter*, VkImage, uint32_t, uint32_t, VkFormat, double, double) { return false; }
#endif
} // namespace cafe::gpu::vk
