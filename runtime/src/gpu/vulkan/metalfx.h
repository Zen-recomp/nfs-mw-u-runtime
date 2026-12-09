#pragma once

// Apple MetalFX spatial upscaling bridge over MoltenVK (VK_EXT_metal_objects).
// Non-Apple builds compile inline no-op stubs so present.cpp stays free of
// Objective-C++.

#include <vulkan/vulkan.h>

#include <cstdint>

namespace cafe::gpu::vk {

struct MetalFxScaler;

#ifdef __APPLE__

MetalFxScaler* metalfx_create(VkDevice device, VkQueue queue, VkPhysicalDevice physical, uint32_t in_w, uint32_t in_h,
                              uint32_t out_w, uint32_t out_h, VkFormat fmt);
void metalfx_destroy(MetalFxScaler* scaler);

// Encodes a MetalFX spatial scale on the exported MTLCommandQueue:
// waits on `wait_timeline` at `wait_value`, scales `input` -> `output`,
// and signals `signal_timeline` at `signal_value`.
// Returns `signal_value` on success, or 0 on failure.
uint64_t metalfx_encode(MetalFxScaler* scaler, VkImage input, VkImage output, VkSemaphore wait_timeline,
                        uint64_t wait_value, VkSemaphore signal_timeline, uint64_t signal_value);

#else

inline MetalFxScaler* metalfx_create(VkDevice, VkQueue, VkPhysicalDevice, uint32_t, uint32_t, uint32_t, uint32_t,
                                     VkFormat) {
    return nullptr;
}
inline void metalfx_destroy(MetalFxScaler*) {}
inline uint64_t metalfx_encode(MetalFxScaler*, VkImage, VkImage, VkSemaphore, uint64_t, VkSemaphore, uint64_t) {
    return 0;
}

#endif

} // namespace cafe::gpu::vk
