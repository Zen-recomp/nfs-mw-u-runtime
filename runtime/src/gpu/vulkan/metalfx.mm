// Apple MetalFX spatial upscaling bridge over MoltenVK (VK_EXT_metal_objects).
// Compiled only on APPLE with -fobjc-arc.

#include "gpu/vulkan/metalfx.h"

#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#include <vulkan/vulkan_metal.h>

#include <cstdio>

namespace cafe::gpu::vk {

struct MetalFxScaler {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkExportMetalObjectsEXT export_objects = nullptr;
    id<MTLDevice> mtl_device = nil;
    id<MTLCommandQueue> mtl_queue = nil;
    id<MTLFXSpatialScaler> scaler = nil;
    uint32_t in_w = 0;
    uint32_t in_h = 0;
    uint32_t out_w = 0;
    uint32_t out_h = 0;
};

namespace {

MTLPixelFormat to_mtl_format(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_R8G8B8A8_UNORM: return MTLPixelFormatRGBA8Unorm;
    case VK_FORMAT_B8G8R8A8_UNORM: return MTLPixelFormatBGRA8Unorm;
    case VK_FORMAT_R8G8B8A8_SRGB: return MTLPixelFormatRGBA8Unorm_sRGB;
    case VK_FORMAT_B8G8R8A8_SRGB: return MTLPixelFormatBGRA8Unorm_sRGB;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return MTLPixelFormatRGB10A2Unorm;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return MTLPixelFormatRGBA16Float;
    default: return MTLPixelFormatInvalid;
    }
}

} // namespace

MetalFxScaler* metalfx_create(VkDevice device, VkQueue queue, VkPhysicalDevice, uint32_t in_w, uint32_t in_h,
                              uint32_t out_w, uint32_t out_h, VkFormat fmt) {
    @autoreleasepool {
        if (@available(macOS 13.0, *)) {
            auto export_fn = reinterpret_cast<PFN_vkExportMetalObjectsEXT>(
                vkGetDeviceProcAddr(device, "vkExportMetalObjectsEXT"));
            if (export_fn == nullptr) {
                std::fprintf(stderr, "ttt2: GPU: MetalFX disabled: vkExportMetalObjectsEXT unavailable\n");
                return nullptr;
            }

            const MTLPixelFormat mtl_fmt = to_mtl_format(fmt);
            if (mtl_fmt == MTLPixelFormatInvalid) {
                std::fprintf(stderr, "ttt2: GPU: MetalFX disabled: unsupported VkFormat %d\n", static_cast<int>(fmt));
                return nullptr;
            }

            VkExportMetalDeviceInfoEXT dev_info{VK_STRUCTURE_TYPE_EXPORT_METAL_DEVICE_INFO_EXT};
            VkExportMetalCommandQueueInfoEXT queue_info{VK_STRUCTURE_TYPE_EXPORT_METAL_COMMAND_QUEUE_INFO_EXT};
            queue_info.queue = queue;
            dev_info.pNext = &queue_info;
            VkExportMetalObjectsInfoEXT objects_info{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT};
            objects_info.pNext = &dev_info;
            export_fn(device, &objects_info);

            id<MTLDevice> mtl_device = dev_info.mtlDevice;
            // Our own queue, not MoltenVK's: a command buffer that waits on an event must not sit in front of the
            // MoltenVK command buffer that signals it on the same in-order queue.
            id<MTLCommandQueue> mtl_queue = queue_info.mtlCommandQueue ? [dev_info.mtlDevice newCommandQueue] : nil;
            if (mtl_device == nil || mtl_queue == nil) {
                std::fprintf(stderr, "ttt2: GPU: MetalFX disabled: failed to export MTLDevice/MTLCommandQueue\n");
                return nullptr;
            }
            if (![MTLFXSpatialScalerDescriptor supportsDevice:mtl_device]) {
                std::fprintf(stderr, "ttt2: GPU: MetalFX disabled: device does not support MTLFXSpatialScaler\n");
                return nullptr;
            }

            // present_images_ hold display-ready sRGB-encoded LDR values in a UNORM texture,
            // so perceptual color processing matches the pixel data without extra conversion.
            MTLFXSpatialScalerDescriptor* desc = [MTLFXSpatialScalerDescriptor new];
            desc.colorTextureFormat = mtl_fmt;
            desc.outputTextureFormat = mtl_fmt;
            desc.inputWidth = in_w;
            desc.inputHeight = in_h;
            desc.outputWidth = out_w;
            desc.outputHeight = out_h;
            desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;

            id<MTLFXSpatialScaler> scaler = [desc newSpatialScalerWithDevice:mtl_device];
            if (scaler == nil) {
                std::fprintf(stderr, "ttt2: GPU: MetalFX disabled: newSpatialScalerWithDevice failed (%ux%u -> %ux%u)\n",
                             in_w, in_h, out_w, out_h);
                return nullptr;
            }

            auto* s = new MetalFxScaler{};
            s->device = device;
            s->export_objects = export_fn;
            s->mtl_device = mtl_device;
            s->mtl_queue = mtl_queue;
            s->scaler = scaler;
            s->in_w = in_w;
            s->in_h = in_h;
            s->out_w = out_w;
            s->out_h = out_h;
            std::fprintf(stderr, "ttt2: GPU: MetalFX spatial scaler active (%ux%u -> %ux%u)\n", in_w, in_h, out_w, out_h);
            return s;
        }
        std::fprintf(stderr, "ttt2: GPU: MetalFX disabled: requires macOS 13.0+\n");
        return nullptr;
    }
}

void metalfx_destroy(MetalFxScaler* scaler) {
    if (scaler == nullptr) return;
    @autoreleasepool {
        delete scaler;
    }
}

uint64_t metalfx_encode(MetalFxScaler* scaler, VkImage input, VkImage output, VkSemaphore wait_timeline,
                        uint64_t wait_value, VkSemaphore signal_timeline, uint64_t signal_value) {
    if (scaler == nullptr || scaler->scaler == nil || signal_value == 0) return 0;
    @autoreleasepool {
        VkExportMetalTextureInfoEXT in_info{VK_STRUCTURE_TYPE_EXPORT_METAL_TEXTURE_INFO_EXT};
        in_info.image = input;
        in_info.plane = VK_IMAGE_ASPECT_PLANE_0_BIT;

        VkExportMetalTextureInfoEXT out_info{VK_STRUCTURE_TYPE_EXPORT_METAL_TEXTURE_INFO_EXT};
        out_info.image = output;
        out_info.plane = VK_IMAGE_ASPECT_PLANE_0_BIT;
        in_info.pNext = &out_info;

        VkExportMetalSharedEventInfoEXT wait_info{VK_STRUCTURE_TYPE_EXPORT_METAL_SHARED_EVENT_INFO_EXT};
        wait_info.semaphore = wait_timeline;
        out_info.pNext = &wait_info;

        VkExportMetalSharedEventInfoEXT sig_info{VK_STRUCTURE_TYPE_EXPORT_METAL_SHARED_EVENT_INFO_EXT};
        sig_info.semaphore = signal_timeline;
        wait_info.pNext = &sig_info;

        VkExportMetalObjectsInfoEXT objects_info{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT};
        objects_info.pNext = &in_info;
        scaler->export_objects(scaler->device, &objects_info);

        id<MTLTexture> in_tex = in_info.mtlTexture;
        id<MTLTexture> out_tex = out_info.mtlTexture;
        id<MTLSharedEvent> wait_event = wait_info.mtlSharedEvent;
        id<MTLSharedEvent> sig_event = sig_info.mtlSharedEvent;
        if (in_tex == nil || out_tex == nil || wait_event == nil || sig_event == nil) return 0;

        id<MTLCommandBuffer> cb = [scaler->mtl_queue commandBuffer];
        if (cb == nil) return 0;

        // Wait on MoltenVK's timeline semaphore (shared event) so the upscale never races
        // with async queue submissions, then signal our own timeline semaphore for the blit.
        if (wait_value != 0) [cb encodeWaitForEvent:wait_event value:wait_value];
        scaler->scaler.colorTexture = in_tex;
        scaler->scaler.outputTexture = out_tex;
        scaler->scaler.inputContentWidth = scaler->in_w;
        scaler->scaler.inputContentHeight = scaler->in_h;
        [scaler->scaler encodeToCommandBuffer:cb];
        [cb encodeSignalEvent:sig_event value:signal_value];
        [cb commit];
        return signal_value;
    }
}

} // namespace cafe::gpu::vk
