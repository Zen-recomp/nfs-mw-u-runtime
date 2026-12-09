// NFS: native Metal presentation (NFS_METAL_PRESENT=1). The final picture, rendered by Vulkan into an image
// of our own (exported as an MTLTexture), is shown through a CAMetalLayer of our own, laid over MoltenVK's,
// with presentDrawable:afterMinimumDuration: - Core Animation then spaces the frames from the previous one's
// real time on screen, which MoltenVK's presents (atTime or plain) cannot do (measured 2026-12-09 on an M1:
// 30-100 of every 300 frames on screen for 16.7 or 50 ms instead of 33.3).
#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <objc/runtime.h>
#include "gpu/vulkan/metal_present.h"

#include <vulkan/vulkan.h>
#include <vulkan/vulkan_metal.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <vector>

namespace cafe::gpu::vk {

struct MetalPresenter {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkExportMetalObjectsEXT export_objects = nullptr;
    id<MTLDevice> mtl_device = nil;
    id<MTLCommandQueue> queue = nil; // our own: never behind the game's rendering
    CAMetalLayer* layer = nil;
    uint32_t width = 0, height = 0;
    MTLPixelFormat format = MTLPixelFormatInvalid;
};

namespace {

thread_local double t_swap = 0;

// On-screen spacing, every 10 s (MTLDrawable presentedTime), as "nfs: screen:" (present.cpp's line for MoltenVK).
void note_on_screen(id<MTLDrawable> drawable, double target_ms) {
    const double swap = t_swap;
    [drawable addPresentedHandler:^(id<MTLDrawable> d) {
        static std::mutex mu;
        static std::vector<double> iv;
        static double last = 0, window = 0;
        static unsigned off = 0, unseen = 0;
        const double t = d.presentedTime;
        std::lock_guard<std::mutex> lk(mu);
        if (t <= 0) {
            ++unseen;
            return;
        }
        if (swap > 0) {
            static std::vector<double> lat;
            lat.push_back((t - swap) * 1000.0);
            if (lat.size() >= 300) {
                std::sort(lat.begin(), lat.end());
                std::fprintf(stderr, "nfs: latency swap->screen: 5%% %.1f 50%% %.1f 95%% %.1f ms (Metal present)\n",
                             lat[lat.size() / 20], lat[lat.size() / 2], lat[lat.size() * 19 / 20]);
                lat.clear();
            }
        }
        if (last > 0 && t > last) {
            const double ms = (t - last) * 1000.0;
            iv.push_back(ms);
            if (std::fabs(ms - target_ms) > 2.5) ++off;
        }
        last = t;
        if (window == 0) window = t;
        if (t - window >= 10 && !iv.empty()) {
            std::vector<double> s = iv;
            std::sort(s.begin(), s.end());
            double mean = 0;
            for (double v : s) mean += v;
            mean /= s.size();
            const auto pct = [&](double q) { return s[std::min(s.size() - 1, static_cast<size_t>(q * s.size()))]; };
            std::fprintf(stderr,
                         "nfs: screen: %zu shown, interval mean %.2f ms, 5%% %.2f, 50%% %.2f, 95%% %.2f, max %.2f; "
                         "%u off %.1f by >2.5 ms; %u not shown (Metal present)\n",
                         s.size(), mean, pct(0.05), pct(0.5), pct(0.95), s.back(), off, target_ms, unseen);
            iv.clear();
            off = unseen = 0;
            window = t;
        }
    }];
}

} // namespace

void metal_present_note_swap(double mach_seconds) { t_swap = mach_seconds; }

MetalPresenter* metal_present_create(VkDevice device, void* ns_window) {
    auto export_fn = reinterpret_cast<PFN_vkExportMetalObjectsEXT>(vkGetDeviceProcAddr(device, "vkExportMetalObjectsEXT"));
    if (export_fn == nullptr) {
        std::fprintf(stderr, "nfs: Metal present: vkExportMetalObjectsEXT unavailable\n");
        return nullptr;
    }
    VkExportMetalDeviceInfoEXT dev_info{VK_STRUCTURE_TYPE_EXPORT_METAL_DEVICE_INFO_EXT};
    VkExportMetalObjectsInfoEXT objects{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT};
    objects.pNext = &dev_info;
    export_fn(device, &objects);
    if (dev_info.mtlDevice == nil) {
        std::fprintf(stderr, "nfs: Metal present: no MTLDevice\n");
        return nullptr;
    }
    auto* p = new MetalPresenter();
    p->device = device;
    p->export_objects = export_fn;
    p->mtl_device = dev_info.mtlDevice;
    p->queue = [p->mtl_device newCommandQueue];
    // The layer: over MoltenVK's, on the main thread (AppKit).
    __block CAMetalLayer* made = nil;
    void (^make)(void) = ^{
        NSWindow* win = ns_window ? (__bridge NSWindow*)ns_window : nil;
        if (win == nil) win = NSApp.keyWindow ?: NSApp.mainWindow ?: NSApp.windows.firstObject;
        if (win == nil) return;
        NSView* view = win.contentView;
        CALayer* host = nil;
        if ([view.layer isKindOfClass:[CAMetalLayer class]]) host = view.layer;
        for (NSView* sub in view.subviews) {
            if (host == nil && [sub.layer isKindOfClass:[CAMetalLayer class]]) host = sub.layer;
        }
        if (host == nil) host = view.layer;
        if (host == nil) return;
        CAMetalLayer* l = [CAMetalLayer layer];
        l.device = p->mtl_device;
        l.framebufferOnly = NO; // (a blit writes it)
        l.displaySyncEnabled = YES;
        l.maximumDrawableCount = 3;
        l.opaque = YES;
        l.contentsScale = host.contentsScale;
        l.frame = host.bounds;
        l.autoresizingMask = kCALayerWidthSizable | kCALayerHeightSizable;
        [host addSublayer:l];
        made = l;
    };
    if ([NSThread isMainThread]) make();
    else dispatch_sync(dispatch_get_main_queue(), make);
    if (made == nil) {
        std::fprintf(stderr, "nfs: Metal present: no layer to show on\n");
        delete p;
        return nullptr;
    }
    p->layer = made;
    std::fprintf(stderr, "nfs: Metal present: own CAMetalLayer and command queue, afterMinimumDuration pacing\n");
    return p;
}

void metal_present_destroy(MetalPresenter* p) {
    if (p == nullptr) return;
    CAMetalLayer* l = p->layer;
    dispatch_async(dispatch_get_main_queue(), ^{
        [l removeFromSuperlayer];
    });
    delete p;
}

bool metal_present_frame(MetalPresenter* p, VkImage image, uint32_t width, uint32_t height, VkFormat vk_format,
                         double min_duration, double target_ms) {
    if (p == nullptr) return false;
    @autoreleasepool {
        VkExportMetalTextureInfoEXT tex_info{VK_STRUCTURE_TYPE_EXPORT_METAL_TEXTURE_INFO_EXT};
        tex_info.image = image;
        tex_info.plane = VK_IMAGE_ASPECT_PLANE_0_BIT;
        VkExportMetalObjectsInfoEXT objects{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT};
        objects.pNext = &tex_info;
        p->export_objects(p->device, &objects);
        id<MTLTexture> src = tex_info.mtlTexture;
        if (src == nil) return false;
        const MTLPixelFormat fmt = src.pixelFormat;
        (void)vk_format;
        if (fmt != p->format) {
            p->layer.pixelFormat = fmt;
            p->format = fmt;
        }
        if (width != p->width || height != p->height) {
            p->layer.drawableSize = CGSizeMake(width, height);
            p->width = width;
            p->height = height;
        }
        id<CAMetalDrawable> drawable = [p->layer nextDrawable];
        if (drawable == nil) return false;
        id<MTLCommandBuffer> cb = [p->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        const NSUInteger w = std::min<NSUInteger>(src.width, drawable.texture.width);
        const NSUInteger h = std::min<NSUInteger>(src.height, drawable.texture.height);
        [blit copyFromTexture:src
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(w, h, 1)
                    toTexture:drawable.texture
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        note_on_screen(drawable, target_ms);
        // NFS_METAL_PRESENT_DUMP=<frame>: that frame's drawable as a PPM (every 4th pixel) + the layer's geometry.
        static const long dump_at = [] { const char* e = getenv("NFS_METAL_PRESENT_DUMP"); return e ? atol(e) : 0L; }();
        static long frame_no = 0;
        if (dump_at > 0 && ++frame_no == dump_at) {
            const NSUInteger dw = drawable.texture.width, dh = drawable.texture.height, row = dw * 4;
            id<MTLBuffer> buf = [p->mtl_device newBufferWithLength:row * dh options:MTLResourceStorageModeShared];
            id<MTLBlitCommandEncoder> rb = [cb blitCommandEncoder];
            [rb copyFromTexture:drawable.texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(dw, dh, 1) toBuffer:buf destinationOffset:0
            destinationBytesPerRow:row destinationBytesPerImage:row * dh];
            [rb endEncoding];
            CAMetalLayer* l = p->layer;
            const bool bgra = l.pixelFormat == MTLPixelFormatBGRA8Unorm || l.pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB;
            [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
                const uint8_t* px = static_cast<const uint8_t*>(buf.contents);
                const char* path = getenv("NFS_METAL_PRESENT_DUMP_FILE");
                FILE* f = fopen(path ? path : "/tmp/nfs_present.ppm", "wb");
                if (!f) return;
                const NSUInteger ow = dw / 4, oh = dh / 4;
                fprintf(f, "P6\n%lu %lu\n255\n", (unsigned long)ow, (unsigned long)oh);
                double sum = 0;
                for (NSUInteger y = 0; y < oh; ++y)
                    for (NSUInteger x = 0; x < ow; ++x) {
                        const uint8_t* q = px + (y * 4) * row + (x * 4) * 4;
                        const uint8_t rgb[3] = {bgra ? q[2] : q[0], q[1], bgra ? q[0] : q[2]};
                        sum += rgb[0] + rgb[1] + rgb[2];
                        fwrite(rgb, 1, 3, f);
                    }
                fclose(f);
                std::fprintf(stderr, "nfs: Metal present: dumped frame %ld (%lux%lu, mean %.1f)\n", dump_at,
                             (unsigned long)dw, (unsigned long)dh, sum / (3.0 * ow * oh));
            }];
            dispatch_async(dispatch_get_main_queue(), ^{
                CALayer* host = l.superlayer;
                std::fprintf(stderr, "nfs: Metal present: layer frame %.0fx%.0f at %.0f,%.0f scale %.1f hidden %d opacity %.2f; "
                             "host %s %.0fx%.0f, sublayers %lu (ours last: %d); drawable %.0fx%.0f\n",
                             l.frame.size.width, l.frame.size.height, l.frame.origin.x, l.frame.origin.y, l.contentsScale,
                             l.hidden ? 1 : 0, l.opacity, host ? object_getClassName(host) : "none",
                             host.bounds.size.width, host.bounds.size.height, (unsigned long)host.sublayers.count,
                             host.sublayers.lastObject == l ? 1 : 0, l.drawableSize.width, l.drawableSize.height);
            });
        }
        if (min_duration > 0) [cb presentDrawable:drawable afterMinimumDuration:min_duration];
        else [cb presentDrawable:drawable];
        [cb commit];
        return true;
    }
}

} // namespace cafe::gpu::vk
