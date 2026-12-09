#include <bit>
#include <cmath>
// Render targets: color and depth buffers as GPU images, found by the
// address, format and size the registers (or the GX2 structures of the HLE
// packets) give. Clears and surface copies work on them.

#include "gpu/vulkan/renderer.h"

#include "gpu/gpu.h"
#include "gpu/latte.h"
#include "gpu/tiling.h"
#include "gx2/internal.h"

#include "cafe/runtime.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>

namespace cafe::gpu::vk {
namespace {

using namespace latte;

// Address of the level a color/depth buffer view renders to, swizzle
// included, as GX2SetColorBuffer/GX2SetDepthBuffer program it.
uint32_t view_address(const gx2::Surface& s, uint32_t view_mip) {
    uint32_t address = s.image;
    if (view_mip != 0) {
        address = s.mipmaps;
        if (view_mip > 1) address += s.mip_level_offset[view_mip - 1];
    }
    if (gx2::is_macro_tiled(s.tile_mode) && view_mip < ((s.swizzle >> 16) & 0xFF)) address ^= s.swizzle & 0xFFFF;
    return address;
}

// Macro-tiled surfaces carry the bank/pipe swizzle in address bits 8-10.
uint32_t strip_swizzle(uint32_t address, uint32_t tile_mode) {
    return gx2::is_macro_tiled(tile_mode) ? address & ~0x700u : address;
}

} // namespace

// The screen (1280x720) and the buffers the title derives from it by
// halving, up to three times: their heights, rounded up to 16 rows, are
// 720, 368, 192 and 96 (widths vary with the viewport). Shadow maps,
// texture-compression targets and the GamePad screen are other sizes.
bool Renderer::upscaled_size(uint32_t width, uint32_t height) const {
    if (scale_x_ == scale_y_ && scale_ >= 1.0f) {
        if (scale_ <= 1 || width < 64) return false;
        for (uint32_t k = 0; k < 4; ++k) {
            if (height == ((720u >> k) + 15) / 16 * 16) return true;
        }
        return false;
    }
    // Anisotropic aspect mode (NFS_ASPECT) or sub-1.0 internal scale (0.75 / 0.5):
    // also match NFS MW U's 704-line active scene/G-buffer/light/depth targets (and
    // halvings 352, 176, 96; 704 is divisible by 64 so 0.75 and 0.5 are exact integers),
    // while excluding square shadow/cubemap/exposure targets and 854x480 DRC.
    if ((scale_x_ == 1.0f && scale_y_ == 1.0f) || width < 64 || width <= height) return false;
    for (uint32_t k = 0; k < 4; ++k) {
        if (height == ((720u >> k) + 15) / 16 * 16 || height == ((704u >> k) + 15) / 16 * 16) return true;
    }
    return false;
}

Target* Renderer::find_target(uint32_t address, uint32_t format, bool depth) {
    static const bool fastpath = [] {
        const char* e = std::getenv("NFS_GPU_FASTPATH");
        return e == nullptr || e[0] != '0';
    }();
    Target* best = nullptr;
    if (fastpath) {
        const auto it = targets_by_addr_.find(address);
        if (it == targets_by_addr_.end()) return nullptr;
        for (Target* t : it->second) {
            if (t->depth != depth) continue;
            if (format != 0 && (t->format & 0x3F) != (format & 0x3F)) continue;
            if (best == nullptr || t->written > best->written) best = t;
        }
    } else {
        for (auto& t : targets_) {
            if (t->address != address || t->depth != depth) continue;
            if (format != 0 && (t->format & 0x3F) != (format & 0x3F)) continue;
            if (best == nullptr || t->written > best->written) best = t.get();
        }
    }
    if (best) note_used(*best);
    return best;
}

// NFS probe: a render-target slice (cube face / array layer) chosen by CB_COLORn_VIEW.SLICE_START lies
// slice * (pitch * height * element bytes) past the base (the CB slice size; GX2 lays slices out back to back).
uint32_t slice_base(uint32_t base_reg, uint32_t size_reg, uint32_t info_reg, uint32_t slice) {
    if (slice == 0) return base_reg;
    const uint32_t pitch = ((size_reg & 0x3FF) + 1) * 8;
    const uint32_t height = (((size_reg >> 10) & 0xFFFFF) + 1) * 64 / pitch;
    const uint32_t bytes = color_format(color_buffer_surface_format(info_reg)).bytes;
    return base_reg + static_cast<uint32_t>((uint64_t{slice} * pitch * height * bytes) >> 8);
}

Target* Renderer::color_target(uint32_t base_reg, uint32_t size_reg, uint32_t info_reg) {
    const uint32_t tile_mode = (info_reg >> 8) & 0xF;
    const uint32_t address = strip_swizzle(base_reg << 8, tile_mode);
    const uint32_t format = color_buffer_surface_format(info_reg);
    const uint32_t pitch = ((size_reg & 0x3FF) + 1) * 8;
    const uint32_t height = (((size_reg >> 10) & 0xFFFFF) + 1) * 64 / pitch;
    static const bool fastpath = [] {
        const char* e = std::getenv("NFS_GPU_FASTPATH");
        return e == nullptr || e[0] != '0';
    }();
    if (fastpath) {
        if (const auto it = targets_by_addr_.find(address); it != targets_by_addr_.end()) {
            for (Target* t : it->second) {
                if (!t->depth && t->format == format && t->pitch == pitch && t->height == height) {
                    t->base_reg = base_reg;
                    note_used(*t);
                    return t;
                }
            }
        }
    } else {
        for (auto& t : targets_) {
            if (!t->depth && t->address == address && t->format == format && t->pitch == pitch && t->height == height) {
                t->base_reg = base_reg;
                note_used(*t);
                return t.get();
            }
        }
    }
    const FormatInfo f = color_format(format);
    if (f.format == VK_FORMAT_UNDEFINED || f.compressed ||
        !(ctx_.format_features(f.format) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) {
        static uint32_t reported = 0;
        if (reported != format) std::fprintf(stderr, "ttt2: gpu: unsupported color buffer format 0x%03X\n", format);
        reported = format;
        return nullptr;
    }
    auto t = std::make_unique<Target>();
    t->address = address;
    t->format = format;
    t->pitch = pitch;
    t->height = height;
    t->tile_mode = tile_mode;
    t->base_reg = base_reg;
    const bool up = upscaled_size(pitch, height);
    t->scale_x = up ? scale_x_ : 1.0f;
    t->scale_y = up ? scale_y_ : 1.0f;
    t->end = static_cast<uint32_t>(std::min<uint64_t>(uint64_t{address} + uint64_t{pitch} * height * std::max(1u, f.bytes), 0xFFFFFFFFu));
    // Written back if small, at the title's size and stored as in guest
    // memory (no component swizzle); larger ones at the title's size while
    // the title reads them (gpu::cpu_read_targets).
    const auto same = [](VkComponentSwizzle c) { return c == VK_COMPONENT_SWIZZLE_IDENTITY; };
    const uint64_t bytes = uint64_t{pitch} * height * f.bytes;
    if (t->scale_x == 1.0f && t->scale_y == 1.0f && bytes <= 0xFFFFFFFFu && same(f.swizzle.r) && same(f.swizzle.g) &&
        same(f.swizzle.b) && same(f.swizzle.a)) {
        t->write_back_bytes = static_cast<uint32_t>(bytes);
        t->write_back = bytes <= kWriteBackBytes;
    }
    const uint32_t width = scaled(pitch, t->scale_x), rows = scaled(height, t->scale_y);
    t->image = create_image(f.format, VK_IMAGE_ASPECT_COLOR_BIT, width, rows, 1, 1,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            VK_IMAGE_VIEW_TYPE_2D);
    t->written = stamp();
    t->written_frame = frame_number_;
    note_used(*t);
    if (std::getenv("TTT2_TRACE_TARGETS")) {
        std::fprintf(stderr, "ttt2: gpu: new color target 0x%08X fmt 0x%03X %ux%u tile %u scale %gx%g (size 0x%08X info 0x%08X)\n",
                     address, format, pitch, height, tile_mode, static_cast<double>(t->scale_x),
                     static_cast<double>(t->scale_y), size_reg, info_reg);
    }
    targets_.push_back(std::move(t));
    targets_by_addr_[address].push_back(targets_.back().get());
    return targets_.back().get();
}

Target* Renderer::color_target(const gx2::ColorBuffer& buffer) {
    return color_target(slice_base(view_address(buffer.surface, buffer.view_mip) >> 8, buffer.cb_color_size,
                                   buffer.cb_color_info, buffer.view_first_slice),
                        buffer.cb_color_size, buffer.cb_color_info);
}

Target* Renderer::depth_target(uint32_t base_reg, uint32_t size_reg, uint32_t info_reg) {
    const uint32_t tile_mode = (info_reg >> 15) & 0xF;
    const uint32_t address = strip_swizzle(base_reg << 8, tile_mode);
    const uint32_t format = depth_buffer_surface_format(info_reg);
    const uint32_t pitch = ((size_reg & 0x3FF) + 1) * 8;
    const uint32_t height = (((size_reg >> 10) & 0xFFFFF) + 1) * 64 / pitch;
    static const bool fastpath = [] {
        const char* e = std::getenv("NFS_GPU_FASTPATH");
        return e == nullptr || e[0] != '0';
    }();
    if (fastpath) {
        if (const auto it = targets_by_addr_.find(address); it != targets_by_addr_.end()) {
            for (Target* t : it->second) {
                if (t->depth && t->format == format && t->pitch == pitch && t->height == height) {
                    note_used(*t);
                    return t;
                }
            }
        }
    } else {
        for (auto& t : targets_) {
            if (t->depth && t->address == address && t->format == format && t->pitch == pitch && t->height == height) {
                note_used(*t);
                return t.get();
            }
        }
    }
    const FormatInfo f = depth_format(format);
    if (f.format == VK_FORMAT_UNDEFINED) {
        std::fprintf(stderr, "ttt2: gpu: unsupported depth buffer format 0x%03X\n", format);
        return nullptr;
    }
    auto t = std::make_unique<Target>();
    t->address = address;
    t->format = format;
    t->pitch = pitch;
    t->height = height;
    t->tile_mode = tile_mode;
    t->depth = true;
    const bool up = upscaled_size(pitch, height);
    t->scale_x = up ? scale_x_ : 1.0f;
    t->scale_y = up ? scale_y_ : 1.0f;
    // NFS probe: a 16-bit depth buffer spans 2 bytes per pixel, not 4. With 4, NFS MW U's third shadow cascade
    // (D16 1024x1024 at 0xF4920000) seemed to run past the 6 MB DMA fill that clears the three cascades each frame,
    // so it was never cleared: it kept its initial zero depth, no shadow caster ever passed the depth test, and
    // everything in that cascade's range read as shadowed. NFS_DEPTH_END_4=1 restores the old size.
    static const bool old_end = std::getenv("NFS_DEPTH_END_4") != nullptr;
    const uint32_t depth_bytes = (!old_end && f.format == VK_FORMAT_D16_UNORM) ? 2u : 4u;
    t->end = static_cast<uint32_t>(std::min<uint64_t>(uint64_t{address} + uint64_t{pitch} * height * depth_bytes, 0xFFFFFFFFu));
    if (std::getenv("TTT2_TRACE_TARGETS")) {
        std::fprintf(stderr, "ttt2: gpu: new depth target 0x%08X fmt 0x%03X %ux%u tile %u scale %gx%g (size 0x%08X info 0x%08X)\n",
                     address, format, pitch, height, tile_mode, static_cast<double>(t->scale_x),
                     static_cast<double>(t->scale_y), size_reg, info_reg);
    }
    t->image = create_image(f.format, f.aspect, scaled(pitch, t->scale_x), scaled(height, t->scale_y), 1, 1,
                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            VK_IMAGE_VIEW_TYPE_2D);
    t->written = stamp();
    t->written_frame = frame_number_;
    note_used(*t);
    targets_.push_back(std::move(t));
    targets_by_addr_[address].push_back(targets_.back().get());
    return targets_.back().get();
}

Target* Renderer::depth_target(const gx2::DepthBuffer& buffer) {
    return depth_target(view_address(buffer.surface, buffer.view_mip) >> 8, buffer.db_depth_size,
                        buffer.db_depth_info);
}

// ----------------------------------------------------------------- clears

void Renderer::flush_pending_clear(const Target* ct) {
    if (ct == nullptr || !ct->pending_clear) return;
    Target* t = const_cast<Target*>(ct);
    const VkImageAspectFlags aspect = t->pending_clear_aspect ? t->pending_clear_aspect : t->image.aspect;
    t->pending_clear = false;
    t->pending_clear_aspect = 0;
    static const bool tbdr_barriers = [] {
        if (const char* e = std::getenv("NFS_TBDR"); e != nullptr && e[0] == '0') return false;
        if (const char* e = std::getenv("NFS_TBDR_BARRIERS"); e != nullptr) return e[0] != '0';
        return true;
    }();
    if (!end_rendering("flush_clear") || !tbdr_barriers) barrier(false);
    if (t->depth) {
        VkImageSubresourceRange range{aspect & t->image.aspect, 0, 1, 0, t->image.layers};
        vkCmdClearDepthStencilImage(cmd(), t->image.image, VK_IMAGE_LAYOUT_GENERAL, &t->clear_value.depthStencil, 1,
                                    &range);
    } else {
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, t->image.levels, 0, t->image.layers};
        vkCmdClearColorImage(cmd(), t->image.image, VK_IMAGE_LAYOUT_GENERAL, &t->clear_value.color, 1, &range);
    }
    barrier(false);
}

void Renderer::clear_color(const Registers&, const gx2::ColorBuffer& buffer, const float rgba[4]) {
    Target* t = color_target(buffer);
    if (t == nullptr) return;
    static const bool skip_drc = [] {
        const char* e = std::getenv("NFS_SKIP_DRC_RENDER");
        return e != nullptr && e[0] == '1';
    }();
    if (skip_drc && drc_color_target_ != nullptr && !drc_target_sampled_ && t == drc_color_target_) return;
    static const uint32_t cube_throttle = [] {
        const char* e = std::getenv("NFS_CUBE_THROTTLE");
        const int v = e ? std::atoi(e) : 0;
        return v >= 2 ? static_cast<uint32_t>(v) : 0u;
    }();
    if (cube_throttle >= 2 && frame_number_ > cube_discovery_frame_ + 1 && (frame_number_ % cube_throttle) != 0 &&
        cube_targets_.count(t) && t->ever_drawn && t->written > t->overwritten) {
        t->gpu_frame = frame_number_;
        return;
    }
    static const bool tbdr = [] {
        const char* e = std::getenv("NFS_TBDR");
        return e == nullptr || e[0] != '0';
    }();
    static const bool defer_clear = [] {
        if (const char* e = std::getenv("NFS_DEFER_CLEAR"); e != nullptr) return e[0] != '0';
        return tbdr;
    }();
    static const bool tbdr_barriers = [] {
        if (const char* e = std::getenv("NFS_TBDR_BARRIERS"); e != nullptr) return e[0] != '0';
        return tbdr;
    }();
    VkClearColorValue value{};
    const uint32_t type = (t->format >> 8) & 0xF;
    for (int i = 0; i < 4; ++i) {
        if (type == gx2::surface_format::kTypeUint) value.uint32[i] = static_cast<uint32_t>(rgba[i]);
        else if (type == gx2::surface_format::kTypeSint) value.int32[i] = static_cast<int32_t>(rgba[i]);
        else value.float32[i] = rgba[i];
    }
    if (defer_clear && t->image.levels == 1 && t->image.layers == 1) {
        auto it = std::find(pass_colors_.begin(), pass_colors_.end(), t);
        if (rendering_ && it != pass_colors_.end()) {
            if (tbdr) {
                // Clear in-place in tile memory: avoids breaking the active TBDR render pass.
                VkClearAttachment att{};
                att.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                att.colorAttachment = static_cast<uint32_t>(it - pass_colors_.begin());
                att.clearValue.color = value;
                VkClearRect rect{{{0, 0}, {pass_width_, pass_height_}}, 0, 1};
                vkCmdClearAttachments(cmd(), 1, &att, 1, &rect);
                t->pending_clear = false;
                t->pending_clear_aspect = 0;
                t->written = stamp();
                note_target_written(t);
                return;
            }
            end_rendering("clear_color_bound");
        }
        t->pending_clear = true;
        t->pending_clear_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        t->clear_value.color = value;
    } else {
        t->pending_clear = false;
        t->pending_clear_aspect = 0;
        if (!end_rendering("clear_color") || !tbdr_barriers) barrier(false);
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd(), t->image.image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
        barrier(false);
        profile_mark("clear color", t->address, t->image.width, t->image.height);
    }
    t->written = stamp();
    note_target_written(t);
    if (tracing()) {
        std::fprintf(stderr, "trace: clear color 0x%08X fmt 0x%03X %ux%u (%g %g %g %g)\n", t->address, t->format,
                     t->pitch, t->height, rgba[0], rgba[1], rgba[2], rgba[3]);
    }
}

void Renderer::clear_depth_stencil(const Registers&, const gx2::DepthBuffer& buffer, uint32_t flags, float depth,
                                   uint32_t stencil) {
    Target* t = depth_target(buffer);
    if (t == nullptr) return;
    static const uint32_t cube_throttle = [] {
        const char* e = std::getenv("NFS_CUBE_THROTTLE");
        const int v = e ? std::atoi(e) : 0;
        return v >= 2 ? static_cast<uint32_t>(v) : 0u;
    }();
    if (cube_throttle >= 2 && frame_number_ > cube_discovery_frame_ + 1 && (frame_number_ % cube_throttle) != 0 &&
        t->cube_use_frame > t->non_cube_use_frame && t->ever_drawn && t->written > t->overwritten) {
        t->gpu_frame = frame_number_;
        return;
    }
    VkImageAspectFlags aspect = 0;
    if (flags & 1) aspect |= VK_IMAGE_ASPECT_DEPTH_BIT; // GX2_CLEAR_FLAGS_DEPTH
    if (flags & 2) aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
    aspect &= t->image.aspect;
    if (aspect == 0) return;
    static const bool tbdr = [] {
        const char* e = std::getenv("NFS_TBDR");
        return e == nullptr || e[0] != '0';
    }();
    static const bool defer_clear = [] {
        if (const char* e = std::getenv("NFS_DEFER_CLEAR"); e != nullptr) return e[0] != '0';
        return tbdr;
    }();
    static const bool tbdr_barriers = [] {
        if (const char* e = std::getenv("NFS_TBDR_BARRIERS"); e != nullptr) return e[0] != '0';
        return tbdr;
    }();
    VkClearDepthStencilValue value{std::clamp(depth, 0.0f, 1.0f), stencil & 0xFF};
    if (defer_clear && t->image.levels == 1 && t->image.layers == 1) {
        if (rendering_ && pass_depth_ == t) {
            if (tbdr) {
                VkClearAttachment att{};
                att.aspectMask = aspect;
                att.clearValue.depthStencil = value;
                VkClearRect rect{{{0, 0}, {pass_width_, pass_height_}}, 0, 1};
                vkCmdClearAttachments(cmd(), 1, &att, 1, &rect);
                t->pending_clear_aspect &= ~aspect;
                if (t->pending_clear_aspect == 0) t->pending_clear = false;
                t->written = stamp();
                note_target_written(t);
                return;
            }
            end_rendering("clear_depth_bound");
        }
        t->pending_clear = true;
        t->pending_clear_aspect |= aspect;
        if (aspect & VK_IMAGE_ASPECT_DEPTH_BIT) t->clear_value.depthStencil.depth = value.depth;
        if (aspect & VK_IMAGE_ASPECT_STENCIL_BIT) t->clear_value.depthStencil.stencil = value.stencil;
    } else {
        if (t->pending_clear) flush_pending_clear(t);
        if (!end_rendering("clear_depth") || !tbdr_barriers) barrier(false);
        VkImageSubresourceRange range{aspect, 0, 1, 0, 1};
        vkCmdClearDepthStencilImage(cmd(), t->image.image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
        barrier(false);
        profile_mark("clear depth", t->address, t->image.width, t->image.height);
    }
    t->written = stamp();
    note_target_written(t);
    if (tracing()) {
        std::fprintf(stderr, "trace: clear depth 0x%08X fmt 0x%03X %ux%u flags %u (%g, %u)\n", t->address, t->format,
                     t->pitch, t->height, flags, depth, stencil);
    }
}

// ----------------------------------------------------------------- copies

void Renderer::copy_target_region(const Target& src, const Image& dst, float dst_scale_x, float dst_scale_y,
                                  uint32_t dst_layer, uint32_t width, uint32_t height) {
    flush_pending_clear(&src);
    note_target_read(&src);
    static const bool tbdr_barriers = [] {
        if (const char* e = std::getenv("NFS_TBDR"); e != nullptr && e[0] == '0') return false;
        if (const char* e = std::getenv("NFS_TBDR_BARRIERS"); e != nullptr) return e[0] != '0';
        return true;
    }();
    if (!end_rendering("copy_target") || !tbdr_barriers) barrier(false);
    const VkImageAspectFlags aspect = dst.aspect & src.image.aspect;
    if (src.scale_x == dst_scale_x && src.scale_y == dst_scale_y) {
        VkImageCopy region{};
        region.srcSubresource = {aspect, 0, 0, 1};
        region.dstSubresource = {aspect, 0, dst_layer, 1};
        region.extent = {std::min({scaled(width, dst_scale_x), src.image.width, dst.width}),
                         std::min({scaled(height, dst_scale_y), src.image.height, dst.height}), 1};
        vkCmdCopyImage(cmd(), src.image.image, VK_IMAGE_LAYOUT_GENERAL, dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    } else {
        // Between an upscaled and a title-sized image: filtered for colour.
        // (The far corners round up, as at 1.5 an odd size ends in half a
        // pixel; they stay inside the images, which the size fits.)
        width = std::min({width, unscaled(src.image.width, src.scale_x), unscaled(dst.width, dst_scale_x)});
        height = std::min({height, unscaled(src.image.height, src.scale_y), unscaled(dst.height, dst_scale_y)});
        const auto corner = [&](float sx, float sy) {
            return VkOffset3D{static_cast<int32_t>(scaled(width, sx)), static_cast<int32_t>(scaled(height, sy)),
                              1};
        };
        const bool can_blit = (ctx_.format_features(src.image.format) & VK_FORMAT_FEATURE_BLIT_SRC_BIT) &&
                              (ctx_.format_features(dst.format) & VK_FORMAT_FEATURE_BLIT_DST_BIT);
        if (!can_blit) {
            VkImageCopy region{};
            region.srcSubresource = {aspect, 0, 0, 1};
            region.dstSubresource = {aspect, 0, dst_layer, 1};
            region.extent = {std::min(src.image.width, dst.width), std::min(src.image.height, dst.height), 1};
            vkCmdCopyImage(cmd(), src.image.image, VK_IMAGE_LAYOUT_GENERAL, dst.image, VK_IMAGE_LAYOUT_GENERAL, 1,
                           &region);
            static const bool tbdr_opt = [] {
                const char* e = std::getenv("NFS_TBDR_OPT");
                return e != nullptr && e[0] == '1';
            }();
            barrier(!tbdr_opt);
            profile_mark("copy target", src.address, width, height);
            return;
        }
        VkImageBlit blit{};
        blit.srcSubresource = {aspect, 0, 0, 1};
        blit.srcOffsets[1] = corner(src.scale_x, src.scale_y);
        blit.dstSubresource = {aspect, 0, dst_layer, 1};
        blit.dstOffsets[1] = corner(dst_scale_x, dst_scale_y);
        const bool linear = !(aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) &&
                            (ctx_.format_features(dst.format) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT);
        vkCmdBlitImage(cmd(), src.image.image, VK_IMAGE_LAYOUT_GENERAL, dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &blit,
                       linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
    }
    static const bool tbdr_opt_end = [] {
        const char* e = std::getenv("NFS_TBDR_OPT");
        return e != nullptr && e[0] == '1';
    }();
    barrier(!tbdr_opt_end);
    profile_mark("copy target", src.address, width, height);
}

namespace {

// The registers a color buffer over level `level` of `s` would have.
void surface_level_registers(const gx2::Surface& s, uint32_t level, uint32_t& base, uint32_t& size, uint32_t& info) {
    const gx2::SurfaceInfo li = gx2::surface_info(s, level);
    base = view_address(s, level) >> 8;
    size = field(li.pitch / 8 - 1, 0, 10) | field(li.pitch * li.height / 64 - 1, 10, 20);
    // CB_COLOR_INFO's FORMAT, ARRAY_MODE and NUMBER_TYPE, which is all
    // color_target() reads.
    const uint32_t type = gx2::surface_format::type(s.format);
    uint32_t number = 0;
    switch (type) {
    case gx2::surface_format::kTypeSnorm: number = 1; break;
    case gx2::surface_format::kTypeUint: number = 4; break;
    case gx2::surface_format::kTypeSint: number = 5; break;
    case gx2::surface_format::kTypeSrgb: number = 6; break;
    case gx2::surface_format::kTypeFloat: number = 7; break;
    default: break;
    }
    info = field(s.format & 0x3F, 2, 6) | field(li.tile_mode, 8, 4) | field(number, 12, 3);
}

// DB_FORMAT for a GX2 depth surface format.
uint32_t db_format_of(uint32_t format) {
    switch (format) {
    case gx2::surface_format::kUnormR16: return 1;
    case gx2::surface_format::kFloatR32: return 6;
    case gx2::surface_format::kFloatD24S8: return 5;
    case gx2::surface_format::kFloatX8X24: return 7;
    default: return 3; // DEPTH_8_24
    }
}

} // namespace

void Renderer::copy_surface(const gx2::Surface& src, uint32_t src_level, uint32_t src_slice, const gx2::Surface& dst,
                            uint32_t dst_level, uint32_t dst_slice) {
    if (tracing() || std::getenv("TTT2_TRACE_COPIES")) {
        std::fprintf(stderr, "copy: src img 0x%08X mip 0x%08X dim %u %ux%ux%u levels %u fmt 0x%03X tile %u swz 0x%08X pitch %u use 0x%X | lvl %u slice %u\n",
                     uint32_t{src.image}, uint32_t{src.mipmaps}, uint32_t{src.dim}, uint32_t{src.width}, uint32_t{src.height},
                     uint32_t{src.depth}, uint32_t{src.mip_levels}, uint32_t{src.format}, uint32_t{src.tile_mode},
                     uint32_t{src.swizzle}, uint32_t{src.pitch}, uint32_t{src.use}, src_level, src_slice);
        std::fprintf(stderr, "copy: dst img 0x%08X mip 0x%08X dim %u %ux%ux%u levels %u fmt 0x%03X tile %u swz 0x%08X pitch %u use 0x%X | lvl %u slice %u\n",
                     uint32_t{dst.image}, uint32_t{dst.mipmaps}, uint32_t{dst.dim}, uint32_t{dst.width}, uint32_t{dst.height},
                     uint32_t{dst.depth}, uint32_t{dst.mip_levels}, uint32_t{dst.format}, uint32_t{dst.tile_mode},
                     uint32_t{dst.swizzle}, uint32_t{dst.pitch}, uint32_t{dst.use}, dst_level, dst_slice);
    }
    if (tracing()) {
        std::fprintf(stderr, "trace: copy surface 0x%08X fmt 0x%03X %ux%u tile %u level %u slice %u -> 0x%08X fmt 0x%03X %ux%u tile %u level %u slice %u\n",
                     uint32_t{src.image}, uint32_t{src.format}, uint32_t{src.width}, uint32_t{src.height},
                     uint32_t{src.tile_mode}, src_level, src_slice, uint32_t{dst.image}, uint32_t{dst.format},
                     uint32_t{dst.width}, uint32_t{dst.height}, uint32_t{dst.tile_mode}, dst_level, dst_slice);
    }
    uint32_t sb, ss, si, db, ds, di;
    surface_level_registers(src, src_level, sb, ss, si);
    surface_level_registers(dst, dst_level, db, ds, di);
    const bool src_depth = (src.use & gx2::surface_use::kDepthBuffer) != 0;
    Target* from = find_target(strip_swizzle(sb << 8, (si >> 8) & 0xF), src.format, src_depth);
    if (from == nullptr) {
        // Only in guest memory: copy the elements, retiling. (Done by the
        // frame itself: a replay must not write guest memory.)
        if (replaying_) return;
        uint32_t address = 0, bytes = 0;
        if (!copy_surface_memory(src, src_level, src_slice, dst, dst_level, dst_slice, address, bytes)) {
            std::fprintf(stderr, "ttt2: gpu: GX2CopySurface fmt 0x%X -> 0x%X not supported\n", uint32_t{src.format},
                         uint32_t{dst.format});
            return;
        }
        cpu_wrote(address, bytes);
        return;
    }
    if (src_slice != 0 || dst_slice != 0) {
        std::fprintf(stderr, "ttt2: gpu: GX2CopySurface between render target slices %u -> %u not supported\n",
                     src_slice, dst_slice);
        return;
    }
    if (src_depth) {
        Target* to = depth_target(db, ds, db_format_of(dst.format) | field(gx2::surface_info(dst, dst_level).tile_mode, 15, 4));
        if (to == nullptr) return;
        copy_target_region(*from, to->image, to->scale_x, to->scale_y, 0, from->pitch, from->height);
        to->written = stamp();
        note_target_written(to);
        return;
    }
    Target* to = color_target(db, ds, di);
    if (to == nullptr) return;
    copy_target_region(*from, to->image, to->scale_x, to->scale_y, 0, std::max(1u, src.width >> src_level),
                       std::max(1u, src.height >> src_level));
    to->written = stamp();
    note_target_written(to);
}

void Renderer::resolve_color(const gx2::ColorBuffer& src, const gx2::Surface& dst, uint32_t dst_level, uint32_t dst_slice) {
    if (tracing()) std::fprintf(stderr, "trace: resolve 0x%08X -> 0x%08X\n", uint32_t{src.surface.image}, uint32_t{dst.image});
    // Render targets are single-sampled here: a resolve is a copy.
    Target* from = color_target(src);
    if (from == nullptr) return;
    uint32_t db, ds, di;
    surface_level_registers(dst, dst_level, db, ds, di);
    if (dst_slice != 0) std::fprintf(stderr, "ttt2: gpu: resolve to slice %u not supported\n", dst_slice);
    Target* to = color_target(db, ds, di);
    if (to == nullptr) return;
    copy_target_region(*from, to->image, to->scale_x, to->scale_y, 0, src.surface.width, src.surface.height);
    to->written = stamp();
    note_target_written(to);
}

void Renderer::convert_depth(const gx2::DepthBuffer& src, const gx2::Surface& dst, uint32_t dst_level,
                             uint32_t dst_slice) {
    if (tracing()) std::fprintf(stderr, "trace: convert depth 0x%08X -> 0x%08X fmt 0x%03X\n", uint32_t{src.surface.image}, uint32_t{dst.image}, uint32_t{dst.format});
    // The depth values become a texture the title samples; keep them as a
    // depth image at the destination address.
    Target* from = depth_target(src);
    if (from == nullptr) return;
    static const bool trace_conv = std::getenv("NFS_TRACE_CONVERT") != nullptr;
    if (trace_conv) {
        std::fprintf(stderr, "convert f%llu %08X->%08X want %ux%u got %ux%u (img %ux%u) written %llu", (unsigned long long)frame_number_,
                     uint32_t{src.surface.image}, uint32_t{dst.image}, uint32_t{src.surface.width},
                     uint32_t{src.surface.height}, from->pitch, from->height, from->image.width, from->image.height,
                     (unsigned long long)from->written);
        std::fputc(10, stderr);
    }
    const gx2::SurfaceInfo li = gx2::surface_info(dst, dst_level);
    const uint32_t base = view_address(dst, dst_level) >> 8;
    const uint32_t size = field(li.pitch / 8 - 1, 0, 10) | field(li.pitch * li.height / 64 - 1, 10, 20);
    const uint32_t db_format = db_format_of(dst.format);
    if (dst_slice != 0) std::fprintf(stderr, "ttt2: gpu: depth conversion to slice %u not supported\n", dst_slice);
    Target* to = depth_target(base, size, db_format | field(li.tile_mode, 15, 4));
    if (to == nullptr) return;
    copy_target_region(*from, to->image, to->scale_x, to->scale_y, 0, src.surface.width, src.surface.height);
    to->written = stamp();
    note_target_written(to);
}


// ------------------------------------------------------------ write-back

void Renderer::queue_write_back(Target* t) {
    static const bool tbdr_opt = [] {
        const char* e = std::getenv("NFS_TBDR_OPT");
        return e != nullptr && e[0] == '1';
    }();
    if (tbdr_opt && cube_targets_.count(t)) return; // GPU-only reflection cubemap faces/mips
    const bool read = t->write_back || (t->write_back_bytes != 0 && t->write_back_bytes <= cpu_read_targets());
    if (!read || replaying_ || t->write_back_queued) return;
    t->write_back_queued = true;
    write_back_targets_.push_back(t);
    if (!shadows_.empty()) forget_written(t->address, t->end); // (the CPU writes it at retirement)
}

// At the end of a submission: the targets it wrote, copied to staging memory.
void Renderer::copy_write_backs() {
    if (write_back_targets_.empty()) return;
    for (Target* t : write_back_targets_) flush_pending_clear(t);
    static const bool tbdr_opt = [] {
        const char* e = std::getenv("NFS_TBDR_OPT");
        return e != nullptr && e[0] == '1';
    }();
    static const bool tbdr_barriers = std::getenv("NFS_TBDR_BARRIERS") != nullptr || tbdr_opt;
    if (!end_rendering("write_back") || !tbdr_barriers) barrier(false);
    const uint64_t value = submitted_ + 1; // this submission's
    std::lock_guard lock(write_back_mutex_);
    for (Target* t : write_back_targets_) {
        t->write_back_queued = false;
        // (Again: stream-out may have written a copy of the same bytes since it was queued.)
        if (!shadows_.empty()) forget_written(t->address, t->end);
        const uint32_t bytes = color_format(t->format).bytes;
        if (!guest_memory_committed(t->address, t->pitch * t->height * bytes)) continue;
        // A free staging buffer large enough, else a new one.
        const uint64_t size = uint64_t{t->pitch} * t->height * bytes;
        auto free = std::find_if(write_back_free_.rbegin(), write_back_free_.rend(),
                                 [&](uint32_t i) { return write_back_staging_[i].size >= size; });
        if (free == write_back_free_.rend()) {
            write_back_free_.push_back(static_cast<uint32_t>(write_back_staging_.size()));
            free = write_back_free_.rbegin();
            // Cached where the driver has such memory: the retirement thread
            // reads it element by element (write-combined memory reads slowly).
            write_back_staging_.push_back(ctx_.create_buffer(
                std::max(kWriteBackBytes, size), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
        }
        const uint32_t staging = *free;
        write_back_free_.erase(std::next(free).base());
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {t->pitch, t->height, 1};
        vkCmdCopyImageToBuffer(cmd(), t->image.image, VK_IMAGE_LAYOUT_GENERAL, write_back_staging_[staging].buffer, 1,
                               &region);
        write_backs_.push_back({value, staging, t->address, t->base_reg, t->tile_mode, bytes * 8, t->pitch, t->height});
        if (tracing()) {
            std::fprintf(stderr, "trace: write back 0x%08X fmt 0x%03X %ux%u tile %u\n", t->address, t->format, t->pitch,
                         t->height, t->tile_mode);
        }
    }
    write_back_targets_.clear();
    // For the host, and before the next submission's commands: its first
    // draw may render into a target these copies read.
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd(), &di);
}

// (Retirement thread.) The copies of the submissions up to `value`, tiled
// into guest memory.
void Renderer::retired(uint64_t value) {
    for (;;) {
        WriteBack w;
        const uint8_t* data;
        {
            std::lock_guard lock(write_back_mutex_);
            if (write_backs_.empty() || write_backs_.front().value > value) return;
            w = write_backs_.front();
            write_backs_.pop_front();
            data = write_back_staging_[w.staging].mapped;
        }
        TiledLevel level{};
        level.data = guest_pointer(w.address);
        level.base256b = w.base_reg;
        level.tile_mode = w.tile_mode;
        level.bpp = w.bpp;
        level.pitch = w.pitch;
        level.height = w.height;
        level.slices = 1;
        level.samples = 1;
        tile(level, w.pitch, w.height, 0, 1, data);
        std::lock_guard lock(write_back_mutex_);
        write_back_free_.push_back(w.staging);
    }
}


// ----------------------------------------------------------------- DMA fills
// NFS probe: NFS MW U clears its G-buffer, light buffers and shadow maps with DMAEFillMem, not GX2 clears. The
// fill is in guest memory already; here, in command order, the render targets it covers take the same value
// (else they keep last frame's content, and the out-of-order "CPU wrote" made the lighting read memory: black
// frames). The GPU reads memory as little-endian words: the pattern's word is the byte-swapped fill value.
namespace {
float half_to_float(uint32_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : e == 31 ? (m ? NAN : INFINITY)
                                                                           : std::ldexp(static_cast<float>(m | 0x400), static_cast<int>(e) - 25);
    return s ? -v : v;
}
float small_float(uint32_t bits, uint32_t mantissa_bits) { // unsigned 5-bit-exponent float (10/11-bit)
    const uint32_t e = bits >> mantissa_bits, m = bits & ((1u << mantissa_bits) - 1);
    if (e == 0) return std::ldexp(static_cast<float>(m), -14 - static_cast<int>(mantissa_bits));
    if (e == 31) return m ? NAN : INFINITY;
    return std::ldexp(static_cast<float>(m | (1u << mantissa_bits)), static_cast<int>(e) - 15 - static_cast<int>(mantissa_bits));
}
float srgb_to_linear(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }
} // namespace

void Renderer::dma_fill(uint32_t address, uint32_t value, uint32_t size) {
    if (tracing()) std::fprintf(stderr, "trace: dma fill 0x%08X size 0x%X value 0x%08X%c", address, size, value, 10);
    if (!replaying_) cpu_wrote(address, size); // memory textures re-check (a replay leaves memory alone)
    const uint64_t end = uint64_t{address} + size;
    const uint32_t word = __builtin_bswap32(value);
    static const bool tbdr_opt = [] {
        const char* e = std::getenv("NFS_TBDR_OPT");
        return e != nullptr && e[0] == '1';
    }();
    static const bool defer_clear = std::getenv("NFS_DEFER_CLEAR") != nullptr || tbdr_opt;
    static const bool tbdr_barriers = std::getenv("NFS_TBDR_BARRIERS") != nullptr || tbdr_opt;
    bool cleared_any = false;
    for (auto& tp : targets_) {
        Target* t = tp.get();
        if (t->address < address || t->end > end) continue; // only targets the fill covers
        const VkFormat vf = t->image.format;
        bool ok = true;
        VkClearValue cv{};
        if (t->depth) {
            VkClearDepthStencilValue v{};
            if (vf == VK_FORMAT_D16_UNORM) v.depth = static_cast<float>(word & 0xFFFF) / 65535.0f;
            else if (vf == VK_FORMAT_D32_SFLOAT_S8_UINT || vf == VK_FORMAT_D24_UNORM_S8_UINT) {
                v.depth = static_cast<float>(word >> 8) / 16777215.0f; // 8_24: Z in the high 24 bits
                v.stencil = word & 0xFF;
            } else if (vf == VK_FORMAT_D32_SFLOAT) v.depth = std::bit_cast<float>(word);
            else ok = false;
            v.depth = std::clamp(v.depth, 0.0f, 1.0f);
            cv.depthStencil = v;
        } else {
            VkClearColorValue c{};
            const auto byte = [&](int i) { return static_cast<float>((word >> (8 * i)) & 0xFF) / 255.0f; };
            switch (vf) {
            case VK_FORMAT_R8G8B8A8_UNORM: for (int i = 0; i < 4; ++i) c.float32[i] = byte(i); break;
            case VK_FORMAT_R8G8B8A8_SRGB:
                for (int i = 0; i < 3; ++i) c.float32[i] = srgb_to_linear(byte(i));
                c.float32[3] = byte(3);
                break;
            case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
                c.float32[0] = small_float(word & 0x7FF, 6);
                c.float32[1] = small_float((word >> 11) & 0x7FF, 6);
                c.float32[2] = small_float(word >> 22, 5);
                c.float32[3] = 1.0f;
                break;
            case VK_FORMAT_R16G16B16A16_SFLOAT:
                c.float32[0] = c.float32[2] = half_to_float(word & 0xFFFF);
                c.float32[1] = c.float32[3] = half_to_float(word >> 16);
                break;
            case VK_FORMAT_R16G16_SFLOAT:
                c.float32[0] = half_to_float(word & 0xFFFF);
                c.float32[1] = half_to_float(word >> 16);
                break;
            case VK_FORMAT_R32_SFLOAT: c.float32[0] = std::bit_cast<float>(word); break;
            case VK_FORMAT_R32_UINT: c.uint32[0] = word; break;
            default: ok = word == 0 || word == 0xFFFFFFFFu; // all-zero / all-ones read the same in any format
                for (int i = 0; i < 4; ++i) { c.uint32[i] = word; }
                if (ok && word == 0xFFFFFFFFu) for (int i = 0; i < 4; ++i) c.float32[i] = 1.0f;
                break;
            }
            cv.color = c;
        }
        if (!ok) {
            static int shown = 0;
            if (shown++ < 8) std::fprintf(stderr, "nfs: dma fill of target %08X (vk format %d) value %08X not decoded%c",
                                          t->address, static_cast<int>(vf), value, 10);
            continue;
        }
        if (defer_clear && t->image.levels == 1 && t->image.layers == 1) {
            if (rendering_ &&
                (pass_depth_ == t || std::find(pass_colors_.begin(), pass_colors_.end(), t) != pass_colors_.end())) {
                end_rendering("dma_fill");
            }
            t->pending_clear = true;
            t->pending_clear_aspect = t->image.aspect;
            t->clear_value = cv;
            t->written = stamp();
            note_target_written(t);
            continue;
        }
        t->pending_clear = false;
        t->pending_clear_aspect = 0;
        if (!cleared_any || !tbdr_barriers) {
            if (!end_rendering("dma_fill") || !tbdr_barriers) barrier(false);
        }
        if (t->depth) {
            VkImageSubresourceRange range{t->image.aspect, 0, 1, 0, t->image.layers};
            vkCmdClearDepthStencilImage(cmd(), t->image.image, VK_IMAGE_LAYOUT_GENERAL, &cv.depthStencil, 1, &range);
        } else {
            VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, t->image.levels, 0, t->image.layers};
            vkCmdClearColorImage(cmd(), t->image.image, VK_IMAGE_LAYOUT_GENERAL, &cv.color, 1, &range);
        }
        cleared_any = true;
        if (!tbdr_barriers) barrier(false);
        t->written = stamp();
        note_target_written(t);
    }
    if (cleared_any && tbdr_barriers) barrier(false);
}

} // namespace cafe::gpu::vk
