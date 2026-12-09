// Textures and samplers.
//
// A texture is a GPU image for one texture resource (the seven
// SQ_TEX_RESOURCE words). Its contents come from guest memory, detiled,
// or from a render target at the same address if the GPU wrote that last.
// GX2Invalidate (SURFACE_SYNC) marks textures whose memory the CPU wrote;
// a dirty texture reloads if the data's hash changed. Textures matching a
// replacement (gpu/replacements.h) show its RGBA8 contents instead.
// Textures and targets the title stopped using are freed (evict_unused).

#include <chrono>
#include <shaderc/shaderc.h>
#include <cstring>
#include <map>
#include "gpu/vulkan/renderer.h"

#include "gpu/latte.h"
#include "gpu/replacements.h"
#include "gpu/tiling.h"
#include "gx2/internal.h"

#include "cafe/runtime.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>

#include "host/digest.h"

namespace cafe::gpu::vk {
namespace {

using namespace latte;

uint64_t hash_words(const uint32_t* words, size_t count) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < count; ++i) h = (h ^ words[i]) * 0x100000001B3ull;
    return h;
}

// Fast hash of guest data, 8 bytes at a time.
uint64_t hash_bytes(const uint8_t* data, size_t size) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ size;
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        uint64_t v;
        std::memcpy(&v, data + i, 8);
        h = (h ^ (v * 0xBF58476D1CE4E5B9ull)) * 0x94D049BB133111EBull;
        h ^= h >> 29;
    }
    for (; i < size; ++i) h = (h ^ data[i]) * 0x100000001B3ull;
    return h;
}

VkImageViewType view_type_of(uint32_t dim) {
    switch (dim) {
    case gx2::kDim1D: return VK_IMAGE_VIEW_TYPE_1D;
    case gx2::kDim3D: return VK_IMAGE_VIEW_TYPE_3D;
    case gx2::kDimCube: return VK_IMAGE_VIEW_TYPE_CUBE;
    case gx2::kDim1DArray: return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case gx2::kDim2DArray: case gx2::kDim2DMsaaArray: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    default: return VK_IMAGE_VIEW_TYPE_2D;
    }
}

struct Resource {
    uint32_t dim, tile_mode, width, height, depth, format, base, mips, base_level, last_level, first_slice, last_slice;
    uint32_t pitch; // SQ_TEX_RESOURCE_WORD0.PITCH, in elements (what the GPU really steps by)
    bool depth_tiles;
    uint32_t sel[4];
};

Resource decode(const uint32_t* w) {
    Resource r{};
    r.dim = w[0] & 7;
    r.tile_mode = (w[0] >> 3) & 0xF;
    r.depth_tiles = (w[0] >> 7) & 1;
    r.width = ((w[0] >> 19) & 0x1FFF) + 1;
    r.pitch = (((w[0] >> 8) & 0x7FF) + 1) * 8;
    r.height = (w[1] & 0x1FFF) + 1;
    r.depth = ((w[1] >> 13) & 0x1FFF) + 1;
    r.format = texture_surface_format(w[1], w[4]);
    r.base = w[2] << 8;
    r.mips = w[3] << 8;
    for (int i = 0; i < 4; ++i) r.sel[i] = (w[4] >> (16 + 3 * i)) & 7;
    r.base_level = (w[4] >> 28) & 0xF;
    r.last_level = w[5] & 0xF;
    r.first_slice = (w[5] >> 4) & 0x1FFF;
    r.last_slice = (w[5] >> 17) & 0x1FFF;
    if (r.dim == gx2::kDim1D || r.dim == gx2::kDim1DArray) r.height = 1;
    if (r.dim == gx2::kDimCube) r.depth *= 6;
    if (r.dim == gx2::kDim1D || r.dim == gx2::kDim2D || r.dim == gx2::kDim2DMsaa) r.depth = 1;
    if (r.dim == gx2::kDim2DMsaa || r.dim == gx2::kDim2DMsaaArray) r.last_level = 0; // LAST_LEVEL holds the samples
    return r;
}

// The GX2 surface a resource describes, laid out as GX2 laid it out.
gx2::Surface surface_of(const Resource& r) {
    gx2::Surface s{};
    s.dim = r.dim == gx2::kDim2DMsaa ? gx2::kDim2D : r.dim == gx2::kDim2DMsaaArray ? gx2::kDim2DArray : r.dim;
    s.width = r.width;
    s.height = r.height;
    s.depth = r.depth;
    s.mip_levels = r.last_level + 1;
    s.format = r.format;
    s.use = gx2::surface_use::kTexture | (r.depth_tiles ? gx2::surface_use::kDepthBuffer : 0);
    s.tile_mode = r.tile_mode;
    s.swizzle = gx2::is_macro_tiled(r.tile_mode) ? (r.base & 0x700) : 0;
    s.image = gx2::is_macro_tiled(r.tile_mode) ? r.base & ~0x700u : r.base;
    s.mipmaps = gx2::is_macro_tiled(r.tile_mode) ? r.mips & ~0x700u : r.mips;
    gx2::calc_surface_size_and_alignment(s);
    // NFS probe: a linear surface the title laid out with a wider pitch than addrlib's minimum (NFS MW U's
    // 16x16 ambient cube: pitch 64, faces 0x1000 apart). The GPU steps by the descriptor's pitch, so must we.
    if (r.tile_mode <= 1 && r.pitch > s.pitch) {
        const uint32_t slices = r.dim == gx2::kDimCube ? std::max(6u, r.depth) : std::max(1u, r.depth);
        const uint32_t bpp = gx2::surface_info(s, 0).bpp;
        s.image_size = std::max<uint32_t>(s.image_size, r.pitch * r.height * slices * (bpp / 8));
        s.pitch = r.pitch;
    }
    return s;
}

VkComponentSwizzle component(const FormatInfo& f, uint32_t sel) {
    static constexpr VkComponentSwizzle kRgba[] = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                                                   VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A};
    switch (sel) {
    case 0: case 1: case 2: case 3: {
        const VkComponentSwizzle m[] = {f.swizzle.r, f.swizzle.g, f.swizzle.b, f.swizzle.a};
        return m[sel] == VK_COMPONENT_SWIZZLE_IDENTITY ? kRgba[sel] : m[sel];
    }
    case 4: return VK_COMPONENT_SWIZZLE_ZERO;
    default: return VK_COMPONENT_SWIZZLE_ONE;
    }
}

} // namespace

Texture* Renderer::texture(const uint32_t words[7]) {
    const uint64_t key = hash_words(words, 7);
    auto& entry = textures_[key];
    if (entry && !std::equal(entry->words.begin(), entry->words.end(), words)) {
        fatal("GPU: texture key collision");
    }
    if (!entry) {
        const Resource r = decode(words);
        const FormatInfo f = color_format(r.format);
        if (f.format == VK_FORMAT_UNDEFINED) {
            static uint32_t reported = 0;
            if (reported != r.format) {
                std::fprintf(stderr, "ttt2: gpu: unsupported texture format 0x%03X (dim %u, %ux%u)\n", r.format, r.dim,
                             r.width, r.height);
            }
            reported = r.format;
            textures_.erase(key);
            return nullptr;
        }
        auto t = std::make_unique<Texture>();
        std::copy(words, words + 7, t->words.begin());
        create_texture_image(*t, 1, 1);
        const gx2::Surface s = surface_of(r);
        t->memory[0][0] = s.image;
        t->memory[0][1] = s.image + s.image_size;
        t->memory[1][0] = s.mipmaps;
        t->memory[1][1] = s.mip_levels > 1 ? uint32_t{s.mipmaps} + s.mipmap_size : uint32_t{s.mipmaps};
        for (uint32_t level = 0; level < std::min(r.last_level + 1, 14u); ++level) {
            uint32_t address = level == 0 ? uint32_t{s.image}
                                          : s.mipmaps + (level > 1 ? uint32_t{s.mip_level_offset[level - 1]} : 0u);
            if (gx2::is_macro_tiled(r.tile_mode)) address &= ~0x700u;
            t->level_address[level] = address;
        }
        for (const auto& range : t->memory) {
            if (range[1] > range[0]) for_pages(range[0], range[1], [&](uint32_t page) { texture_pages_[page].push_back(t.get()); });
        }
        entry = std::move(t);
    }
    load_texture(*entry);
    note_used(*entry);
    return entry.get();
}

// (Re)creates a texture's image and view, scaled by scale_x x scale_y.
void Renderer::create_texture_image(Texture& t, float scale_x, float scale_y) {
    if (t.image.image != VK_NULL_HANDLE) {
        submit(true); // recorded work may still use the old image
        vkDestroyImageView(ctx_.device, t.view, nullptr);
        destroy_image(t.image);
    }
    const Resource r = decode(t.words.data());
    const FormatInfo f = color_format(t.rgba ? fmt::k8_8_8_8 : r.format);
    t.scale_x = scale_x;
    t.scale_y = scale_y;
    const uint32_t layers = r.depth;
    t.image = create_image(f.format, VK_IMAGE_ASPECT_COLOR_BIT, scaled(r.width, scale_x), scaled(r.height, scale_y),
                           layers, r.last_level + 1,
                           VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                               (f.format == VK_FORMAT_R32_SFLOAT ? VK_IMAGE_USAGE_STORAGE_BIT : 0u),
                           view_type_of(r.dim));
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = t.image.image;
    vci.viewType = view_type_of(r.dim);
    vci.format = f.format;
    vci.components = {component(f, r.sel[0]), component(f, r.sel[1]), component(f, r.sel[2]), component(f, r.sel[3])};
    const uint32_t base_level = std::min(r.base_level, r.last_level);
    const uint32_t array_layers = r.dim == gx2::kDim3D ? 1 : layers;
    uint32_t first = std::min(r.first_slice, array_layers - 1);
    uint32_t count = std::min(r.last_slice, array_layers - 1) - first + 1;
    if (vci.viewType == VK_IMAGE_VIEW_TYPE_CUBE) {
        first = 0;
        count = 6;
    } else if (vci.viewType == VK_IMAGE_VIEW_TYPE_2D || vci.viewType == VK_IMAGE_VIEW_TYPE_1D ||
               vci.viewType == VK_IMAGE_VIEW_TYPE_3D) {
        count = 1;
    }
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base_level, r.last_level - base_level + 1, first, count};
    VK_CHECK(vkCreateImageView(ctx_.device, &vci, nullptr, &t.view));
    t.created_value = submitted_ + 1; // its layout barrier is in cmd(): no pre-pass upload before that runs
}

void Renderer::copy_depth_to_texture(const Target& src, Texture& t, uint32_t width, uint32_t height, uint32_t dst_y) {
    flush_pending_clear(&src);
    note_target_read(&src);
    const uint32_t bytes = src.image.format == VK_FORMAT_D16_UNORM ? 2 : 4;
    if (t.scale_x != src.scale_x || t.scale_y != src.scale_y) create_texture_image(t, src.scale_x, src.scale_y);
    width = std::min({scaled(width, src.scale_x), src.image.width, t.image.width});
    dst_y = scaled(dst_y, src.scale_y);
    if (dst_y >= t.image.height) return;
    height = std::min({scaled(height, src.scale_y), src.image.height, t.image.height - dst_y});
    // Through a buffer in video memory: depth and colour images do not
    // copy directly. (The barriers order reuse across submissions.)
    const VkDeviceSize size = VkDeviceSize{width} * height * bytes;
    if (depth_staging_.size < size) {
        if (depth_staging_.buffer != VK_NULL_HANDLE) {
            submit(true);
            ctx_.destroy_buffer(depth_staging_);
        }
#ifdef __APPLE__
        const VkDeviceSize min_staging = std::getenv("NFS_MVK_BIG_STAGING") ? (64u << 20) : (8u << 20);
#else
        const VkDeviceSize min_staging = 64u << 20;
#endif
        depth_staging_ = ctx_.create_buffer(std::max<VkDeviceSize>(size, min_staging),
                                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    static const bool tbdr_opt = [] {
        const char* e = std::getenv("NFS_TBDR_OPT");
        return e != nullptr && e[0] == '1';
    }();
    static const bool tbdr_barriers = std::getenv("NFS_TBDR_BARRIERS") != nullptr || tbdr_opt;
    if (!end_rendering("depth_to_tex") || !tbdr_barriers) barrier(false);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
    region.imageExtent = {width, height, 1};
    vkCmdCopyImageToBuffer(cmd(), src.image.image, VK_IMAGE_LAYOUT_GENERAL, depth_staging_.buffer, 1, &region);
    barrier(false);
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageOffset = {0, static_cast<int32_t>(dst_y), 0};
    vkCmdCopyBufferToImage(cmd(), depth_staging_.buffer, t.image.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    barrier(false);
    profile_mark("depth to texture", src.address, width, height);
}

// NFS probe: a title may read a D24S8 depth buffer through an 8_8_8_8 texture that selects only W (the
// top byte of each word = the stencil). The texture becomes an R8 image of the depth target's stencil
// aspect, every component reading it.
void Renderer::copy_stencil_to_texture(const Target& src, Texture& t, uint32_t width, uint32_t height) {
    flush_pending_clear(&src);
    note_target_read(&src);
    const Resource r = decode(t.words.data());
    // Latte keeps 8_24 depth as 24-bit Z in the HIGH bits and stencil in the low byte, so an 8_8_8_8 read selecting
    // W sees the top 8 bits of depth (a coarse depth the lighting uses), not the stencil. Default: give it depth.
    // NFS_STENCIL_AS=stencil restores the stencil reading (for comparison).
    static const bool as_depth = [] { const char* v = std::getenv("NFS_STENCIL_AS"); return v && std::strcmp(v, "depth") == 0; }();
    const VkFormat format = as_depth ? VK_FORMAT_R32_SFLOAT : VK_FORMAT_R8_UNORM;
    const uint32_t texel_bytes = as_depth ? 4 : 1;
    if (!t.stencil_view || t.scale_x != src.scale_x || t.scale_y != src.scale_y) {
        if (t.image.image != VK_NULL_HANDLE) {
            submit(true);
            vkDestroyImageView(ctx_.device, t.view, nullptr);
            destroy_image(t.image);
        }
        t.scale_x = src.scale_x;
        t.scale_y = src.scale_y;
        t.image = create_image(format, VK_IMAGE_ASPECT_COLOR_BIT, scaled(r.width, src.scale_x),
                               scaled(r.height, src.scale_y), 1, 1,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                               VK_IMAGE_VIEW_TYPE_2D);
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = t.image.image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = format;
        vci.components = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R};
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(ctx_.device, &vci, nullptr, &t.view));
        t.stencil_view = true;
        t.created_value = submitted_ + 1; // layout barrier is in cmd(): no pre-pass upload before it runs
    }
    width = std::min({scaled(width, src.scale_x), src.image.width, t.image.width});
    height = std::min({scaled(height, src.scale_y), src.image.height, t.image.height});
    const VkDeviceSize size = VkDeviceSize{width} * height * texel_bytes;
    if (depth_staging_.size < size) {
        if (depth_staging_.buffer != VK_NULL_HANDLE) {
            submit(true);
            ctx_.destroy_buffer(depth_staging_);
        }
#ifdef __APPLE__
        const VkDeviceSize min_staging = std::getenv("NFS_MVK_BIG_STAGING") ? (64u << 20) : (8u << 20);
#else
        const VkDeviceSize min_staging = 64u << 20;
#endif
        depth_staging_ = ctx_.create_buffer(std::max<VkDeviceSize>(size, min_staging),
                                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    static const bool tbdr_opt = [] {
        const char* e = std::getenv("NFS_TBDR_OPT");
        return e != nullptr && e[0] == '1';
    }();
    static const bool tbdr_barriers = std::getenv("NFS_TBDR_BARRIERS") != nullptr || tbdr_opt;
    if (!end_rendering("stencil_to_tex") || !tbdr_barriers) barrier(false);
    VkBufferImageCopy region{};
    region.imageSubresource = {as_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1};
    region.imageExtent = {width, height, 1};
    vkCmdCopyImageToBuffer(cmd(), src.image.image, VK_IMAGE_LAYOUT_GENERAL, depth_staging_.buffer, 1, &region);
    barrier(!tbdr_opt);
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vkCmdCopyBufferToImage(cmd(), depth_staging_.buffer, t.image.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    barrier(!tbdr_opt);
    profile_mark("stencil to texture", src.address, width, height);
}

// NFS probe: packed 24-bit depth in an RGBA8 colour target (bytes R, G, B = depth bits 0-23) -> float depth.
void Renderer::unpack_depth24_to_texture(const Target& src, Texture& t, uint32_t width, uint32_t height) {
    flush_pending_clear(&src);
    note_target_read(&src);
    { static int shown = 0; if (shown++ < 5) { std::fprintf(stderr, "nfs: unpack depth24 %08X fmt %03X %ux%u -> tex %ux%u", src.address, src.format, src.image.width, src.image.height, t.image.width, t.image.height); std::fputc(10, stderr); } }
    if (unpack_pipeline_ == VK_NULL_HANDLE) {
        static const char* kShader = R"(#version 450
layout(local_size_x = 16, local_size_y = 16) in;
layout(binding = 0) uniform sampler2D src;
layout(binding = 1, r32f) uniform writeonly image2D dst;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(p, imageSize(dst)))) return;
    uvec4 b = uvec4(round(texelFetch(src, min(p, textureSize(src, 0) - 1), 0) * 255.0));
    uint d = b.r | (b.g << 8) | (b.b << 16);
    imageStore(dst, p, vec4(float(d) / 16777215.0));
}
)";
        shaderc_compile_options_t options = shaderc_compile_options_initialize();
        shaderc_compile_options_set_target_env(options, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
        shaderc_compilation_result_t result = shaderc_compile_into_spv(compiler_, kShader, std::strlen(kShader),
                                                                       shaderc_compute_shader, "unpack24", "main", options);
        shaderc_compile_options_release(options);
        if (shaderc_result_get_compilation_status(result) != shaderc_compilation_status_success) {
            fatal("Vulkan: the depth unpack shader does not compile: %s", shaderc_result_get_error_message(result));
        }
        VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mci.codeSize = shaderc_result_get_length(result);
        mci.pCode = reinterpret_cast<const uint32_t*>(shaderc_result_get_bytes(result));
        VkShaderModule module;
        VK_CHECK(vkCreateShaderModule(ctx_.device, &mci, nullptr, &module));
        shaderc_result_release(result);
        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dli.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        dli.bindingCount = 2;
        dli.pBindings = bindings;
        VkDescriptorSetLayout set_layout;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx_.device, &dli, nullptr, &set_layout));
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &set_layout;
        VK_CHECK(vkCreatePipelineLayout(ctx_.device, &pli, nullptr, &unpack_layout_));
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module,
                     "main", nullptr};
        cpi.layout = unpack_layout_;
        VK_CHECK(vkCreateComputePipelines(ctx_.device, VK_NULL_HANDLE, 1, &cpi, nullptr, &unpack_pipeline_));
        vkDestroyShaderModule(ctx_.device, module, nullptr);
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(ctx_.device, &sci, nullptr, &unpack_sampler_));
    }
    if (t.scale_x != src.scale_x || t.scale_y != src.scale_y) create_texture_image(t, src.scale_x, src.scale_y);
    static const bool tbdr_opt = [] {
        const char* e = std::getenv("NFS_TBDR_OPT");
        return e != nullptr && e[0] == '1';
    }();
    static const bool tbdr_barriers = std::getenv("NFS_TBDR_BARRIERS") != nullptr || tbdr_opt;
    if (!end_rendering("unpack_depth") || !tbdr_barriers) barrier(false);
    vkCmdBindPipeline(cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, unpack_pipeline_);
    VkDescriptorImageInfo source{unpack_sampler_, src.image.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo target{VK_NULL_HANDLE, t.image.view, VK_IMAGE_LAYOUT_GENERAL};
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
    ctx_.cmd_push_descriptor_set(cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, unpack_layout_, 0, 2, writes);
    vkCmdDispatch(cmd(), (t.image.width + 15) / 16, (t.image.height + 15) / 16, 1);
    barrier(!tbdr_opt);
    (void)width;
    (void)height;
    profile_mark("depth24 unpack", src.address, t.image.width, t.image.height);
}

static void report_target_texture_once(uint32_t format, float scale) {
    static bool reported = false;
    if (!reported) {
        std::fprintf(stderr, "ttt2: gpu: compressed texture (fmt 0x%03X) over an upscaled render target (x%g)\n", format,
                     static_cast<double>(scale));
    }
    reported = true;
}

// Render targets holding a texture's levels: written by the GPU after the
// CPU last wrote that memory, with elements of the texture's size. Elements
// are texels, or 4x4 blocks of a compressed texture: the title compresses
// textures on the GPU by rendering each block as one 64- or 128-bit texel
// (BC1 over R16G16B16A16, BC3 over R32G32B32A32), and the console reads the
// same memory either way. Returns false when level 0 has no such target.
bool Renderer::load_texture_from_targets(Texture& t) {
    // A mip blit needs the format's blit support (MoltenVK does not promise it for every format): linear when
    // filterable, else nearest, else none (VK_FILTER_MAX_ENUM).
    const auto blit_filter = [this](VkFormat format) {
        static std::map<VkFormat, VkFilter> cache;
        if (auto it = cache.find(format); it != cache.end()) return it->second;
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(ctx_.physical, format, &props);
        const VkFormatFeatureFlags f = props.optimalTilingFeatures;
        const bool blit = (f & VK_FORMAT_FEATURE_BLIT_SRC_BIT) && (f & VK_FORMAT_FEATURE_BLIT_DST_BIT);
        const VkFilter filter = !blit ? VK_FILTER_MAX_ENUM
                                : (f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) ? VK_FILTER_LINEAR
                                                                                          : VK_FILTER_NEAREST;
        cache.emplace(format, filter);
        return filter;
    };
    const Resource r = decode(t.words.data());
    const FormatInfo f = color_format(r.format);
    const uint32_t levels = std::min(r.last_level + 1, 14u);
    const Target* sources[14] = {};
    uint64_t newest = 0;
    for (uint32_t level = 0; level < levels; ++level) {
        const uint32_t address = t.level_address[level];
        const Target* src = find_target(address, 0, false);
        // NFS probe: the newest target here has another element size (NFS MW U draws an RGBA16F pass over its
        // RGBA8 emissive layer's address); the newest target of the texture's own format holds what it reads.
        static const bool fmt_fallback = std::getenv("NFS_FMT_FALLBACK") != nullptr;
        if (fmt_fallback && src != nullptr && color_format(src->format).bytes != f.bytes) {
            if (const Target* same = find_target(address, r.format, false); same != nullptr) src = same;
        }
        // NFS probe: same element size, other format. NFS MW U's lighting pass reads its 4th G-buffer layer (RGBA8
        // at 0xF5570000: the cars' reflections, chrome, paint gloss) right after drawing the sky into its R11G11B10F
        // HDR buffer at the SAME address. On the console both share bytes and the sky only replaces sky pixels; here
        // they are separate images and the newest (the sky's) was copied in -> black layer, matte cars. A target of
        // the texture's own format drawn this frame holds what the title wrote in that format: prefer it.
        // NFS_SAME_FMT_OFF=1 restores the newest-target rule.
        static const bool same_fmt_off = std::getenv("NFS_SAME_FMT_OFF") != nullptr || std::getenv("CAFE_RPX") == nullptr;
        if (!same_fmt_off && src != nullptr && (src->format & 0x3F) != (r.format & 0x3F) &&
            color_format(src->format).bytes == f.bytes) {
            if (const Target* same = find_target(address, r.format, false);
                same != nullptr && same->written > same->overwritten && same->gpu_frame == frame_number_) {
                static std::set<uint64_t> shown;
                if (std::getenv("NFS_TRACE_SAME_FMT") && shown.insert(uint64_t{address} << 32 | r.format << 12 | src->format).second)
                    std::fprintf(stderr, "samefmt %08X tex fmt %03X %ux%u: newest %03X %ux%u -> same %03X %ux%u%c", address,
                                 r.format, r.width, r.height, src->format, src->pitch, src->height, same->format,
                                 same->pitch, same->height, 10);
                src = same;
            }
        }
        if (static const char* ts = std::getenv("NFS_TRACE_SRC"); ts != nullptr && level == 0 &&
            static_cast<uint32_t>(std::strtoul(ts, nullptr, 16)) == address &&
            (src == nullptr || src->written <= src->overwritten || color_format(src->format).bytes != f.bytes)) {
            std::fprintf(stderr, "texfail f%llu %08X want %ux%u fmt %03X: %s got %ux%u fmt %03X written %llu ovw %llu%c",
                         (unsigned long long)frame_number_, address, r.width, r.height, r.format,
                         src == nullptr ? "none" : src->written <= src->overwritten ? "stale" : "bytes",
                         src ? src->pitch : 0u, src ? src->height : 0u, src ? src->format : 0u,
                         src ? (unsigned long long)src->written : 0ull, src ? (unsigned long long)src->overwritten : 0ull, 10);
        }
        if (src == nullptr || src->written <= src->overwritten) {
            static const bool trace_fail = std::getenv("NFS_TRACE_CUBE") != nullptr;
            if (trace_fail && level == 0 && r.dim == gx2::kDimCube)
                std::fprintf(stderr, "cubefail f%llu tex %08X src %s written %llu overwritten %llu\n",
                             (unsigned long long)frame_number_, address, src ? "stale" : "none",
                             src ? (unsigned long long)src->written : 0ull, src ? (unsigned long long)src->overwritten : 0ull);
            if (level == 0) return false;
            continue;
        }
        if (color_format(src->format).bytes != f.bytes) {
            static std::set<uint64_t> reported;
            if (reported.insert(uint64_t{address} << 32 | r.format << 12 | src->format).second) {
                std::fprintf(stderr,
                             "ttt2: gpu: texture 0x%08X level %u (fmt 0x%03X, %ux%u) over a render target of format "
                             "0x%03X\n",
                             address, level, r.format, r.width, r.height, src->format);
            }
            if (level == 0) return false;
            continue;
        }
        sources[level] = src;
        if (src == drc_color_target_ && !drc_target_sampled_) {
            drc_target_sampled_ = true;
            std::fprintf(stderr, "nfs: NFS_SKIP_DRC_RENDER paused (DRC target 0x%08X sampled as texture)\n",
                         src->address);
        }
        note_target_read(src);
        newest = std::max(newest, src->written);
    }
    // NFS probe: a cube/array texture is stale when ANY (level, slice) target was rendered after it was loaded
    // (NFS MW U re-renders its reflection cube one face per frame).
    if (r.depth > 1 && (r.dim == gx2::kDimCube || r.dim == gx2::kDim2DArray)) {
        const bool is_cube = r.dim == gx2::kDimCube;
        for (uint32_t level = 0; level < levels; ++level) {
            if (sources[level] == nullptr) continue;
            if (is_cube && cube_targets_.insert(sources[level]).second) cube_discovery_frame_ = frame_number_;
            const uint64_t sb = uint64_t{sources[level]->pitch} * sources[level]->height * color_format(sources[level]->format).bytes;
            for (uint32_t l = 1; l < r.depth; ++l) {
                const Target* f2 = find_target(static_cast<uint32_t>(t.level_address[level] + l * sb), 0, false);
                if (f2 && f2->written > f2->overwritten && color_format(f2->format).bytes == color_format(r.format).bytes) {
                    newest = std::max(newest, f2->written);
                    if (is_cube && cube_targets_.insert(f2).second) cube_discovery_frame_ = frame_number_;
                }
            }
        }
    }
    static const bool trace_cube = std::getenv("NFS_TRACE_CUBE") != nullptr;
    if (trace_cube && r.dim == gx2::kDimCube) {
        std::fprintf(stderr, "cube f%llu tex %08X %ux%u src %08X fmt %03X written %llu ovw %llu loaded %llu %s", (unsigned long long)frame_number_,
                     t.level_address[0], r.width, r.height, sources[0]->address, sources[0]->format,
                     (unsigned long long)sources[0]->written, (unsigned long long)sources[0]->overwritten,
                     (unsigned long long)t.loaded, (t.source == sources[0] && t.loaded >= newest) ? "CACHED" : "COPY");
        const uint64_t sb = uint64_t{sources[0]->pitch} * sources[0]->height * color_format(sources[0]->format).bytes;
        for (uint32_t l = 1; l < 6; ++l) {
            const Target* f = find_target(static_cast<uint32_t>(t.level_address[0] + l * sb), 0, false);
            if (f) std::fprintf(stderr, " | f%u w%llu o%llu", l, (unsigned long long)f->written, (unsigned long long)f->overwritten);
            else std::fprintf(stderr, " | f%u none", l);
        }
        std::fputc(10, stderr);
    }
    if (static const char* ts = std::getenv("NFS_TRACE_SRC"); ts != nullptr &&
        static_cast<uint32_t>(std::strtoul(ts, nullptr, 16)) == t.level_address[0]) {
        std::fprintf(stderr, "texsrc f%llu %08X want %ux%u fmt %03X got %ux%u fmt %03X written %llu %s%c",
                     (unsigned long long)frame_number_, t.level_address[0], r.width, r.height, r.format,
                     sources[0]->pitch, sources[0]->height, sources[0]->format,
                     (unsigned long long)sources[0]->written,
                     (t.source == sources[0] && t.loaded >= newest) ? "CACHED" : "COPY", 10);
    }
    if (t.source == sources[0] && t.loaded >= newest && t.scale_x == sources[0]->scale_x && t.scale_y == sources[0]->scale_y)
        return true;
    // An upscaled target gives an upscaled texture; levels of another scale
    // than level 0 are left out.
    const float sx = sources[0]->scale_x;
    const float sy = sources[0]->scale_y;
    if ((sx != 1.0f || sy != 1.0f) && f.compressed) {
        report_target_texture_once(r.format, std::max(sx, sy));
        return false;
    }
    if (t.scale_x != sx || t.scale_y != sy) create_texture_image(t, sx, sy);
    const uint32_t block = f.compressed ? 4 : 1;
    for (uint32_t level = 0; level < levels; ++level) flush_pending_clear(sources[level]);
    static const bool merge2 = [] {
        const char* e = std::getenv("NFS_PASS_MERGE2");
        return e != nullptr && e[0] == '1';
    }();
    static const bool tbdr_opt = [] {
        const char* e = std::getenv("NFS_TBDR_OPT");
        return e != nullptr && e[0] == '1';
    }();
    static const bool tbdr_barriers = std::getenv("NFS_TBDR_BARRIERS") != nullptr || merge2 || tbdr_opt;
    const bool incremental =
        (merge2 || tbdr_opt) && t.source == sources[0] && t.scale_x == sx && t.scale_y == sy && t.loaded != 0;
    if (!end_rendering("target_to_tex") || !tbdr_barriers) barrier(false);
    // NFS probe: every (level, slice) of a cube / array texture comes from the target the title rendered it to:
    // slice k of level m lies k * (that level's slice size) past the level's address (CB_COLORn_VIEW slices, see
    // slice_base). NFS MW U's reflection cube has 4 levels x 6 faces, re-rendered piecewise. A (level, slice) no
    // target holds is filtered down from the level above (so it is never uninitialised image memory).
    const bool layered = r.depth > 1 && (r.dim == gx2::kDimCube || r.dim == gx2::kDim2DArray);
    const uint32_t layers = layered ? std::min(r.depth, t.image.layers) : 1u;
    const uint32_t image_levels = std::min(levels, t.image.levels);
    uint64_t prev_written_mask = ~uint64_t{0};
    for (uint32_t level = 0; level < image_levels; ++level) {
        const Target* base = sources[level];
        const uint64_t slice_bytes = base ? uint64_t{base->pitch} * base->height * color_format(base->format).bytes : 0;
        const uint32_t width =
            std::min(scaled(std::max(1u, r.width >> level), sx), std::max(1u, t.image.width >> level));
        const uint32_t height =
            std::min(scaled(std::max(1u, r.height >> level), sy), std::max(1u, t.image.height >> level));
        bool level_wrote = false;
        uint64_t cur_written_mask = 0;
        for (uint32_t layer = 0; layer < layers; ++layer) {
            const Target* src = base;
            if (layer > 0) {
                src = base ? find_target(static_cast<uint32_t>(t.level_address[level] + layer * slice_bytes), 0, false)
                           : nullptr;
                if (src && (src->written <= src->overwritten || color_format(src->format).bytes != f.bytes)) src = nullptr;
                if (src) flush_pending_clear(src);
                if (src) note_target_read(src);
            }
            if (src != nullptr && src->scale_x == sx && src->scale_y == sy) {
                if (incremental && src->written <= t.loaded) continue;
                VkImageCopy region{};
                region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1};
                region.extent = {std::min((width + block - 1) / block, src->image.width),
                                 std::min((height + block - 1) / block, src->image.height), 1};
                vkCmdCopyImage(cmd(), src->image.image, VK_IMAGE_LAYOUT_GENERAL, t.image.image, VK_IMAGE_LAYOUT_GENERAL,
                               1, &region);
                level_wrote = true;
                if (layer < 64) cur_written_mask |= 1ull << layer;
            } else if (level > 0 && layered && !f.compressed && blit_filter(f.format) != VK_FILTER_MAX_ENUM) {
                if (incremental && layer < 64 && !(prev_written_mask & (1ull << layer))) continue;
                VkImageBlit blit{};
                blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, layer, 1};
                blit.srcOffsets[1] = {static_cast<int32_t>(std::max(1u, t.image.width >> (level - 1))),
                                      static_cast<int32_t>(std::max(1u, t.image.height >> (level - 1))), 1};
                blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1};
                blit.dstOffsets[1] = {static_cast<int32_t>(std::max(1u, t.image.width >> level)),
                                      static_cast<int32_t>(std::max(1u, t.image.height >> level)), 1};
                vkCmdBlitImage(cmd(), t.image.image, VK_IMAGE_LAYOUT_GENERAL, t.image.image, VK_IMAGE_LAYOUT_GENERAL, 1,
                               &blit, blit_filter(f.format));
                level_wrote = true;
                if (layer < 64) cur_written_mask |= 1ull << layer;
            }
        }
        prev_written_mask = cur_written_mask;
        static const bool pass_merge = [] {
            const char* e = std::getenv("NFS_PASS_MERGE");
            return e != nullptr && e[0] == '1';
        }();
        if (layered && (!incremental || (level_wrote && level + 1 < image_levels))) {
            barrier(!(pass_merge || merge2 || tbdr_opt)); // the next level may filter from this one
        }
    }
    static const bool pass_merge_end = [] {
        const char* e = std::getenv("NFS_PASS_MERGE");
        return e != nullptr && e[0] == '1';
    }();
    barrier(!(pass_merge_end || merge2 || tbdr_opt));
    profile_mark("texture from target", sources[0]->address, scaled(r.width, sx), scaled(r.height, sy));
    t.source = sources[0];
    t.loaded = stamp();
    t.dirty = false;
    return true;
}

void Renderer::load_texture(Texture& t) {
    if (!trace_shaders_) return load_texture_impl(t);
    const auto begin = std::chrono::steady_clock::now();
    load_texture_impl(t);
    ++frame_tex_loads_;
    frame_tex_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
}

void Renderer::load_texture_impl(Texture& t) {
    const Resource r = decode(t.words.data());
    const FormatInfo f = color_format(r.format);
    // A depth buffer read as a texture.
    const uint32_t hw = r.format & 0x3F;
    if (hw == fmt::k8_24 || hw == fmt::k8_24Float || hw == fmt::k32Float || hw == fmt::k16 ||
        hw == fmt::kX24_8_32Float) {
        const uint32_t depth_address = gx2::is_macro_tiled(r.tile_mode) ? r.base & ~0x700u : r.base;
        if (const Target* src = find_target(depth_address, 0, true); src && src->written > src->overwritten) {
            const bool compatible = (hw == fmt::k16) == (src->image.format == VK_FORMAT_D16_UNORM) &&
                                    hw != fmt::kX24_8_32Float;
            if (!compatible) {
                std::fprintf(stderr, "ttt2: gpu: texture format 0x%03X over a depth buffer of format 0x%03X\n",
                             r.format, src->format);
                return;
            }
            // NFS probe: a texture taller than the depth buffer at its address spans the buffers that follow
            // it in memory (cascaded shadow maps: three 1024x1024 D16 buffers read as one 1024x3072 texture).
            const Target* stacked[8] = {src};
            uint32_t count = 1;
            uint64_t newest = src->written;
            if (r.height > src->height) {
                const uint32_t bytes = (hw == fmt::k16 ? 2u : 4u) * src->pitch * src->height;
                static const bool trace_stack = std::getenv("NFS_TRACE_STACK") != nullptr;
                for (uint32_t k = 1; k < 8 && k * src->height < r.height; ++k) {
                    const Target* next = find_target(depth_address + k * bytes, 0, true);
                    if (trace_stack)
                        std::fprintf(stderr, "stack f%llu %08X k%u at %08X: %s pitch %u/%u h %u/%u fmt %d/%d scale %g/%g written %llu%c",
                                     (unsigned long long)frame_number_, depth_address, k, depth_address + k * bytes,
                                     next ? "found" : "MISSING", next ? next->pitch : 0, src->pitch, next ? next->height : 0,
                                     src->height, next ? int(next->image.format) : 0, int(src->image.format),
                                     next ? next->scale_x : 0.0, src->scale_x, next ? (unsigned long long)next->written : 0ull, 10);
                    if (!next || next->pitch != src->pitch || next->height != src->height ||
                        next->image.format != src->image.format) break;
                    stacked[count++] = next;
                    newest = std::max(newest, next->written);
                }
            }
            if (t.source != src || t.loaded < newest) {
                for (uint32_t k = 0; k < count; ++k)
                    copy_depth_to_texture(*stacked[k], t, r.width, std::min(src->height, r.height - k * src->height),
                                          k * src->height);
                t.source = src;
                t.loaded = stamp();
                t.dirty = false;
            }
            return;
        }
        // NFS probe: no fresh depth buffer there, but a fresh 32-bit colour target: the title wrote packed
        // 24-bit depth into an RGBA8 target and reads it back as 8_24. Unpack it to float depth.
        if (hw == fmt::k8_24) {
            const Target* best = nullptr;
            for (auto& c : targets_) {
                if (c->depth || c->address != depth_address || color_format(c->format).bytes != 4) continue;
                if (c->written <= c->overwritten) continue;
                if (!best || c->written > best->written) best = c.get();
            }
            if (best) {
                if (t.source != best || t.loaded < best->written) {
                    unpack_depth24_to_texture(*best, t, r.width, r.height);
                    t.source = best;
                    t.loaded = stamp();
                    t.dirty = false;
                }
                return;
            }
        }
    }
    // NFS probe: 8_8_8_8 selecting only W over a D24S8 depth buffer reads its stencil.
    if (hw == fmt::k8_8_8_8 && r.sel[0] == 3 && r.sel[1] == 3 && r.sel[2] == 3 && r.sel[3] == 3) {
        const uint32_t depth_address = gx2::is_macro_tiled(r.tile_mode) ? r.base & ~0x700u : r.base;
        if (const Target* src = find_target(depth_address, 0, true);
            src && src->written > src->overwritten && src->image.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            static const bool always = std::getenv("NFS_STENCIL_ALWAYS") != nullptr;
            static const bool trace_st = std::getenv("NFS_TRACE_STENCIL") != nullptr;
            if (trace_st)
                std::fprintf(stderr, "stencil f%llu tex %08X src %08X %ux%u written %llu loaded %llu %s\n",
                             (unsigned long long)frame_number_, r.base, src->address, r.width, r.height,
                             (unsigned long long)src->written, (unsigned long long)t.loaded,
                             (!t.stencil_view || t.source != src || t.loaded < src->written) ? "COPY" : "CACHED");
            if (always || !t.stencil_view || t.source != src || t.loaded < src->written) {
                copy_stencil_to_texture(*src, t, r.width, r.height);
                t.source = src;
                t.loaded = stamp();
                t.dirty = false;
            }
            return;
        }
    }
    // Render targets at the texture's address, written after the CPU last
    // wrote the memory, hold the contents.
    if (load_texture_from_targets(t)) return;
    if (t.replacement >= 0 && t.replacement_generation != gpu::texture_replacements_generation()) {
        t.dirty = true; // shows a replacement whose contents changed
        t.hash = 0;
    }
    if (!t.dirty && t.source == nullptr) return;
    // A replay renders the frame's data again: what the CPU wrote since is the next frame's.
    if (replaying_ && t.loaded != 0) return;

    const gx2::Surface s = surface_of(r);
    if (!guest_memory_committed(s.image, s.image_size) ||
        (s.mip_levels > 1 && !guest_memory_committed(s.mipmaps, s.mipmap_size))) {
        t.dirty = false;
        return;
    }
    uint64_t h = hash_bytes(guest_pointer(s.image), s.image_size);
    if (const char* w = std::getenv("TTT2_WATCH")) {
        if (static_cast<uint32_t>(std::strtoul(w, nullptr, 16)) == s.image) {
            std::fprintf(stderr, "watch: texture load 0x%08X hash %016llx (frame %llu)\n", uint32_t{s.image},
                         static_cast<unsigned long long>(h), static_cast<unsigned long long>(frame_number_));
        }
    }
    if (s.mip_levels > 1) h ^= hash_bytes(guest_pointer(s.mipmaps), s.mipmap_size) * 31;
    if (static const bool sum_cube = std::getenv("NFS_SUM_CUBE") != nullptr; sum_cube && r.dim == gx2::kDimCube) {
        const uint8_t* p = static_cast<const uint8_t*>(guest_pointer(s.image));
        uint64_t sum = 0, nz = 0;
        for (uint32_t i = 0; i < s.image_size; ++i) { sum += p[i]; nz += p[i] != 0; }
        std::fprintf(stderr, "cubesum f%llu %08X %ux%u size %u hash %016llx avg %.2f nonzero %llu first %02X%02X%02X%02X\n",
                     static_cast<unsigned long long>(frame_number_), uint32_t{s.image}, r.width, r.height,
                     uint32_t{s.image_size}, static_cast<unsigned long long>(h), double(sum) / s.image_size,
                     static_cast<unsigned long long>(nz), p[0], p[1], p[2], p[3]);
    }
    t.dirty = false;
    if (h == t.hash && t.source == nullptr && t.loaded != 0 && t.scale_x == 1.0f && t.scale_y == 1.0f) return;
    if (t.scale_x != 1.0f || t.scale_y != 1.0f) create_texture_image(t, 1, 1);
    t.hash = h;
    t.source = nullptr;
    t.loaded = stamp();

    const uint32_t first_non_macro = (s.swizzle >> 16) & 0xFF;
    const uint32_t block = f.compressed ? 4 : 1;
    const auto tiled_level = [&](uint32_t level) {
        const gx2::SurfaceInfo li = gx2::surface_info(s, level);
        uint32_t level_address = level == 0 ? uint32_t{s.image} : s.mipmaps + (level > 1 ? uint32_t{s.mip_level_offset[level - 1]} : 0u);
        const uint32_t swizzle = gx2::is_macro_tiled(li.tile_mode) && level < first_non_macro ? (s.swizzle & 0x700) : 0;
        TiledLevel tl{};
        tl.data = guest_pointer(level_address);
        tl.base256b = (level_address | swizzle) >> 8;
        tl.tile_mode = li.tile_mode;
        tl.bpp = li.bpp;
        tl.pitch = (level == 0 && r.tile_mode <= 1 && r.pitch > li.pitch) ? r.pitch : li.pitch;
        tl.height = li.height;
        tl.slices = std::max(li.depth, 1u);
        tl.samples = 1;
        tl.depth = r.depth_tiles;
        return tl;
    };
    // Level 0 in rows, for the replacements and TTT2_TRACE_TEXTURES (which
    // prints the MD5 a replacement names).
    static const bool trace = std::getenv("TTT2_TRACE_TEXTURES") != nullptr;
    std::array<uint8_t, 16> md5{};
    const auto& replacements = gpu::texture_replacements();
    const bool candidate = r.dim == gx2::kDim2D && r.depth == 1 &&
                           std::any_of(replacements.begin(), replacements.end(), [&](const gpu::TextureReplacement& c) {
                               return c.width == r.width && c.height == r.height && c.format == hw;
                           });
    if (candidate || (trace && hw != fmt::k8)) {
        const uint32_t ew = (r.width + block - 1) / block, eh = (r.height + block - 1) / block;
        std::vector<uint8_t> level0(size_t{ew} * eh * f.bytes);
        detile(tiled_level(0), ew, eh, 0, 1, level0.data());
        md5 = host::digest<16>(level0);
        if (trace) {
            static std::set<std::array<uint8_t, 16>> seen;
            if (seen.insert(md5).second) {
                char hex[33];
                for (int i = 0; i < 16; ++i) std::snprintf(hex + 2 * i, 3, "%02x", md5[i]);
                std::fprintf(stderr, "ttt2: texture 0x%08X %ux%u format 0x%03X levels %u md5 %s (frame %llu)\n",
                             uint32_t{s.image}, r.width, r.height, r.format, uint32_t{s.mip_levels}, hex,
                             static_cast<unsigned long long>(frame_number_));
            }
        }
    }
    t.replacement = -1;
    for (size_t i = 0; candidate && i < replacements.size(); ++i) {
        const gpu::TextureReplacement& c = replacements[i];
        if (c.width == r.width && c.height == r.height && c.format == hw && c.md5 == md5) t.replacement = static_cast<int>(i);
    }
    const std::vector<uint8_t>* replaced = nullptr;
    if (t.replacement >= 0) {
        t.replacement_generation = gpu::texture_replacements_generation();
        replaced = replacements[t.replacement].contents();
        if (replaced && replaced->size() != size_t{r.width} * r.height * 4) replaced = nullptr;
    }
    if ((replaced != nullptr) != t.rgba) {
        t.rgba = replaced != nullptr;
        create_texture_image(t, 1, 1);
    }
    static const bool merge2 = [] {
        const char* e = std::getenv("NFS_PASS_MERGE2");
        return e != nullptr && e[0] == '1';
    }();
    static const bool tbdr_opt = [] {
        const char* e = std::getenv("NFS_TBDR_OPT");
        return e != nullptr && e[0] == '1';
    }();
    static const char* dump_dir = std::getenv("TTT2_DUMP_TEXTURES");
    // Pre-pass upload_cmd_: avoid breaking an open TBDR render pass for CPU texture uploads
    // when the texture has not yet been bound or created in this submission.
    const bool use_prepass = merge2 && rendering_ && dump_dir == nullptr && t.used_value != submitted_ + 1 &&
                             t.created_value != submitted_ + 1;
    static const bool tbdr_barriers = std::getenv("NFS_TBDR_BARRIERS") != nullptr || merge2 || tbdr_opt;
    if (!use_prepass && (!end_rendering("load_texture") || !tbdr_barriers)) barrier(false);
    if (replaced) {
        // Level 0 as given, each smaller level the average of the one above.
        std::vector<uint8_t> level(*replaced);
        uint32_t width = r.width, height = r.height;
        for (uint32_t i = 0;; ++i) {
            VkDeviceSize offset = 0;
            std::memcpy(upload(level.size(), 16, offset), level.data(), level.size());
            VkBufferImageCopy region{};
            region.bufferOffset = offset;
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i, 0, 1};
            region.imageExtent = {width, height, 1};
            vkCmdCopyBufferToImage(use_prepass ? upload_cmd() : cmd(), ring_.buffer(), t.image.image,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &region);
            if (i + 1 >= s.mip_levels || (width == 1 && height == 1)) break;
            const uint32_t w = std::max(1u, width / 2), h = std::max(1u, height / 2);
            std::vector<uint8_t> smaller(size_t{w} * h * 4);
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    for (uint32_t k = 0; k < 4; ++k) {
                        uint32_t sum = 0;
                        for (uint32_t dy = 0; dy < 2; ++dy) {
                            for (uint32_t dx = 0; dx < 2; ++dx) {
                                const uint32_t sx = std::min(width - 1, 2 * x + dx), sy = std::min(height - 1, 2 * y + dy);
                                sum += level[(size_t{sy} * width + sx) * 4 + k];
                            }
                        }
                        smaller[(size_t{y} * w + x) * 4 + k] = static_cast<uint8_t>((sum + 2) / 4);
                    }
                }
            }
            level = std::move(smaller);
            width = w;
            height = h;
        }
        if (!use_prepass) {
            barrier();
            profile_mark("texture replaced", uint32_t{s.image}, r.width, r.height);
        }
        return;
    }
    const gpu::PlaneFilter& plane_filter = gpu::plane_filter();
    for (uint32_t level = 0; level < s.mip_levels; ++level) {
        const uint32_t width = std::max(1u, r.width >> level), height = std::max(1u, r.height >> level);
        const uint32_t ew = (width + block - 1) / block, eh = (height + block - 1) / block;
        const uint32_t slices = r.dim == gx2::kDim3D ? std::max(1u, r.depth >> level) : r.depth;
        const VkDeviceSize bytes = VkDeviceSize{ew} * eh * slices * f.bytes;
        VkDeviceSize offset = 0;
        uint8_t* staging = upload(bytes, 16, offset);
        if (level == 0 && hw == fmt::k8 && slices == 1 && plane_filter) {
            // (Staging memory is slow to read back.)
            std::vector<uint8_t> plane(bytes);
            detile(tiled_level(level), ew, eh, 0, slices, plane.data());
            plane_filter(uint32_t{s.image}, ew, eh, plane.data());
            std::memcpy(staging, plane.data(), plane.size());
        } else {
            detile(tiled_level(level), ew, eh, 0, slices, staging);
        }
        if (hw == fmt::k8_24) { // 24-bit unorm depth in the low bits, as a float
            auto* v = reinterpret_cast<uint32_t*>(staging);
            for (VkDeviceSize i = 0; i < bytes / 4; ++i) {
                const float d = static_cast<float>(v[i] & 0xFFFFFF) / 16777215.0f;
                std::memcpy(&v[i], &d, 4);
            }
        }
        VkBufferImageCopy region{};
        region.bufferOffset = offset;
        region.bufferRowLength = ew * block;
        region.bufferImageHeight = eh * block;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, r.dim == gx2::kDim3D ? 1 : slices};
        region.imageExtent = {width, height, r.dim == gx2::kDim3D ? slices : 1};
        vkCmdCopyBufferToImage(use_prepass ? upload_cmd() : cmd(), ring_.buffer(), t.image.image,
                               VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    }
    if (!use_prepass) barrier();
    if (!use_prepass) profile_mark("texture upload", uint32_t{s.image}, r.width, r.height);
    // TTT2_DUMP_TEXTURES=<directory>: every texture loaded from memory, as PNG.
    static const char* dump = std::getenv("TTT2_DUMP_TEXTURES");
    if (dump && r.dim == gx2::kDim2D) {
        Image rgba = create_image(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, r.width, r.height, 1, 1,
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_VIEW_TYPE_2D);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {static_cast<int32_t>(r.width), static_cast<int32_t>(r.height), 1};
        blit.dstSubresource = blit.srcSubresource;
        blit.dstOffsets[1] = blit.srcOffsets[1];
        vkCmdBlitImage(cmd(), t.image.image, VK_IMAGE_LAYOUT_GENERAL, rgba.image, VK_IMAGE_LAYOUT_GENERAL, 1, &blit,
                       VK_FILTER_NEAREST);
        char name[128];
        std::snprintf(name, sizeof(name), "/tex_%08X_%03X_%ux%u_t%u.png", uint32_t{s.image}, r.format, r.width, r.height,
                      r.tile_mode);
        save_image(rgba, std::string(dump) + name);
        destroy_image(rgba);
    }
}

void Renderer::mark_textures_dirty(uint32_t address, uint64_t end) {
    if (end - address > (64u << 20)) { // huge: every texture
        for (auto& [key, t] : textures_) {
            for (const auto& range : t->memory) {
                if (range[0] < end && range[1] > address) t->dirty = true;
            }
        }
        return;
    }
    for_pages(address, end, [&](uint32_t page) {
        const auto it = texture_pages_.find(page);
        if (it == texture_pages_.end()) return;
        for (Texture* t : it->second) {
            for (const auto& range : t->memory) {
                if (range[0] < end && range[1] > address) t->dirty = true;
            }
        }
    });
}

void Renderer::invalidate(uint32_t address, uint32_t size, uint32_t coherency_flags) {
    static const uint32_t watch = [] {
        const char* w = std::getenv("TTT2_WATCH");
        return w ? static_cast<uint32_t>(std::strtoul(w, nullptr, 16)) : 0u;
    }();
    if (watch) {
        if (address < uint64_t{watch} + 0x30000 && uint64_t{address} + size > watch) {
            std::fprintf(stderr, "watch: surface sync 0x%08X+0x%X flags 0x%08X (frame %llu)\n", address, size,
                         coherency_flags, static_cast<unsigned long long>(frame_number_));
        }
    }
    // A texture cache invalidation: textures loaded from this memory check
    // whether it changed (the DMA engine or the CPU may have written it).
    if (size == 0 || !(coherency_flags & (1u << 23))) return;
    // Titles flush the whole cache every frame; CPU writes come through
    // cpu_wrote(), so only a ranged invalidation suggests changed data.
    if (size >= 0x80000000u) return;
    mark_textures_dirty(address, uint64_t{address} + size);
}

void Renderer::textures_dirty(uint32_t address, uint32_t size) {
    if (size == 0) return;
    mark_textures_dirty(address, uint64_t{address} + size);
}

void Renderer::cpu_invalidated(uint32_t address, uint32_t size) {
    static const bool old_way = std::getenv("NFS_INVALIDATE_KILLS_TARGETS") != nullptr;
    keep_live_targets_ = !old_way;
    cpu_wrote(address, size);
    keep_live_targets_ = false;
}

void Renderer::cpu_wrote(uint32_t address, uint32_t size) {
    if (logging_) forget_snapshots(address, size);
    const uint64_t end = uint64_t{address} + size;
    static const uint32_t watch = [] {
        const char* w = std::getenv("TTT2_WATCH");
        return w ? static_cast<uint32_t>(std::strtoul(w, nullptr, 16)) : 0u;
    }();
    if (watch && address < uint64_t{watch} + 0x30000 && end > watch) {
        std::fprintf(stderr, "watch: cpu wrote 0x%08X-0x%08X (frame %llu)\n", address, static_cast<uint32_t>(end),
                     static_cast<unsigned long long>(frame_number_));
    }
    if (size == 0) return;
    if (!shadows_.empty()) forget_written(address, end);
    mark_textures_dirty(address, end);
    // The CPU's data is newer than a render target over the same memory.
    // (A flush of everything says nothing about render targets.)
    if (size < 0x10000000) {
        uint64_t now = 0;
        for (auto& t : targets_) {
            if (t->address < end && t->end > address) {
                // A CPU cache invalidate over a target the GPU drew this frame or the last one says nothing
                // about its content (NFS MW U invalidates its live light buffer every frame).
                if (keep_live_targets_ && t->gpu_frame + 1 >= frame_number_) continue;
                t->overwritten = now ? now : (now = stamp());
                if (static const char* ts = std::getenv("NFS_TRACE_SRC");
                    ts != nullptr && static_cast<uint32_t>(std::strtoul(ts, nullptr, 16)) == t->address)
                    std::fprintf(stderr, "cpuover f%llu target %08X %ux%u by cpu write %08X-%08X (%u bytes) via %s gpu_frame %llu%c",
                                 (unsigned long long)frame_number_, t->address, t->pitch, t->height, address,
                                 static_cast<uint32_t>(end), size, keep_live_targets_ ? "invalidate" : "write",
                                 (unsigned long long)t->gpu_frame, 10);
            }
        }
    }
    if (end - address > (64u << 20)) {
        programs_.clear();
        program_pages_.clear();
        return;
    }
    for_pages(address, end, [&](uint32_t page) {
        const auto pages = program_pages_.find(page);
        if (pages == program_pages_.end()) return;
        for (uint64_t key : pages->second) {
            const uint32_t p_address = static_cast<uint32_t>(key >> 32), p_size = static_cast<uint32_t>(key);
            if (p_address < end && uint64_t{p_address} + p_size > address) programs_.erase(key);
        }
    });
}

const Image& Renderer::null_texture() {
    if (null_texture_.image == VK_NULL_HANDLE) {
        null_texture_ = create_image(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 1, 1,
                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_VIEW_TYPE_2D);
        const VkClearColorValue zero{};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd(), null_texture_.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
        barrier();
    }
    return null_texture_;
}

// ------------------------------------------------------------ unused images

// Forgets a target wherever it is named and frees its images.
void Renderer::drop_target(Target* t) {
    for (auto& [key, x] : textures_) {
        if (x->source != t) continue;
        x->source = nullptr; // (loaded again: from guest memory or another target)
        x->dirty = true;
        x->hash = 0;
    }
    for (auto& c : pass_colors_) {
        if (c == t) c = nullptr;
    }
    if (pass_depth_ == t) pass_depth_ = nullptr;
    if (drc_color_target_ == t) {
        drc_color_target_ = nullptr;
        drc_target_sampled_ = false;
    }
    cube_targets_.erase(t);
    std::erase(write_back_targets_, t);
    std::erase(carried_, t);
    std::erase(view_kept_, t);
    if (const auto it = targets_by_addr_.find(t->address); it != targets_by_addr_.end()) {
        std::erase(it->second, t);
        if (it->second.empty()) targets_by_addr_.erase(it);
    }
    destroy_image(t->image);
    destroy_image(t->start_copy);
    destroy_image(t->end_copy);
    destroy_image(t->view_copy);
}

// Every 60 title frames (renderer.h). A target goes only when its memory
// holds newer data too, the CPU's or that of another target over it
// rendered later: the others hold what only the GPU rendered, which the
// title may sample again (50-120 of them, mostly small mip chains rendered
// at a load).
void Renderer::evict_unused() {
    if (!evict_ || frame_number_ % 60 != 0) return;
    uint64_t done = 0;
    VK_CHECK(vkGetSemaphoreCounterValue(ctx_.device, timeline_, &done));
    const auto unused = [&](uint64_t frame, uint64_t value) {
        return frame_number_ - frame >= kUnusedFrames && value <= done;
    };
    // Targets first: the textures copied from them forget them.
    std::vector<Target*> drop;
    for (const auto& owned : targets_) {
        Target* t = owned.get();
        if (!unused(t->used_frame, t->used_value)) continue;
        bool newer = t->overwritten > t->written;
        for (size_t i = 0; !newer && i < targets_.size(); ++i) {
            const Target* o = targets_[i].get();
            newer = o != t && o->written > t->written && o->address < t->end && o->end > t->address;
        }
        if (newer) drop.push_back(t);
    }
    if (!drop.empty()) {
        for (Target* t : drop) drop_target(t);
        std::erase_if(targets_, [&](const std::unique_ptr<Target>& t) {
            return std::find(drop.begin(), drop.end(), t.get()) != drop.end();
        });
        evicted_targets_ += drop.size();
    }
    for (auto it = textures_.begin(); it != textures_.end();) {
        Texture* t = it->second.get();
        if (!unused(t->used_frame, t->used_value)) {
            ++it;
            continue;
        }
        for (const auto& range : t->memory) {
            if (range[1] <= range[0]) continue;
            for_pages(range[0], range[1], [&](uint32_t page) {
                const auto p = texture_pages_.find(page);
                if (p == texture_pages_.end()) return;
                std::erase(p->second, t);
                if (p->second.empty()) texture_pages_.erase(p);
            });
        }
        vkDestroyImageView(ctx_.device, t->view, nullptr);
        destroy_image(t->image);
        it = textures_.erase(it);
        ++evicted_textures_;
    }
}

// ---------------------------------------------------------------- samplers

VkSampler Renderer::sampler(const uint32_t words[3], const float border[4], bool compare) {
    uint32_t key_words[8] = {words[0], words[1], words[2], compare};
    const uint32_t border_type = (words[0] >> 22) & 3;
    if (border_type == 3) {
        for (int i = 0; i < 4; ++i) std::memcpy(&key_words[4 + i], &border[i], 4);
    }
    const uint64_t key = hash_words(key_words, 8);
    if (auto it = samplers_.find(key); it != samplers_.end()) return it->second;

    const auto address_mode = [&](uint32_t clamp) {
        switch (clamp) {
        case 0: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
        case 1: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case 2: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case 3: case 5: case 7:
            return ctx_.mirror_clamp_to_edge ? VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE
                                             : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        }
    };
    const uint32_t w0 = words[0], w1 = words[1];
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.addressModeU = address_mode(w0 & 7);
    sci.addressModeV = address_mode((w0 >> 3) & 7);
    sci.addressModeW = address_mode((w0 >> 6) & 7);
    const uint32_t mag = (w0 >> 9) & 7, min = (w0 >> 12) & 7, mip = (w0 >> 17) & 3;
    sci.magFilter = (mag & 1) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.minFilter = (min & 1) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.mipmapMode = mip == 2 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.minLod = (w1 & 0x3FF) / 64.0f;
    sci.maxLod = ((w1 >> 10) & 0x3FF) / 64.0f;
    if (mip == 0) sci.maxLod = sci.minLod; // no mipmapping
    sci.mipLodBias = static_cast<float>(static_cast<int32_t>(w1 << 0) >> 20) / 64.0f;
    uint32_t aniso = (w0 >> 19) & 7;
    // NFS probe: 16x anisotropic filtering for every trilinear sampler (as Cemu graphic packs force): roads and
    // walls stay sharp at grazing angles at high render scales. NFS_ANISO=0..4 (log2; 0 = the title's own).
    static const int forced = [] { const char* v = std::getenv("NFS_ANISO"); return v ? std::atoi(v) : (std::getenv("CAFE_RPX") ? 4 : 0); }();
    const bool force = forced > 0 && (min & 1) && mip == 2 && !compare;
    if (force) aniso = std::max<uint32_t>(aniso, static_cast<uint32_t>(forced));
    if (((mag >= 2 || min >= 2) && aniso > 0) || force) {
        sci.anisotropyEnable = VK_TRUE;
        sci.maxAnisotropy = std::min<float>(static_cast<float>(1u << std::min(aniso, 4u)),
                                            ctx_.properties.limits.maxSamplerAnisotropy);
    }
    if (compare) {
        sci.compareEnable = VK_TRUE;
        sci.compareOp = static_cast<VkCompareOp>((w0 >> 26) & 7);
    }
    VkSamplerCustomBorderColorCreateInfoEXT custom{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    switch (border_type) {
    case 0: sci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK; break;
    case 1: sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK; break;
    case 2: sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE; break;
    default:
        if (ctx_.custom_border_color) {
            sci.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
            for (int i = 0; i < 4; ++i) custom.customBorderColor.float32[i] = border[i];
            sci.pNext = &custom;
        } else {
            sci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
        }
        break;
    }
    VkSampler s;
    VK_CHECK(vkCreateSampler(ctx_.device, &sci, nullptr, &s));
    samplers_[key] = s;
    return s;
}

} // namespace cafe::gpu::vk
