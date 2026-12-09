// Renderer setup, command recording and synchronisation, scan-out and
// presentation.

#include "gpu/vulkan/renderer.h"
#include "nfs_aspect.h"
#include "nfs_graphics.h"

#ifdef __APPLE__
#include <vulkan/vulkan_metal.h>
#endif

#include "gpu/overlay.h"
#include "gpu/vulkan/png.h"
#include "host/display_settings.h"
#include "host/window.h"

#include "cafe/runtime.h"

#include <shaderc/shaderc.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

namespace cafe::gpu {

std::unique_ptr<Backend> make_vulkan_backend() { return std::make_unique<vk::Renderer>(); }

namespace vk {
namespace {

double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#ifdef __APPLE__
constexpr VkDeviceSize kRingSize = 128ull << 20;
#else
constexpr VkDeviceSize kRingSize = 256ull << 20;
#endif

} // namespace

Renderer::Renderer() {
    ctx_.init(host::vulkan_instance_extensions());
    init_formats(ctx_.physical);
    guest_.init(ctx_);
    ring_.init(ctx_, kRingSize);
    init_shadows();
    if (const char* e = std::getenv("TTT2_EVICT")) evict_ = *e != '0';
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VK_CHECK(vkCreateSemaphore(ctx_.device, &sci, nullptr, &acquired_));

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = ctx_.queue_family;
    pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_CHECK(vkCreateCommandPool(ctx_.device, &pci, nullptr, &pool_));
    for (Slot& slot : slots_) {
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool_;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(ctx_.device, &cai, &slot.cmd));
        VK_CHECK(vkAllocateCommandBuffers(ctx_.device, &cai, &slot.upload_cmd));
    }
    VkSemaphoreTypeCreateInfo tci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
#ifdef __APPLE__
    VkExportMetalObjectCreateInfoEXT export_timeline{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT};
    if (ctx_.metal_objects) {
        // Exported as an MTLSharedEvent so MetalFX can wait on Vulkan submissions without CPU stalls.
        export_timeline.exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_SHARED_EVENT_BIT_EXT;
        tci.pNext = &export_timeline;
    }
#endif
    VkSemaphoreCreateInfo tsci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    tsci.pNext = &tci;
    VK_CHECK(vkCreateSemaphore(ctx_.device, &tsci, nullptr, &timeline_));
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = 2 * kSlots;
    VK_CHECK(vkCreateQueryPool(ctx_.device, &qci, nullptr, &busy_pool_));

    if (const char* f = std::getenv("TTT2_TRACE_FRAME")) trace_frame_ = std::strtoull(f, nullptr, 10);
    // Render scale: explicit sub-1.0 TTT2_SCALE (0.75/0.5) or NFS_METALFX_PRESET (when TTT2_SCALE
    // is unset), else display.ini / TTT2_SCALE, else auto_scale of the display.
    const char* scale_env = std::getenv("TTT2_SCALE");
    if (const float sub = nfs_sub1_scale(scale_env); sub > 0.0f) {
        scale_ = sub;
    } else if ((scale_env == nullptr || scale_env[0] == '\0') && nfs_metalfx_preset_scale() > 0.0f) {
        scale_ = nfs_metalfx_preset_scale();
    } else if (const float chosen = host::display::active().scale; chosen > 0) {
        scale_ = chosen;
    } else {
        uint32_t dw = 0, dh = 0;
        host::display_size(dw, dh);
        scale_ = host::display::auto_scale(dh);
    }
    nfs_aspect_scales(scale_, scale_x_, scale_y_);
    if (scale_x_ != scale_y_) {
        std::fprintf(stderr, "ttt2: GPU: rendering at %ux%u (scale %gx%g, aspect %.4f)\n", scaled(1280, scale_x_),
                     scaled(720, scale_y_), static_cast<double>(scale_x_), static_cast<double>(scale_y_),
                     static_cast<double>(nfs_aspect_ratio()));
    } else {
        std::fprintf(stderr, "ttt2: GPU: rendering at %ux%u (scale %g)\n", scaled(1280, scale_), scaled(720, scale_),
                     static_cast<double>(scale_));
    }
    compiler_ = shaderc_compiler_initialize();
    load_pipeline_cache();
    trace_shaders_ = std::getenv("TTT2_TRACE_SHADERS") != nullptr;
    async_shaders_ = host::display::active().async_shaders;
    if (async_shaders_) {
        // Few: the title's own threads and this one need the processor too.
        unsigned workers = std::clamp((std::thread::hardware_concurrency() + 1) / 4, 1u, 4u);
        if (const char* n = std::getenv("TTT2_SHADER_THREADS")) workers = std::clamp(std::atoi(n), 1, 16);
        jobs_.start(workers);
        max_late_pipelines_ = 2 * workers;
        // NFS (Mac): TTT2_QUEUED_PIPELINES lets more wait for a worker. Past the limit a new pipeline is built on the
        // gpu thread while the game waits (~40 ms each through MoltenVK on an M1: a new area's burst froze 0.6 s);
        // queued instead, its draws come in a few frames late.
        if (const char* n = std::getenv("TTT2_QUEUED_PIPELINES")) max_late_pipelines_ = static_cast<uint32_t>(std::atoi(n));
        if (const char* n = std::getenv("TTT2_LATE_PIPELINES")) max_frame_late_pipelines_ = static_cast<uint32_t>(std::atoi(n));
        std::fprintf(stderr, "ttt2: GPU: shaders compile in the background (%u threads%s)\n", workers,
                     ctx_.pipeline_cache_control ? "" : "; the device cannot ask the pipeline cache what it has");
    }
    surface_ = host::create_vulkan_surface(ctx_.instance);
    init_interpolation();
    start_presenter();
    window_start_ = now_seconds();
    thread_cpu_report(); // (the `ttt2: cpu:` line covers the same time as the statistics)
}

// (The game ends with the process: this is for a renderer that is taken
// down before that. The workers stop before anything they use goes.)
Renderer::~Renderer() {
    jobs_.stop();
    save_pipeline_cache();
}

// ------------------------------------------------------------- commands

VkCommandBuffer Renderer::cmd() {
    if (!recording_) {
        Slot& slot = slots_[slot_];
        if (slot.value != 0) {
            wait_value(slot.value);
            // Its GPU execution time, for the statistics.
            uint64_t ts[2];
            if (vkGetQueryPoolResults(ctx_.device, busy_pool_, 2 * slot_, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT) ==
                    VK_SUCCESS &&
                ts[1] >= ts[0]) {
                busy_seconds_ += (ts[1] - ts[0]) * ctx_.properties.limits.timestampPeriod * 1e-9;
                busy_total_ += (ts[1] - ts[0]) * ctx_.properties.limits.timestampPeriod * 1e-9;
            }
        }
        cmd_ = slot.cmd;
        recording_time_ = now_seconds();
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd_, &bi));
        recording_ = true;
        vkCmdResetQueryPool(cmd_, busy_pool_, 2 * slot_, 2);
        vkCmdWriteTimestamp2(cmd_, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, busy_pool_, 2 * slot_);
    }
    return cmd_;
}

VkCommandBuffer Renderer::upload_cmd() {
    cmd(); // ensure active slot is acquired and ready
    if (!upload_recording_) {
        upload_cmd_ = slots_[slot_].upload_cmd;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(upload_cmd_, &bi));
        upload_recording_ = true;
    }
    return upload_cmd_;
}

void Renderer::wait_value(uint64_t value) {
    uint64_t done = 0;
    VK_CHECK(vkGetSemaphoreCounterValue(ctx_.device, timeline_, &done));
    if (done >= value) return;
    const double begin = now_seconds();
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline_;
    wi.pValues = &value;
    const VkResult r = vkWaitSemaphores(ctx_.device, &wi, 10'000'000'000ull);
    if (r != VK_SUCCESS) fatal("Vulkan: the GPU did not finish a submission (%d)", static_cast<int>(r));
    wait_seconds_ += now_seconds() - begin;
    ++waits_;
}

uint64_t Renderer::submit(bool wait) {
    if (recording_) {
        end_rendering("submit");
        if (!copy_backs_.empty()) barrier(); // (stream-out draws end in a pass: end_rendering copied them back)
        copy_write_backs();
        vkCmdWriteTimestamp2(cmd_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, busy_pool_, 2 * slot_ + 1);
        VK_CHECK(vkEndCommandBuffer(cmd_));
        VkCommandBuffer bufs[2];
        uint32_t buf_count = 0;
        if (upload_recording_) {
            VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            b.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &b;
            vkCmdPipelineBarrier2(upload_cmd_, &dep);
            VK_CHECK(vkEndCommandBuffer(upload_cmd_));
            bufs[buf_count++] = upload_cmd_;
            upload_recording_ = false;
        }
        bufs[buf_count++] = cmd_;
        const uint64_t value = ++submitted_;
        ++frame_submits_;
        VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        ti.signalSemaphoreValueCount = 1;
        ti.pSignalSemaphoreValues = &value;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.pNext = &ti;
        si.commandBufferCount = buf_count;
        si.pCommandBuffers = bufs;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &timeline_;
        {
            std::lock_guard lock(queue_mutex_);
            VK_CHECK(vkQueueSubmit(ctx_.queue, 1, &si, VK_NULL_HANDLE));
        }
        slots_[slot_].value = value;
        slot_ = (slot_ + 1) % kSlots;
        for (uint32_t c = 0; c < UploadRing::kChunks; ++c) {
            if (chunks_touched_ & (1u << c)) chunk_value_[c] = value;
        }
        chunks_touched_ = 0;
        for (uint32_t c = 0; c < UploadRing::kChunks; ++c) {
            if (video_chunks_touched_ & (1u << c)) video_chunk_value_[c] = value;
        }
        video_chunks_touched_ = 0;
        recording_ = false;
        bound_pipeline_ = nullptr;
        last_reg_valid_[0] = last_reg_valid_[1] = false;
    }
    if (wait) wait_value(submitted_);
    return submitted_;
}

uint64_t Renderer::flush() { return submit(false); }

// From the command processor's retirement thread.
void Renderer::wait_for(uint64_t value) {
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline_;
    wi.pValues = &value;
    const VkResult r = vkWaitSemaphores(ctx_.device, &wi, 10'000'000'000ull);
    if (r != VK_SUCCESS) fatal("Vulkan: the GPU did not finish a submission (%d)", static_cast<int>(r));
}

void Renderer::sync() { submit(true); }

void Renderer::barrier(bool full) {
    static const bool tbdr_opt = [] {
        const char* e = std::getenv("NFS_TBDR_OPT");
        return e != nullptr && e[0] == '1';
    }();
    static const bool tbdr_barriers = std::getenv("NFS_TBDR_BARRIERS") != nullptr || tbdr_opt;
    ++barriers_;
    const bool need_full = full || !tbdr_barriers || stream_out_pending_ || !copy_backs_.empty();
    stream_out_pending_ = false;
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    if (need_full) {
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    } else {
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                          VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                          VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    }
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    // NFS probe: NFS_NO_BARRIER=1 drops the barrier (MEASUREMENT ONLY - may corrupt the picture): how much of the
    // Mac's GPU time do the ~490 barriers per frame cost under MoltenVK?
    static const bool no_barrier = std::getenv("NFS_NO_BARRIER") != nullptr;
    if (!no_barrier) vkCmdPipelineBarrier2(cmd(), &di);
    // Copies back recorded at the last barrier are done; stream-out output
    // written in video memory since goes back now.
    unsynced_.clear();
    if (!copy_backs_.empty()) copy_back();
}

uint8_t* Renderer::upload(VkDeviceSize size, VkDeviceSize alignment, VkDeviceSize& offset) {
    if (uint8_t* p = ring_.allocate(size, alignment, offset)) {
        chunks_touched_ |= 1u << ring_.chunk();
        return p;
    }
    // Bigger than a chunk (a capture or texture at a high render scale): a
    // run of consecutive chunks, once the GPU finished with all of them.
    if (size > ring_.chunk_size()) {
        const uint32_t count = static_cast<uint32_t>((size + ring_.chunk_size() - 1) / ring_.chunk_size());
        if (count > UploadRing::kChunks) {
            fatal("Vulkan: an upload of %llu bytes does not fit the upload ring", static_cast<unsigned long long>(size));
        }
        uint32_t first = ring_.next_chunk();
        if (first + count > UploadRing::kChunks) first = 0;
        bool touched = false;
        for (uint32_t c = first; c < first + count; ++c) touched |= (chunks_touched_ >> c) & 1;
        if (touched) submit(false);
        for (uint32_t c = first; c < first + count; ++c) {
            wait_value(chunk_value_[c]);
            chunks_touched_ |= 1u << c;
        }
        return ring_.take_span(first, count, size, offset);
    }
    // The next chunk, once the GPU finished with it (it rarely has not).
    const uint32_t next = ring_.next_chunk();
    if (chunks_touched_ & (1u << next)) submit(false); // the commands being recorded use it
    wait_value(chunk_value_[next]);
    ring_.advance();
    if (uint8_t* p = ring_.allocate(size, alignment, offset)) {
        chunks_touched_ |= 1u << ring_.chunk();
        return p;
    }
    fatal("Vulkan: an upload of %llu bytes does not fit an upload chunk", static_cast<unsigned long long>(size));
}

bool Renderer::end_rendering(const char* reason) {
    if (!rendering_) return false;
    static const int64_t trace_passes = [] {
        const char* e = std::getenv("NFS_TRACE_PASSES");
        if (e == nullptr || e[0] == '\0' || e[0] == '0') return int64_t{-1};
        const int64_t v = std::atoll(e);
        return v > 1 ? v : int64_t{1};
    }();
    const bool log_this = trace_passes > 0 && !replaying_ &&
                          (trace_passes == 1 ? (frame_number_ > 0 && (frame_number_ % 300) == 0)
                                             : (static_cast<int64_t>(frame_number_) == trace_passes));
    if (log_this) {
        std::fprintf(stderr, "pass #%03u f%llu %ux%u draws=%u c=[", pass_frame_seq_++,
                     static_cast<unsigned long long>(frame_number_), pass_width_, pass_height_, pass_draws_);
        bool first = true;
        uint32_t load_count = 0;
        for (uint32_t i = 0; i < 8; ++i) {
            if (!pass_colors_[i]) continue;
            const bool loaded = (pass_load_mask_ & (1u << i)) != 0;
            if (loaded) ++load_count;
            std::fprintf(stderr, "%s%08X(%c)", first ? "" : ",", pass_colors_[i]->address,
                         loaded ? 'L' : 'C');
            first = false;
        }
        if (pass_depth_) {
            if (pass_load_mask_ & (1u << 8)) ++load_count;
            if (pass_load_mask_ & (1u << 9)) ++load_count;
        }
        std::fprintf(stderr, "] d=%08X(%c/%c) end=%s\n", pass_depth_ ? pass_depth_->address : 0u,
                     (pass_load_mask_ & (1u << 8)) ? 'L' : 'C', (pass_load_mask_ & (1u << 9)) ? 'L' : 'C', reason);
        pass_summary_logged_ = true;
        pass_summary_draws_ += pass_draws_;
        pass_summary_loads_ += load_count;
        auto& sz = pass_summary_size_[{pass_width_, pass_height_}];
        ++sz.first;
        sz.second += pass_draws_;
        ++pass_summary_reason_[reason ? reason : "other"];
    }
    vkCmdEndRendering(cmd_);
    rendering_ = false;
    bound_pipeline_ = nullptr;
    pass_draws_ = 0;
    barrier(false);
    return true;
}

Image Renderer::create_image(VkFormat format, VkImageAspectFlags aspect, uint32_t width, uint32_t height,
                             uint32_t layers, uint32_t levels, VkImageUsageFlags usage, VkImageViewType view_type,
                             bool shared, bool export_metal) {
    Image img;
    img.format = format;
    img.aspect = aspect;
    img.width = std::max(width, 1u);
    img.height = std::max(height, 1u);
    img.layers = std::max(layers, 1u);
    img.levels = std::max(levels, 1u);
    img.view_type = view_type;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
#ifdef __APPLE__
    VkExportMetalObjectCreateInfoEXT export_tex{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT};
    if (export_metal && ctx_.metal_objects) {
        export_tex.exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_TEXTURE_BIT_EXT;
        ici.pNext = &export_tex;
    }
#endif
    ici.imageType = view_type == VK_IMAGE_VIEW_TYPE_3D ? VK_IMAGE_TYPE_3D
                    : (view_type == VK_IMAGE_VIEW_TYPE_1D || view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY) ? VK_IMAGE_TYPE_1D
                                                                                                           : VK_IMAGE_TYPE_2D;
    if (view_type == VK_IMAGE_VIEW_TYPE_CUBE || view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
        ici.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    }
    ici.format = format;
    ici.extent = {img.width, ici.imageType == VK_IMAGE_TYPE_1D ? 1 : img.height,
                  ici.imageType == VK_IMAGE_TYPE_3D ? img.layers : 1};
    ici.mipLevels = img.levels;
    ici.arrayLayers = ici.imageType == VK_IMAGE_TYPE_3D ? 1 : img.layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    const uint32_t families[2] = {ctx_.queue_family, ctx_.present_family};
    if (shared && ctx_.present_family != UINT32_MAX && ctx_.present_family != ctx_.queue_family) {
        ici.sharingMode = VK_SHARING_MODE_CONCURRENT;
        ici.queueFamilyIndexCount = 2;
        ici.pQueueFamilyIndices = families;
    }
    VK_CHECK(vkCreateImage(ctx_.device, &ici, nullptr, &img.image));
    img.memory = ctx_.allocate_image_memory(img.image);

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = img.image;
    vci.viewType = view_type;
    vci.format = format;
    vci.subresourceRange = {aspect, 0, img.levels, 0, ici.arrayLayers};
    VK_CHECK(vkCreateImageView(ctx_.device, &vci, nullptr, &img.view));

    // Every image lives in the general layout.
    end_rendering("create_image");
    VkImageMemoryBarrier2 ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    ib.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
    ib.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    ib.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = img.image;
    ib.subresourceRange = vci.subresourceRange;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &ib;
    vkCmdPipelineBarrier2(cmd(), &di);
    return img;
}

void Renderer::destroy_image(Image& img) {
    // Only for images no recorded command uses.
    if (img.view) vkDestroyImageView(ctx_.device, img.view, nullptr);
    if (img.image) vkDestroyImage(ctx_.device, img.image, nullptr);
    if (img.memory) vkFreeMemory(ctx_.device, img.memory, nullptr);
    img = Image{};
}

// ------------------------------------------------------------- scan-out

void Renderer::copy_to_scan_buffer(const gx2::ColorBuffer& buffer, uint32_t scan_target) {
    const int index = scan_target == gx2::kScanDrc ? 1 : 0;
    Target* t = color_target(buffer);
    if (t == nullptr) return;
    static const bool skip_drc = [] {
        const char* e = std::getenv("NFS_SKIP_DRC_RENDER");
        return e != nullptr && e[0] == '1';
    }();
    if (skip_drc && scan_target == gx2::kScanDrc) {
        if (drc_color_target_ != t) {
            drc_color_target_ = t;
            drc_target_sampled_ = false;
            std::fprintf(stderr, "nfs: NFS_SKIP_DRC_RENDER=1 skipping DRC target 0x%08X %ux%u\n", t->address,
                         t->pitch, t->height);
        }
        return;
    }
    const uint32_t width = std::min(scaled(buffer.surface.width, t->scale_x), t->image.width);
    const uint32_t height = std::min(scaled(buffer.surface.height, t->scale_y), t->image.height);
    Image& scan = scan_[index];
    if (scan.image == VK_NULL_HANDLE || scan.width != width || scan.height != height || scan.format != t->image.format) {
        if (scan.image != VK_NULL_HANDLE) {
            submit(true);
            destroy_image(scan);
        }
        scan = create_image(t->image.format, VK_IMAGE_ASPECT_COLOR_BIT, width, height, 1, 1,
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                VK_IMAGE_USAGE_SAMPLED_BIT,
                            VK_IMAGE_VIEW_TYPE_2D);
    }
    flush_pending_clear(t);
    static const bool tbdr_opt = [] {
        const char* e = std::getenv("NFS_TBDR_OPT");
        return e != nullptr && e[0] == '1';
    }();
    static const bool tbdr_barriers = std::getenv("NFS_TBDR_BARRIERS") != nullptr || tbdr_opt;
    if (!end_rendering("copy_to_scan") || !tbdr_barriers) barrier(false);
    VkImageCopy region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {width, height, 1};
    vkCmdCopyImage(cmd(), t->image.image, VK_IMAGE_LAYOUT_GENERAL, scan.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    barrier(false);
    scan_valid_[index] = true;
    profile_mark("copy to scan buffer", t->address, width, height);
    if (tracing()) {
        std::fprintf(stderr, "trace: copy to scan %u from 0x%08X fmt 0x%03X %ux%u\n", scan_target, t->address, t->format,
                     width, height);
    }
}

// --------------------------------------------------------- presentation

// Saves an 8-bit RGBA/BGRA image as a PNG (debugging); waits for the GPU.
void Renderer::save_image(const Image& img, const std::string& path, uint32_t layer) {
    const bool bgra = img.format == VK_FORMAT_B8G8R8A8_UNORM || img.format == VK_FORMAT_B8G8R8A8_SRGB;
    const bool rgba = img.format == VK_FORMAT_R8G8B8A8_UNORM || img.format == VK_FORMAT_R8G8B8A8_SRGB;
    const bool depth = img.format == VK_FORMAT_D32_SFLOAT || img.format == VK_FORMAT_D32_SFLOAT_S8_UINT;
    const bool a2b10 = img.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32; // NFS probe: 10-bit cube maps
    const bool r32f = img.format == VK_FORMAT_R32_SFLOAT, d16 = img.format == VK_FORMAT_D16_UNORM,
               r16 = img.format == VK_FORMAT_R16_UNORM || d16; // shadow maps
    if (!bgra && !rgba && !depth && !a2b10 && !r32f && !r16) return;
    const VkDeviceSize bytes = VkDeviceSize{img.width} * img.height * (r16 ? 2 : 4);
    VkDeviceSize offset = 0;
    upload(bytes, 16, offset);
    const uint8_t* data = ring_.mapped() + offset;
    end_rendering();
    barrier();
    VkBufferImageCopy region{};
    region.bufferOffset = offset;
    region.imageSubresource = {depth || d16 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, layer, 1};
    region.imageExtent = {img.width, img.height, 1};
    vkCmdCopyImageToBuffer(cmd(), img.image, VK_IMAGE_LAYOUT_GENERAL, ring_.buffer(), 1, &region);
    submit(true);
    std::vector<uint8_t> pixels(data, data + bytes);
    if (r16) { // NFS probe: widen to 4 bytes per pixel, high byte as grey
        std::vector<uint8_t> wide(size_t{img.width} * img.height * 4);
        for (size_t p = 0; p < size_t{img.width} * img.height; ++p) {
            uint16_t v; std::memcpy(&v, &pixels[p * 2], 2);
            wide[p * 4] = wide[p * 4 + 1] = wide[p * 4 + 2] = static_cast<uint8_t>(v >> 8);
        }
        pixels.swap(wide);
    }
    for (size_t i = 0; i < pixels.size(); i += 4) {
        if (r16) {
        } else if (depth || r32f) {
            float d;
            std::memcpy(&d, &pixels[i], 4);
            const uint8_t v = static_cast<uint8_t>(std::clamp(d, 0.0f, 1.0f) * 255.0f);
            pixels[i] = pixels[i + 1] = pixels[i + 2] = v;
        } else if (bgra) {
            std::swap(pixels[i], pixels[i + 2]);
        } else if (a2b10) {
            uint32_t v;
            std::memcpy(&v, &pixels[i], 4);
            pixels[i] = static_cast<uint8_t>((v & 0x3FF) >> 2);
            pixels[i + 1] = static_cast<uint8_t>(((v >> 10) & 0x3FF) >> 2);
            pixels[i + 2] = static_cast<uint8_t>(((v >> 20) & 0x3FF) >> 2);
        }
        pixels[i + 3] = 255;
    }
    write_png(path, pixels.data(), img.width, img.height);
}

// TTT2_CAPTURE=<directory>: every TTT2_CAPTURE_INTERVAL seconds (default
// 5) the TV and GamePad images are saved as PNG files, from
// TTT2_CAPTURE_START seconds on (default 0); TTT2_CAPTURE_TV_ONLY=1 saves
// the TV image alone (no GamePad image, no extra frames). The render
// targets of a traced frame (TTT2_TRACE_FRAME/AT) are saved there too.
void Renderer::capture() {
    static const char* dir = [] {
        const char* d = std::getenv("TTT2_CAPTURE");
        return (d != nullptr && *d != '\0') ? d : nullptr;
    }();
    static const double interval = [] {
        const char* v = std::getenv("TTT2_CAPTURE_INTERVAL");
        return v ? std::atof(v) : 5.0;
    }();
    static double last = now_seconds();
    static const double start = [] {
        const char* v = std::getenv("TTT2_CAPTURE_START");
        return now_seconds() + (v ? std::atof(v) : 0.0);
    }();
    static const bool tv_only = std::getenv("TTT2_CAPTURE_TV_ONLY") != nullptr;
    static uint32_t index = 0;
    if (dir != nullptr && tracing()) {
        for (const auto& t : targets_) {
            char name[96];
            std::snprintf(name, sizeof(name), "/frame%llu_%s_%08X_%03X_%ux%u.png",
                          static_cast<unsigned long long>(frame_number_), t->depth ? "depth" : "color", t->address,
                          t->format, t->pitch, t->height);
            save_image(t->image, std::string(dir) + name);
        }
    }
    if (dir == nullptr || now_seconds() < start || now_seconds() - last < interval) return;
    last = now_seconds();
    for (int s = 0; s < 2; ++s) {
        if (!scan_valid_[s] || (tv_only && s == 1)) continue;
        char name[64];
        std::snprintf(name, sizeof(name), "/%s_%04u.png", s == 0 ? "tv" : "drc", index);
        save_image(scan_[s], std::string(dir) + name);
    }
    captured_frame_ = tv_only ? -1 : static_cast<int64_t>(frame_number_);
    captured_index_ = index;
    if (const overlay::State s = overlay::current(); scan_valid_[0] && (s.quads || s.scene || s.hud_quads || s.pointer_quads))
        overlay_capture_ = index;
    ++index;
    // TTT2_CAPTURE_SEQUENCE=<frames>: also every image shown for the next
    // frames, in the order shown, as seq_<index>_<frame>_<n>.png (the real
    // image is the last n of its frame).
    static const uint32_t sequence = [] {
        const char* v = std::getenv("TTT2_CAPTURE_SEQUENCE");
        return v ? static_cast<uint32_t>(std::atoi(v)) : 0u;
    }();
    if (sequence_left_ == 0 && sequence > 0) {
        sequence_left_ = sequence;
        sequence_frame_ = 0;
        sequence_index_ = captured_index_;
    }
}

void Renderer::save_sequence_image(uint32_t n) {
    char name[64];
    std::snprintf(name, sizeof(name), "/seq_%04u_%03u_%u.png", sequence_index_, sequence_frame_, n);
    save_image(scan_[0], std::string(std::getenv("TTT2_CAPTURE")) + name);
    std::fprintf(stderr, "seqimg %s f%llu%c", name, static_cast<unsigned long long>(frame_number_), 10);
}

// ------------------------------------------------------------ profiling

void Renderer::profile_mark(const char* what, uint32_t a, uint32_t b, uint32_t c) {
    if (!profiling_ || profile_marks_.size() >= 8191) return;
    vkCmdWriteTimestamp2(cmd(), VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, profile_pool_,
                         static_cast<uint32_t>(profile_marks_.size()));
    profile_marks_.push_back({what, a, b, c});
}

void Renderer::profile_report() {
    const uint32_t n = static_cast<uint32_t>(profile_marks_.size());
    std::vector<uint64_t> ts(n);
    if (n < 2 || vkGetQueryPoolResults(ctx_.device, profile_pool_, 0, n, n * 8, ts.data(), 8,
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
        return;
    }
    const double ns = ctx_.properties.limits.timestampPeriod;
    struct Item {
        double ms;
        uint32_t index;
    };
    std::vector<Item> items;
    std::map<std::string, std::pair<double, uint32_t>> by_kind;
    double total = 0;
    for (uint32_t i = 1; i < n; ++i) {
        // Marks in different submissions are not comparable when the GPU idled between them.
        const double ms = ts[i] >= ts[i - 1] ? (ts[i] - ts[i - 1]) * ns / 1e6 : 0.0;
        items.push_back({ms, i});
        auto& k = by_kind[profile_marks_[i].what];
        k.first += ms;
        k.second += 1;
        total += ms;
    }
    std::fprintf(stderr, "profile: frame %llu, %u operations, %.2f ms of GPU time\n",
                 static_cast<unsigned long long>(frame_number_), n - 1, total);
    for (const auto& [what, v] : by_kind) {
        std::fprintf(stderr, "profile:   %-28s %5u x  %7.3f ms\n", what.c_str(), v.second, v.first);
    }
    std::sort(items.begin(), items.end(), [](const Item& x, const Item& y) { return x.ms > y.ms; });
    for (size_t i = 0; i < std::min<size_t>(items.size(), 40); ++i) {
        const ProfileMark& m = profile_marks_[items[i].index];
        std::fprintf(stderr, "profile:   #%-4u %7.3f ms  %s 0x%08X 0x%08X 0x%08X\n", items[i].index, items[i].ms, m.what,
                     m.a, m.b, m.c);
    }
}

void Renderer::swap() {
    const auto swapped = std::chrono::steady_clock::now();
    frame_seconds_ = last_swap_ == decltype(last_swap_){} ? 0.0 : std::chrono::duration<double>(swapped - last_swap_).count();
    last_swap_ = swapped;
    frame_idle_seconds_ = take_idle_seconds();
    idle_seconds_ += frame_idle_seconds_;
    copy_write_backs(); // the frame's, before its replays render into the same targets
    if (shadow_check_) check_shadows();
    capture();
    show_frame();
    if (profiling_) {
        submit(true);
        profile_report();
        profiling_ = false;
    }
    static const double profile_at = [] {
        const char* v = std::getenv("TTT2_PROFILE_AT");
        return v ? std::atof(v) : -1.0;
    }();
    static const double profile_start = now_seconds();
    if (profile_at >= 0 && profile_frame_ == UINT64_MAX && now_seconds() - profile_start >= profile_at) {
        profile_frame_ = frame_number_ + 1;
        if (profile_pool_ == VK_NULL_HANDLE) {
            VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qci.queryCount = 8192;
            VK_CHECK(vkCreateQueryPool(ctx_.device, &qci, nullptr, &profile_pool_));
        }
        vkCmdResetQueryPool(cmd(), profile_pool_, 0, 8192);
        profile_marks_.clear();
        profiling_ = true;
        profile_mark("start");
    }
    if (tracing()) std::fprintf(stderr, "trace: swap (end of frame %llu)\n", static_cast<unsigned long long>(frame_number_));
    // TTT2_TRACE_AT=seconds: trace the first frame after that time.
    static const double trace_at = [] {
        const char* v = std::getenv("TTT2_TRACE_AT");
        return v ? std::atof(v) : -1.0;
    }();
    static const double started = now_seconds();
    if (trace_at >= 0 && trace_frame_ == UINT64_MAX && now_seconds() - started >= trace_at) {
        trace_frame_ = frame_number_ + 1;
    }
    if (trace_shaders_) trace_shader_frame();
    frame_late_pipelines_ = 0;
    update_shadows();
    evict_unused();
    look_vertices_.clear();
    ps_cost_frame();
    if (pass_summary_logged_) {
        std::fprintf(stderr, "pass-summary f%llu: %u passes, %u draws, %u submits, %u LOAD_OP_LOAD attachments\n",
                     static_cast<unsigned long long>(frame_number_), pass_frame_seq_, pass_summary_draws_,
                     frame_submits_, pass_summary_loads_);
        for (const auto& [sz, pd] : pass_summary_size_) {
            std::fprintf(stderr, "pass-summary   %ux%u: %u passes, %u draws\n", sz.first, sz.second, pd.first, pd.second);
        }
        for (const auto& [why, cnt] : pass_summary_reason_) {
            std::fprintf(stderr, "pass-summary   end=%s: %u\n", why.c_str(), cnt);
        }
        pass_summary_logged_ = false;
        pass_summary_draws_ = 0;
        pass_summary_loads_ = 0;
        pass_summary_size_.clear();
        pass_summary_reason_.clear();
    }
    frame_submits_ = 0;
    ++frame_number_;
    pass_frame_seq_ = 0;
    ++frames_;
    const double t = now_seconds();
    if (t - window_start_ >= 10.0) {
        save_pipeline_cache(true);
        std::fprintf(stderr, "ttt2: gpu: %.1f frames/s, %.0f draws per frame (%.0f skipped), %zu targets, %zu textures, "
                             "%zu shaders, %zu pipelines (%llu targets, %llu textures evicted); %.1f GPU waits, %.1f ms waiting (%.1f ms GPU busy) per frame; %llu/%llu extra frames blended (%llu skipped: GPU behind, %llu: command processor busy), %.1f MB recorded; replay %.1f ms (matching %.1f); command processor busy %.0f%%\n",
                     frames_ / (t - window_start_), double(draws_) / std::max<uint64_t>(frames_, 1),
                     double(skipped_draws_) / std::max<uint64_t>(frames_, 1), targets_.size(), textures_.size(),
                     modules_.size(), pipelines_.size(), static_cast<unsigned long long>(evicted_targets_),
                     static_cast<unsigned long long>(evicted_textures_), double(waits_) / std::max<uint64_t>(frames_, 1),
                     wait_seconds_ * 1000.0 / std::max<uint64_t>(frames_, 1), busy_seconds_ * 1000.0 / std::max<uint64_t>(frames_, 1),
                     static_cast<unsigned long long>(blended_replays_),
                     static_cast<unsigned long long>(replays_), static_cast<unsigned long long>(skipped_replays_),
                     static_cast<unsigned long long>(busy_skipped_replays_),
                     frame_records_[current_record_ ^ 1].used / 1e6,
                     replay_seconds_ * 1000.0 / std::max<uint64_t>(frames_, 1), match_seconds_ * 1000.0 / std::max<uint64_t>(frames_, 1),
                     100.0 * std::max(0.0, 1.0 - idle_seconds_ / (t - window_start_)));
        std::fprintf(stderr, "ttt2: gpu: %.1f render passes, %.1f barriers per frame%c",
                     double(passes_) / std::max<uint64_t>(frames_, 1), double(barriers_) / std::max<uint64_t>(frames_, 1), 10);
        passes_ = barriers_ = 0;
        // (CPU-bound or GPU-bound: the threads' CPU over the same time)
        std::fprintf(stderr, "ttt2: cpu: %s\n", thread_cpu_report().c_str());
        if (shadows_on_) print_shadow_statistics(frames_);
        if (!swap_delays_.empty()) {
            std::sort(swap_delays_.begin(), swap_delays_.end());
            const auto pct = [&](size_t p) { return swap_delays_[std::min(swap_delays_.size() - 1, swap_delays_.size() * p / 100)]; };
            static const bool trace = std::getenv("TTT2_TRACE_PACING") != nullptr;
            if (trace) {
                std::fprintf(stderr, "pacing: swap after its vblank 50%% %.1f, 90%% %.1f, 99%% %.1f, max %.1f ms\n", pct(50),
                             pct(90), pct(99), swap_delays_.back());
            }
            swap_delays_.clear();
        }
        replay_seconds_ = match_seconds_ = 0;
        replays_ = blended_replays_ = skipped_replays_ = busy_skipped_replays_ = 0;
        evicted_targets_ = evicted_textures_ = 0;
        window_start_ = t;
        frames_ = draws_ = skipped_draws_ = waits_ = 0;
        wait_seconds_ = busy_seconds_ = idle_seconds_ = 0;
    }
}

} // namespace vk
} // namespace cafe::gpu
