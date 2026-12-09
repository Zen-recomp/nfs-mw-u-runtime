// h264.rpl for the NFS MW U probe (written for this port; API shape documented by decaf-emu's HLE).
// NFS's movies (UI/MOVIES/*.VP6) are raw Annex-B H.264. This version parses the real stream for the
// picture size and access-unit boundaries, and hands every frame to the game's output callback as a
// blank (black NV12) picture, so movies run their length and the game moves on. Real decoding
// (openh264 / Media Foundation / VideoToolbox) can replace fill_black() later.
// NFS_TRACE_H264=1: every 30th frame; =2: every call with arguments and result.
#include "cafe/export.h"
#include "cafe/runtime.h"
#include "cafe/sysmem.h"
#include "gpu/gpu.h"

extern "C" {
#include "h264bsd_decoder.h"
}

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

using namespace cafe;

namespace {

constexpr uint32_t kOk = 0;
constexpr uint32_t kGenericError = 0x1000000;
constexpr uint32_t kInvalidParameter = 0x1010000;

uint8_t* gp(uint32_t a) { return guest_pointer(a); }
void w32(uint32_t a, uint32_t v) { *reinterpret_cast<uint32_t*>(gp(a)) = __builtin_bswap32(v); }
void w64(uint32_t a, uint64_t v) { *reinterpret_cast<uint64_t*>(gp(a)) = __builtin_bswap64(v); }

int trace_level() {
    static const int level = [] { const char* t = std::getenv("NFS_TRACE_H264"); return t ? std::atoi(t) : 0; }();
    return level;
}

// Logs a call: name, its first five arguments, its result.
struct CallTrace {
    PPCContext& ctx;
    const char* name;
    uint32_t a[5];
    CallTrace(PPCContext& c, const char* n) : ctx(c), name(n), a{c.r[3], c.r[4], c.r[5], c.r[6], c.r[7]} {}
    ~CallTrace() {
        if (trace_level() >= 2) {
            std::fprintf(stderr, "h264 %s(%08X %08X %08X %08X %08X) -> %08X", name, a[0], a[1], a[2], a[3], a[4],
                         ctx.r[3]);
            std::fputc('\n', stderr);
        }
    }
};
#define TRACE_CALL(name) CallTrace trace_call_{ctx, name}

struct Decoder {
    uint32_t output_fn = 0;
    uint32_t user_memory = 0;
    uint32_t bitstream = 0, bitstream_length = 0;
    double timestamp = 0;
    int width = 0, height = 0;
    uint32_t result = 0, result_list = 0, output = 0; // guest scratch for the callback
    uint64_t frames = 0;
    uint64_t decoded_frames = 0, last_ret = 0;
    storage_t* bsd = nullptr; // h264bsd (Apache 2.0, Baseline profile: all NFS movies are Baseline)
};
std::mutex g_lock;
std::map<uint32_t, Decoder> g_decoders;

Decoder* decoder(uint32_t memory) {
    std::lock_guard<std::mutex> l(g_lock);
    auto it = g_decoders.find(memory);
    return it == g_decoders.end() ? nullptr : &it->second;
}

// --- Annex-B helpers ------------------------------------------------------------------------------
// Offset of the next start code (00 00 01) at or after `from`, or -1.
int64_t next_start(const uint8_t* b, int64_t len, int64_t from) {
    for (int64_t i = from; i + 3 < len; ++i) {
        if (b[i] == 0 && b[i + 1] == 0 && b[i + 2] == 1) return i;
    }
    return -1;
}

// Exp-Golomb reader over an RBSP (emulation-prevention bytes removed).
struct Bits {
    std::vector<uint8_t> d;
    size_t pos = 0;
    Bits(const uint8_t* p, size_t n) {
        size_t zeros = 0;
        for (size_t i = 0; i < n; ++i) {
            if (zeros >= 2 && p[i] == 3) { zeros = 0; continue; }
            zeros = p[i] == 0 ? zeros + 1 : 0;
            d.push_back(p[i]);
        }
    }
    uint32_t u1() {
        if (pos / 8 >= d.size()) return 0;
        const uint32_t v = (d[pos / 8] >> (7 - pos % 8)) & 1;
        ++pos;
        return v;
    }
    uint32_t u(int n) { uint32_t v = 0; while (n--) v = (v << 1) | u1(); return v; }
    uint32_t ue() {
        int z = 0;
        while (u1() == 0 && z < 32) ++z;
        return (z ? (1u << z) - 1 + u(z) : 0);
    }
    int32_t se() { const uint32_t k = ue(); return (k & 1) ? int32_t((k + 1) / 2) : -int32_t(k / 2); }
};

// Picture size from an SPS NAL (payload after the 1-byte NAL header).
bool parse_sps(const uint8_t* p, size_t n, int& width, int& height) {
    Bits b(p, std::min<size_t>(n, 256));
    const uint32_t profile = b.u(8);
    b.u(8); // constraint flags
    b.u(8); // level
    b.ue(); // seq_parameter_set_id
    if (profile == 100 || profile == 110 || profile == 122 || profile == 244 || profile == 44 ||
        profile == 83 || profile == 86 || profile == 118 || profile == 128) {
        if (b.ue() == 3) b.u1(); // chroma_format_idc, separate_colour_plane_flag
        b.ue(); b.ue(); b.u1();   // bit depths, qpprime_y_zero_transform_bypass
        if (b.u1()) return false; // scaling matrices: not expected in these streams
    }
    b.ue(); // log2_max_frame_num_minus4
    const uint32_t poc_type = b.ue();
    if (poc_type == 0) {
        b.ue();
    } else if (poc_type == 1) {
        b.u1(); b.se(); b.se();
        for (uint32_t i = b.ue(); i; --i) b.se();
    }
    b.ue(); // max_num_ref_frames
    b.u1(); // gaps_in_frame_num_value_allowed_flag
    const uint32_t w_mbs = b.ue() + 1, h_units = b.ue() + 1;
    const uint32_t frame_mbs_only = b.u1();
    width = int(w_mbs * 16);
    height = int((2 - frame_mbs_only) * h_units * 16);
    return width > 0 && height > 0;
}

// Size of the access unit starting at `offset`: up to the next slice that starts a picture
// (first_mb_in_slice == 0), or the next SPS/PPS/AUD once a slice was seen (SEI does not end one, as on
// the console). -1 when the buffered data holds no end yet: the caller then supplies more.
int64_t access_unit_length(const uint8_t* b, int64_t len, int64_t offset) {
    bool slice_seen = false;
    int64_t i = next_start(b, len, offset);
    while (i >= 0) {
        const int64_t nal = i + 3;
        if (nal >= len) break;
        const int type = b[nal] & 0x1F;
        if (type == 1 || type == 5) {
            Bits bits(b + nal + 1, size_t(std::min<int64_t>(16, len - nal - 1)));
            const uint32_t first_mb = bits.ue();
            if (slice_seen && first_mb == 0) break;
            slice_seen = true;
        } else if (slice_seen && type >= 7) {
            break;
        }
        i = next_start(b, len, nal + 1);
    }
    if (i < 0) return -1;
    if (i > offset && b[i - 1] == 0) --i; // a 4-byte start code belongs to the next unit
    return i - offset;
}

void fill_black(uint32_t frame, int width, int height) {
    if (!frame || width <= 0 || height <= 0) return;
    const uint32_t pitch = (uint32_t(width) + 255) & ~255u;
    std::memset(gp(frame), 0x10, size_t(pitch) * height);                       // Y: video black
    std::memset(gp(frame + pitch * height), 0x80, size_t(pitch) * height / 2);   // UV: neutral
}

} // namespace

// H264DECMemoryRequirement(profile, level, maxWidth, maxHeight, u32* out)
CAFE_EXPORT_RAW(h264, H264DECMemoryRequirement) {
    TRACE_CALL("MemoryRequirement");
    if (!ctx.r[7]) { ctx.r[3] = kInvalidParameter; return; }
    w32(ctx.r[7], 0x480000u + 0x2200000u + 1023u); // generous: base + level 4.2 worth
    ctx.r[3] = kOk;
}
// H264DECInitParam(memorySize, memory)
CAFE_EXPORT_RAW(h264, H264DECInitParam) {
    TRACE_CALL("InitParam");
    const uint32_t memory = ctx.r[4];
    if (!memory) { ctx.r[3] = kInvalidParameter; return; }
    std::lock_guard<std::mutex> l(g_lock);
    Decoder& d = g_decoders[memory];
    if (d.bsd) { h264bsdShutdown(d.bsd); h264bsdFree(d.bsd); }
    d = Decoder{};
    d.bsd = h264bsdAlloc();
    if (d.bsd && h264bsdInit(d.bsd, 1) != H264BSD_RDY) { h264bsdFree(d.bsd); d.bsd = nullptr; }
    d.result = system_alloc(0x80, 16);
    d.result_list = system_alloc(5 * 4, 16);
    d.output = system_alloc(0x10, 16);
    ctx.r[3] = kOk;
}
CAFE_EXPORT_RAW(h264, H264DECSetParam_FPTR_OUTPUT) {
    TRACE_CALL("SetParam_FPTR_OUTPUT");
    Decoder* d = decoder(ctx.r[3]);
    if (d) d->output_fn = ctx.r[4];
    ctx.r[3] = d ? kOk : kInvalidParameter;
}
CAFE_EXPORT_RAW(h264, H264DECSetParam_OUTPUT_PER_FRAME) {
    TRACE_CALL("SetParam_OUTPUT_PER_FRAME");
    ctx.r[3] = decoder(ctx.r[3]) ? kOk : kInvalidParameter;
}
CAFE_EXPORT_RAW(h264, H264DECSetParam_USER_MEMORY) {
    TRACE_CALL("SetParam_USER_MEMORY");
    Decoder* d = decoder(ctx.r[3]);
    if (d) d->user_memory = ctx.r[4];
    ctx.r[3] = d ? kOk : kInvalidParameter;
}
CAFE_EXPORT_RAW(h264, H264DECOpen) { TRACE_CALL("Open"); ctx.r[3] = decoder(ctx.r[3]) ? kOk : kInvalidParameter; }
CAFE_EXPORT_RAW(h264, H264DECBegin) { TRACE_CALL("Begin"); ctx.r[3] = decoder(ctx.r[3]) ? kOk : kInvalidParameter; }
CAFE_EXPORT_RAW(h264, H264DECFlush) { TRACE_CALL("Flush"); ctx.r[3] = kOk; }
CAFE_EXPORT_RAW(h264, H264DECEnd) { TRACE_CALL("End"); ctx.r[3] = kOk; }
CAFE_EXPORT_RAW(h264, H264DECClose) { TRACE_CALL("Close"); ctx.r[3] = kOk; }

// H264DECFindDecstartpoint(buffer, length, s32* outOffset): first SPS.
CAFE_EXPORT_RAW(h264, H264DECFindDecstartpoint) {
    TRACE_CALL("FindDecstartpoint");
    const uint32_t buf = ctx.r[3], out = ctx.r[5];
    const int64_t len = int32_t(ctx.r[4]);
    if (!buf || len < 4 || !out) { ctx.r[3] = kInvalidParameter; return; }
    const uint8_t* b = gp(buf);
    for (int64_t i = next_start(b, len, 0); i >= 0; i = next_start(b, len, i + 3)) {
        if (i + 3 < len && (b[i + 3] & 0x1F) == 7) {
            w32(out, uint32_t(i > 0 ? i - 1 : 0));
            ctx.r[3] = kOk;
            return;
        }
    }
    ctx.r[3] = kGenericError;
}
// H264DECGetImageSize(buffer, length, offset, s32* outWidth, s32* outHeight)
CAFE_EXPORT_RAW(h264, H264DECGetImageSize) {
    TRACE_CALL("GetImageSize");
    const uint32_t buf = ctx.r[3], ow = ctx.r[6], oh = ctx.r[7];
    const int64_t len = int32_t(ctx.r[4]), offset = int32_t(ctx.r[5]);
    if (!buf || len < 4 || offset < 0 || offset >= len || !ow || !oh) { ctx.r[3] = kInvalidParameter; return; }
    const uint8_t* b = gp(buf);
    for (int64_t i = next_start(b, len, offset); i >= 0; i = next_start(b, len, i + 3)) {
        if (i + 4 < len && (b[i + 3] & 0x1F) == 7) {
            int w = 0, h = 0;
            if (parse_sps(b + i + 4, size_t(len - i - 4), w, h)) {
                w32(ow, uint32_t(w));
                w32(oh, uint32_t(h));
                ctx.r[3] = kOk;
                return;
            }
        }
    }
    ctx.r[3] = kGenericError;
}
// H264DECCheckDecunitLength(memory, buffer, length, offset, s32* outLength)
CAFE_EXPORT_RAW(h264, H264DECCheckDecunitLength) {
    TRACE_CALL("CheckDecunitLength");
    const uint32_t buf = ctx.r[4], out = ctx.r[7];
    const int64_t len = int32_t(ctx.r[5]), offset = int32_t(ctx.r[6]);
    if (!buf || !out || len < 4 || offset < 0 || offset >= len) { ctx.r[3] = kInvalidParameter; return; }
    const int64_t n = access_unit_length(gp(buf), len, offset);
    if (n <= 0) { ctx.r[3] = kGenericError; return; }
    w32(out, uint32_t(n));
    ctx.r[3] = kOk;
}
// H264DECSetBitstream(memory, buffer, length, double timestamp)  (timestamp in f1)
CAFE_EXPORT_RAW(h264, H264DECSetBitstream) {
    TRACE_CALL("SetBitstream");
    Decoder* d = decoder(ctx.r[3]);
    if (!d || !ctx.r[4] || ctx.r[5] < 4) { ctx.r[3] = kInvalidParameter; return; }
    d->bitstream = ctx.r[4];
    d->bitstream_length = ctx.r[5];
    d->timestamp = ctx.f[1].ps0;
    ctx.r[3] = kOk;
}
// H264DECExecute(memory, frameBuffer): one access unit in, one picture out through the callback.
CAFE_EXPORT_RAW(h264, H264DECExecute) {
    TRACE_CALL("Execute");
    const uint32_t memory = ctx.r[3], frame = ctx.r[4];
    Decoder* d = decoder(memory);
    if (!d || !frame) { ctx.r[3] = kInvalidParameter; return; }
    if (!d->bitstream_length) { ctx.r[3] = kGenericError; return; }
    const uint8_t* b = gp(d->bitstream);
    for (int64_t i = next_start(b, d->bitstream_length, 0); i >= 0; i = next_start(b, d->bitstream_length, i + 3)) {
        if (i + 4 < int64_t(d->bitstream_length) && (b[i + 3] & 0x1F) == 7) {
            parse_sps(b + i + 4, d->bitstream_length - size_t(i) - 4, d->width, d->height);
            break;
        }
    }
    bool decoded = false;
    if (d->bsd) {
        uint8_t* p = gp(d->bitstream);
        uint32_t left = d->bitstream_length;
        int header_retries = 0;
        while (left > 0) {
            uint32_t read = 0;
            const uint32_t ret = h264bsdDecode(d->bsd, p, left, 0, &read);
            d->last_ret = ret;
            if (read == 0 && ret == H264BSD_HDRS_RDY && ++header_retries < 4) continue; // parameter sets activated: same data again
            if (read == 0 || read > left) break;
            p += read;
            left -= read;
            if (ret == H264BSD_PIC_RDY) {
                uint32_t id = 0, idr = 0, errs = 0;
                if (const uint8_t* yuv = h264bsdNextOutputPicture(d->bsd, &id, &idr, &errs)) {
                    const uint32_t w = h264bsdPicWidth(d->bsd) * 16, h = h264bsdPicHeight(d->bsd) * 16;
                    const uint32_t pitch = (uint32_t(d->width) + 255) & ~255u;
                    if (w && h && int(w) <= ((d->width + 15) & ~15) && int(h) <= ((d->height + 15) & ~15)) {
                        const uint32_t rows = std::min<uint32_t>(h, uint32_t(d->height));
                        const uint32_t cols = std::min<uint32_t>(w, uint32_t(d->width));
                        uint8_t* dst = gp(frame);
                        for (uint32_t y = 0; y < rows; ++y) std::memcpy(dst + y * pitch, yuv + y * w, cols);
                        const uint8_t* u = yuv + w * h;
                        const uint8_t* v = u + (w / 2) * (h / 2);
                        uint8_t* uv = dst + pitch * uint32_t(d->height);
                        for (uint32_t y = 0; y < rows / 2; ++y) {
                            uint8_t* line = uv + y * pitch;
                            for (uint32_t x = 0; x < cols / 2; ++x) {
                                line[2 * x] = u[y * (w / 2) + x];
                                line[2 * x + 1] = v[y * (w / 2) + x];
                            }
                        }
                        decoded = true;
                    }
                }
            }
        }
    }
    d->bitstream_length = 0;
    if (decoded) ++d->decoded_frames;
    if (!decoded) fill_black(frame, d->width, d->height);
    if (frame && d->width > 0 && d->height > 0) {
        const uint32_t pitch = (uint32_t(d->width) + 255) & ~255u;
        gpu::textures_dirty(frame, pitch * uint32_t(d->height) * 3 / 2);
    }
    ++d->frames;
    if (trace_level() == 1 && (d->frames % 30) == 1) {
        std::fprintf(stderr, "h264: %08X frame %llu decoded %llu last %llu ts %.3f %dx%d", memory, (unsigned long long)d->frames, (unsigned long long)d->decoded_frames, (unsigned long long)d->last_ret,
                     d->timestamp, d->width, d->height);
        std::fputc('\n', stderr);
    }
    if (d->output_fn) {
        const uint32_t pitch = (uint32_t(d->width) + 255) & ~255u;
        std::memset(gp(d->result), 0, 0x78);
        w32(d->result + 0x00, 100); // status: picture decoded
        uint64_t ts;
        std::memcpy(&ts, &d->timestamp, 8);
        w64(d->result + 0x08, ts);
        w32(d->result + 0x10, uint32_t(d->width));
        w32(d->result + 0x14, uint32_t(d->height));
        w32(d->result + 0x18, pitch);
        w32(d->result + 0x44, frame);
        w32(d->result_list, d->result);
        w32(d->output + 0x00, 1);
        w32(d->output + 0x04, d->result_list);
        w32(d->output + 0x08, d->user_memory);
        call_guest(ctx, d->output_fn, {d->output});
    }
    ctx.r[3] = 0x80 | 100;
}
