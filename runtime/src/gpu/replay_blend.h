// Constant blending for replayed frames (NFS_REPLAY60=2, gpu/metal/renderer.mm).
// The same rules as the Vulkan renderer's frame interpolation (gpu/vulkan/interpolate.cpp,
// whose copies stay there untouched): a word moves linearly between the previous frame's
// value and this frame's when both read as ordinary floats, else it takes this frame's.
#pragma once

#include <bit>
#include <bitset>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>

namespace cafe::gpu::replay {

// A float worth blending: zero, or a normal number of moderate magnitude.
inline bool ordinary(uint32_t bits) {
    const uint32_t exponent = (bits >> 23) & 0xFF;
    return (bits & 0x7FFFFFFF) == 0 || (exponent >= 0x60 && exponent <= 0x9F);
}

// Whether a block's words read as floats more often byte-swapped (Wii U data is big-endian).
inline bool big_endian(const uint8_t* data, uint32_t size) {
    int le = 0, be = 0;
    for (uint32_t i = 0; i + 4 <= size && i < 4096; i += 4) {
        uint32_t w;
        std::memcpy(&w, data + i, 4);
        le += ordinary(w) && w != 0;
        be += ordinary(__builtin_bswap32(w)) && w != 0;
    }
    return be > le;
}

// Whole numbers (up to 4096) or 64ths (up to 64): indices and flipbook cells kept as floats step, not move.
inline bool on_grid(float x) {
    const float a = std::fabs(x);
    if (a <= 4096.0f && x == std::trunc(x)) return true;
    return a <= 64.0f && x * 64.0f == std::trunc(x * 64.0f);
}

inline void blend(uint8_t* out, const uint8_t* previous, const uint8_t* current, uint32_t size, float t, bool swapped) {
    for (uint32_t i = 0; i + 4 <= size; i += 4) {
        uint32_t a, b;
        std::memcpy(&a, previous + i, 4);
        std::memcpy(&b, current + i, 4);
        uint32_t v = b;
        if (a != b) {
            const uint32_t fa = swapped ? __builtin_bswap32(a) : a, fb = swapped ? __builtin_bswap32(b) : b;
            float x, y;
            std::memcpy(&x, &fa, 4);
            std::memcpy(&y, &fb, 4);
            if (ordinary(fa) && ordinary(fb) && !(on_grid(x) && on_grid(y))) {
                const float r = x + (y - x) * t;
                uint32_t fr;
                std::memcpy(&fr, &r, 4);
                v = swapped ? __builtin_bswap32(fr) : fr;
            }
        }
        std::memcpy(out + i, &v, 4);
    }
    if (size % 4) std::memcpy(out + size / 4 * 4, current + size / 4 * 4, size % 4);
}

// A changed coefficient rejected by the legacy numeric rules holds the whole draw at its
// current pose. The caller binds out only on success, so partial matrices never escape.
inline bool blend_position(uint8_t* out, const uint8_t* previous, const uint8_t* current, uint32_t size,
                           const std::bitset<256>& rows) {
    if (size % 16 || size > 4096 || (rows >> (size / 16)).any()) return false;
    std::memcpy(out, current, size);
    bool moved = false;
    for (uint32_t row = 0; row < size / 16; ++row) {
        if (!rows[row]) continue;
        const uint32_t offset = row * 16;
        for (uint32_t i = offset; i < offset + 16; i += 4) {
            uint32_t a, b;
            std::memcpy(&a, previous + i, 4);
            std::memcpy(&b, current + i, 4);
            if (!ordinary(a) || !ordinary(b)) return false;
            const float x = std::bit_cast<float>(a), y = std::bit_cast<float>(b);
            if (x != y && on_grid(x) && on_grid(y)) return false;
        }
        blend(out + offset, previous + offset, current + offset, 16, 0.5f, false);
        moved |= std::memcmp(out + offset, current + offset, 16) != 0;
    }
    return moved;
}

// Broader export-filter policy uses the ordinary per-word blend on permitted VS rows.
// A position row (host-order vec4 x y z w) that changes too much to blend halfway: the xyz part turns more than
// max_deg or changes length by more than 20% (a spinning wheel: a component-wise midpoint squashes it), or the w part
// jumps more than 50% of its size plus 4x the row's length (two different objects). Halfway is then wrong; hold.
inline bool row_blendable(const uint8_t* a, const uint8_t* b, float cos_max) {
    float x[4], y[4];
    std::memcpy(x, a, 16);
    std::memcpy(y, b, 16);
    for (int k = 0; k < 4; ++k) if (!std::isfinite(x[k]) || !std::isfinite(y[k])) return false;
    const float la = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    const float lb = std::sqrt(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]);
    if (la > 1e-6f && lb > 1e-6f) {
        if (lb > la * 1.2f || la > lb * 1.2f) return false;
        if ((x[0] * y[0] + x[1] * y[1] + x[2] * y[2]) / (la * lb) < cos_max) return false;
    } else if (la > 1e-6f || lb > 1e-6f) {
        return false;
    }
    const float jump = std::fabs(x[3] - y[3]);
    return jump <= 0.5f * std::max(std::fabs(x[3]), std::fabs(y[3])) + 4.0f * std::max(la, lb);
}
inline float row_cos_max() {
    static const float c = [] {
        const char* e = std::getenv("NFS_REPLAY60_MAXDEG"); // (diagnosis: 180 = no rotation limit)
        const float deg = e ? static_cast<float>(std::atof(e)) : 25.0f;
        return std::cos(std::min(180.0f, std::max(0.0f, deg)) * 3.14159265f / 180.0f);
    }();
    return c;
}

// Two rows close enough to be the same thing a frame apart: total float change within 15% of their size
// (+0.02). Two different lights or quads sharing a shader and mesh are not (dark rectangles, 2026-12-11).
inline bool row_close(const uint8_t* a, const uint8_t* b) {
    float x[4], y[4];
    std::memcpy(x, a, 16);
    std::memcpy(y, b, 16);
    float d = 0, m = 0;
    for (int k = 0; k < 4; ++k) {
        if (!std::isfinite(x[k]) || !std::isfinite(y[k])) return false;
        d += std::fabs(x[k] - y[k]);
        m += std::max(std::fabs(x[k]), std::fabs(y[k]));
    }
    return d <= 0.15f * m + 0.02f;
}
inline bool rows_close(const uint8_t* previous, const uint8_t* current, uint32_t size) {
    if (size % 16 || size > 4096) return false;
    for (uint32_t off = 0; off < size; off += 16)
        if (std::memcmp(previous + off, current + off, 16) != 0 && !row_close(previous + off, current + off)) return false;
    return true;
}

// Every changed row blended halfway unless it turns, rescales or jumps too much (that row stays current):
// for draws whose rows have no proven meaning (lighting and other full-screen passes reconstructing positions
// with camera matrices, which must follow the in-between geometry).
inline bool blend_rows_guarded(uint8_t* out, const uint8_t* previous, const uint8_t* current, uint32_t size) {
    if (size % 16 || size > 4096) return false;
    std::memcpy(out, current, size);
    bool moved = false;
    for (uint32_t off = 0; off < size; off += 16) {
        if (std::memcmp(previous + off, current + off, 16) == 0) continue;
        if (!row_blendable(previous + off, current + off, row_cos_max())) continue;
        blend(out + off, previous + off, current + off, 16, 0.5f, false);
        moved |= std::memcmp(out + off, current + off, 16) != 0;
    }
    return moved;
}

inline bool blend_export_rows(uint8_t* out, const uint8_t* previous, const uint8_t* current, uint32_t size,
                              const std::bitset<256>& rows, const std::bitset<256>& live) {
    if (size % 16 || size > 4096 || (rows >> (size / 16)).any()) return false;
    std::memcpy(out, current, size);
    bool moved = false;
    for (uint32_t row = 0; row < size / 16; ++row) if (rows[row] && live[row]) {
        if (!row_blendable(previous + row * 16, current + row * 16, row_cos_max())) return false;
    }
    for (uint32_t row = 0; row < size / 16; ++row) if (rows[row]) {
        const uint32_t off = row * 16;
        blend(out + off, previous + off, current + off, 16, 0.5f, false);
        moved |= live[row] && std::memcmp(out + off, current + off, 16) != 0;
    }
    return moved;
}

} // namespace cafe::gpu::replay
