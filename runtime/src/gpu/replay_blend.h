// Constant blending for replayed frames (NFS_REPLAY60=2, gpu/metal/renderer.mm).
// The same rules as the Vulkan renderer's frame interpolation (gpu/vulkan/interpolate.cpp,
// whose copies stay there untouched): a word moves linearly between the previous frame's
// value and this frame's when both read as ordinary floats, else it takes this frame's.
#pragma once

#include <bit>
#include <bitset>
#include <cmath>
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
inline bool blend_export_rows(uint8_t* out, const uint8_t* previous, const uint8_t* current, uint32_t size,
                              const std::bitset<256>& rows, const std::bitset<256>& live) {
    if (size % 16 || size > 4096 || (rows >> (size / 16)).any()) return false;
    std::memcpy(out, current, size);
    bool moved = false;
    for (uint32_t row = 0; row < size / 16; ++row) if (rows[row]) {
        const uint32_t off = row * 16;
        blend(out + off, previous + off, current + off, 16, 0.5f, false);
        moved |= live[row] && std::memcmp(out + off, current + off, 16) != 0;
    }
    return moved;
}

} // namespace cafe::gpu::replay
