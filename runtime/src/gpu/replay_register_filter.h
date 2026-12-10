// Select the register ranges allowed to interpolate, after mode 2 has paired the draws.
#pragma once

#include "gpu/replay_blend.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <string_view>
#include <vector>

namespace cafe::gpu::replay {

class RegisterFilter {
    struct Range {
        bool pixel, any_shader;
        uint64_t shader;
        uint32_t first, last;
    };
    std::vector<Range> ranges_;
    bool enabled_ = false, exclude_ = false;

    template<typename T>
    static bool number(std::string_view s, int base, T& value) {
        if (s.empty()) return false;
        const auto end = s.data() + s.size();
        const auto result = std::from_chars(s.data(), end, value, base);
        return result.ec == std::errc{} && result.ptr == end;
    }
    bool add(std::string_view s) {
        Range r{};
        if (s.starts_with("ps:")) r.pixel = true;
        else if (!s.starts_with("vs:")) return false;
        s.remove_prefix(3);
        const auto colon = s.find(':');
        if (colon == s.npos) return false;
        const auto hash = s.substr(0, colon);
        r.any_shader = hash == "*";
        if (!r.any_shader && !number(hash, 16, r.shader)) return false;
        s.remove_prefix(colon + 1);
        const auto dash = s.find('-');
        if (dash == s.npos || !number(s.substr(0, dash), 10, r.first) ||
            !number(s.substr(dash + 1), 10, r.last) || r.first > r.last || r.last > 255) return false;
        ranges_.push_back(r);
        return true;
    }

public:
    explicit RegisterFilter(const char* spec) {
        if (spec == nullptr) return;
        enabled_ = true;
        std::string_view s(spec);
        if (s == "none") return;
        exclude_ = s.starts_with('!');
        if (exclude_) s.remove_prefix(1);
        for (;;) {
            const auto comma = s.find(',');
            if (!add(s.substr(0, comma))) {
                ranges_.clear();
                exclude_ = false;
                std::fprintf(stderr, "replay60: invalid NFS_REPLAY60_REGS, holding all registers current\n");
                return;
            }
            if (comma == s.npos) return;
            s.remove_prefix(comma + 1);
        }
    }
    void apply(uint8_t* out, const uint8_t* prev, const uint8_t* cur, uint32_t bytes,
               bool pixel, uint64_t shader) const {
        if (!enabled_ || exclude_) blend(out, prev, cur, bytes, 0.5f, false);
        else std::memcpy(out, cur, bytes);
        for (const Range& r : ranges_) {
            if (r.pixel != pixel || (!r.any_shader && r.shader != shader)) continue;
            const uint32_t start = r.first * 16;
            const uint32_t end = std::min(bytes, (r.last + 1) * 16);
            if (start >= end) continue;
            if (exclude_) std::memcpy(out + start, cur + start, end - start);
            else blend(out + start, prev + start, cur + start, end - start, 0.5f, false);
        }
    }
};

} // namespace cafe::gpu::replay
