// GX2 pieces the NFS MW U probe needs beyond Tekken's runtime.
#include "cafe/export.h"
#include "gx2/types.h"

#include <cstddef>

using namespace cafe;

// void GX2SetClearDepthStencil(GX2DepthBuffer* buffer, float depth, u8 stencil): the clear values that
// GX2ClearDepthStencil (and HiZ fast clears) use. Left unset, the game's depth clears used whatever the
// struct's memory held.
CAFE_EXPORT_RAW(gx2, GX2SetClearDepthStencil) {
    if (!ctx.r[3]) return;
    auto* db = reinterpret_cast<gx2::DepthBuffer*>(guest_pointer(ctx.r[3]));
    db->depth_clear = static_cast<float>(ctx.f[1].ps0);
    db->stencil_clear = ctx.r[4] & 0xFF;
}
