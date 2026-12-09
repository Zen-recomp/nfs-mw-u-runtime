// NFS MW U online services, answered the way Cemu answers them on a PC with no Nintendo Network account (the game
// runs there): the network is UP (nn::ac status OK), the local Wii U user exists, and only the actual logins fail -
// nn::fp::LoginAsync accepts the request and reports failure through its callback.
//
// Why not "fully offline": with no network the game still shows EA's Origin "must be signed in" page after the
// first race, but never runs the login flow that builds that page's button list (object 0x3CBF44C0 + 0x358 stays
// null), so both Continue and Back crashed (null + 0xA0 in sub_03115D4C from 0x02C21724).
// NFS_ONLINE_MODE=offline restores the fully-offline answers. Every call is logged (capped) as "nfs-online:".
#include "cafe/export.h"
#include "cafe/runtime.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace cafe;

namespace {
constexpr uint32_t kFailed = 0xC0C00580u;  // a failing nn::Result (fp: "not logged in / unavailable")
constexpr int32_t kStatusOk = 0, kStatusFailed = -1; // nn::ac::Status
bool offline() {
    static const bool v = [] { const char* m = std::getenv("NFS_ONLINE_MODE"); return m && std::strcmp(m, "offline") == 0; }();
    return v;
}
void note(const char* what, PPCContext& ctx) {
    static int calls = 0;
    if (calls < 200) {
        ++calls;
        std::fprintf(stderr, "nfs-online: %s lr %08X r3 %08X r4 %08X%c", what, static_cast<uint32_t>(ctx.lr),
                     static_cast<uint32_t>(ctx.r[3]), static_cast<uint32_t>(ctx.r[4]), 10);
    }
}
void put32(uint32_t pointer, uint32_t value) {
    if (pointer) *reinterpret_cast<be<uint32_t>*>(guest_pointer(pointer)) = value;
}
} // namespace

// ---- nn_ac (network connection)
CAFE_EXPORT_RAW(nn_ac, GetConnectStatus__Q2_2nn2acFPQ3_2nn2ac6Status) {
    note("ac:GetConnectStatus", ctx);
    put32(ctx.r[3], static_cast<uint32_t>(offline() ? kStatusFailed : kStatusOk));
    ctx.r[3] = 0;
}
CAFE_EXPORT_RAW(nn_ac, ACGetConnectStatus) {
    note("ac:ACGetConnectStatus", ctx);
    put32(ctx.r[3], static_cast<uint32_t>(offline() ? kStatusFailed : kStatusOk));
    ctx.r[3] = 0;
}
CAFE_EXPORT_RAW(nn_ac, ACConnectAsync) { note("ac:ACConnectAsync", ctx); ctx.r[3] = offline() ? kFailed : 0; }
CAFE_EXPORT_RAW(nn_ac, ACIsSuccess) { ctx.r[3] = (static_cast<int32_t>(ctx.r[3]) >= 0) ? 1 : 0; }
CAFE_EXPORT_RAW(nn_ac, ACIsRetryRequired) { ctx.r[3] = 0; }
CAFE_EXPORT_RAW(nn_ac, ACGetLastErrorCode) { note("ac:ACGetLastErrorCode", ctx); put32(ctx.r[3], 0); ctx.r[3] = 0; }
CAFE_EXPORT_RAW(nn_ac, ACGetAssignedAddress) {
    note("ac:ACGetAssignedAddress", ctx);
    put32(ctx.r[3], offline() ? 0 : 0xC0A8010Au); // 192.168.1.10
    ctx.r[3] = offline() ? kFailed : 0;
}

// ---- nn_fp (friends / Nintendo Network presence): no NNID logged in.
CAFE_EXPORT_RAW(nn_fp, IsOnline__Q2_2nn2fpFv) { note("fp:IsOnline", ctx); ctx.r[3] = 0; }
CAFE_EXPORT_RAW(nn_fp, GetMyPrincipalId__Q2_2nn2fpFv) { note("fp:GetMyPrincipalId", ctx); ctx.r[3] = 0; }
// LoginAsync(void (*callback)(nn::Result, void*), void* param): accepted; the login fails through the callback.
CAFE_EXPORT_RAW(nn_fp, LoginAsync__Q2_2nn2fpFPFQ2_2nn6ResultPv_vPv) {
    note("fp:LoginAsync", ctx);
    if (offline()) { ctx.r[3] = kFailed; return; }
    const uint32_t callback = ctx.r[3], param = ctx.r[4];
    if (callback) call_guest(ctx, callback, {kFailed, param});
    ctx.r[3] = 0;
}
CAFE_EXPORT_RAW(nn_fp, Logout__Q2_2nn2fpFv) { note("fp:Logout", ctx); ctx.r[3] = 0; }
CAFE_EXPORT_RAW(nn_fp, GetFriendList__Q2_2nn2fpFPUiT1UiT3) { note("fp:GetFriendList", ctx); put32(ctx.r[4], 0); ctx.r[3] = 0; }
CAFE_EXPORT_RAW(nn_fp, GetBlackList__Q2_2nn2fpFPUiT1UiT3) { note("fp:GetBlackList", ctx); put32(ctx.r[4], 0); ctx.r[3] = 0; }

// ---- nn_act (Nintendo Network ID): a local account without an NNID.
CAFE_EXPORT_RAW(nn_act, GetTransferableIdEx__Q2_2nn3actFPULUiUc) {
    note("act:GetTransferableIdEx", ctx);
    if (ctx.r[3]) {
        put32(ctx.r[3], 0x00050000u);     // a stable, console-unique-looking 64-bit id
        put32(ctx.r[3] + 4, 0x4E465355u); // "NFSU"
    }
    ctx.r[3] = 0;
}
CAFE_EXPORT_RAW(nn_act, AcquireIndependentServiceToken__Q2_2nn3actFPcPCc) {
    note("act:AcquireIndependentServiceToken", ctx);
    if (ctx.r[3]) *static_cast<uint8_t*>(guest_pointer(ctx.r[3])) = 0;
    ctx.r[3] = kFailed;
}
CAFE_EXPORT_RAW(nn_act, AcquireMailAddress__Q2_2nn3actFPc) {
    note("act:AcquireMailAddress", ctx);
    if (ctx.r[3]) *static_cast<uint8_t*>(guest_pointer(ctx.r[3])) = 0;
    ctx.r[3] = kFailed;
}

// ---- nn_save: SAVEGetSharedDataTitlePath(u64 titleId, const char* dir, char* buffer, u32 size). The stub said
// "success" but left the buffer unwritten, so the game opened an empty path (FS status -6, unmasked) just before the
// Origin page. The console's path to a shared-data (system) title's content.
CAFE_EXPORT_RAW(nn_save, SAVEGetSharedDataTitlePath) {
    const uint32_t hi = ctx.r[3], lo = ctx.r[4], dir = ctx.r[5], buffer = ctx.r[6], size = ctx.r[7];
    char path[256];
    const char* d = dir ? reinterpret_cast<const char*>(guest_pointer(dir)) : "";
    std::snprintf(path, sizeof(path), "/vol/storage_mlc01/sys/title/%08x/%08x/content/%s", hi, lo, d);
    std::fprintf(stderr, "nfs-online: save:SAVEGetSharedDataTitlePath %08X%08X dir '%s' -> %s%c", hi, lo, d, path, 10);
    if (buffer && size) {
        char* out = reinterpret_cast<char*>(guest_pointer(buffer));
        std::strncpy(out, path, size - 1);
        out[size - 1] = 0;
    }
    ctx.r[3] = 0;
}
