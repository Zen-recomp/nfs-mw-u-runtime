#pragma once

#include <cstdint>

namespace cafe::recomp {

// Guest functions in Hawaii.rpx (NFS MW U) overridden by strong PPC_FUNC
// definitions in runtime/src/nfs_*.cpp. When NFS_DIRECT_CALLS=1 /
// --direct-calls is active, these keep their weak wrapper (PPC_WEAK_ALIAS) +
// `_orig` body so the runtime overrides resolve cleanly; every other generated
// function is emitted directly as a strong PPC_FUNC(sub_XXXXXXXX).
//
// Keep this list in sync with PPC_HOOK_TAG_sub_* in runtime/include/cafe/ppc_ops.h.
// Missing a runtime override is caught immediately at link time (duplicate
// symbol), never silently bypassed.
constexpr uint32_t kNfsDirectCallHooks[] = {
    0x020BDDC4u, // runtime/src/nfs_aspect.cpp: NFS_TRUE60 frame step (1/30 -> 1/60)
    0x026D0764u, // runtime/src/nfs_aspect.cpp: HUD aspect anchor table
    0x02BB1BA0u, // runtime/src/nfs_aspect.cpp: 3D perspective camera + replay60 camera
    0x02BB3208u, // runtime/src/nfs_aspect.cpp: 2D ortho HUD camera
    0x02C21090u, // runtime/src/nfs_online.cpp: online request handler, user lookup guard
    0x02CA0B3Cu, // runtime/src/nfs_diag_timer.cpp: frame clock wait / NFS_TRUE60 / jobwait report
    0x02CA4430u, // runtime/src/nfs_diag_reloc.cpp: relocation fixup diag + RelocLock0Guard
    0x02CA865Cu, // runtime/src/nfs_analog.cpp: analog trigger input
    0x02CE4B14u, // runtime/src/nfs_diag_reloc.cpp: bundle relocation guard (NFS_RELOC_GUARD)
    0x02FC884Cu, // runtime/src/nfs_diag_timer.cpp: jobwait poll-yield hook (NFS_N60J_WAKE)
    0x0328B27Cu, // runtime/src/nfs_diag_timer.cpp: jobwait::publish
    0x0328D158u, // runtime/src/nfs_diag_timer.cpp: jobwait::watch(2)
    0x0328D360u, // runtime/src/nfs_diag_timer.cpp: jobwait::watch(1)
    0x0328D570u, // runtime/src/nfs_diag_timer.cpp: jobwait::watch(0)
};

} // namespace cafe::recomp
