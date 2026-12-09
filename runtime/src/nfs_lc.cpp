// Locked-cache DMA for the NFS MW U probe: Tekken's runtime has LCAlloc and LCStoreDMABlocks (cache ->
// memory); NFS also loads into the locked cache. DMA is synchronous here, so waiting is a no-op.
#include "cafe/export.h"
#include "cafe/runtime.h"

#include <cstring>

using namespace cafe;

// void LCLoadDMABlocks(void* cache, const void* memory, u32 blocks)   (blocks of 32 bytes; 0 = 128)
CAFE_EXPORT_RAW(coreinit, LCLoadDMABlocks) {
    const uint32_t blocks = ctx.r[5] == 0 ? 128 : ctx.r[5];
    std::memmove(guest_pointer(ctx.r[3]), guest_pointer(ctx.r[4]), size_t(blocks) * 32);
    __atomic_thread_fence(__ATOMIC_ACQ_REL);
}
// void LCWaitDMAQueue(u32 queueLength)
CAFE_EXPORT_RAW(coreinit, LCWaitDMAQueue) {}
// void LCDisableDMA()
CAFE_EXPORT_RAW(coreinit, LCDisableDMA) {}
