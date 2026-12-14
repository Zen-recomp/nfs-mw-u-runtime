// OSMutex, OSCond, OSSemaphore, OSEvent, OSMessageQueue, OSThreadQueue and
// the interrupt lock. Observable state lives in the game's structures
// (layouts as in Cemu's coreinit headers); host maps hold wake-up
// generations for objects whose state is only "who is sleeping".

#include "kernel.h"

#include "cafe/export.h"

#include <atomic>
#include <cstring>
#include <unordered_map>

namespace cafe::os {
namespace {

// ------------------------------------------------------------ interrupts
// Disabling interrupts on a Cafe core stops preemption there; games use it
// as a lock against other threads on that core and against alarm callbacks.
// With every guest thread truly parallel it has to exclude all of them.
Thread* g_interrupt_owner = nullptr;

constexpr uint32_t kMutexMagic = 0x6D557458;     // 'mUtX'
constexpr uint32_t kCondMagic = 0x634E6456;      // 'cNdV'
constexpr uint32_t kSemaphoreMagic = 0x73506852; // 'sPhR'
constexpr uint32_t kEventMagic = 0x65566E54;     // 'eVnT'
constexpr uint32_t kQueueMagic = 0x6D536751;     // 'mSgQ'

// Wake-up generation per object address (conditions, thread queues).
std::unordered_map<uint32_t, uint64_t> g_generations;

// OSMutex: +0x1C owner, +0x20 lock count. OSThreadQueue at +0x0C.
uint32_t mutex_owner(uint32_t m) { return field<uint32_t>(m, 0x1C); }

inline std::atomic_ref<uint32_t> atomic_mutex_owner(uint32_t m) {
    return std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(guest_pointer(m + 0x1C)));
}

void lock_mutex_atomic(KernelLock& lock, uint32_t mutex, uint32_t self) {
    const uint32_t me_be = __builtin_bswap32(self);
    ChannelWaiterGuard wg(mutex);
    for (;;) {
        uint32_t expected = 0;
        if (atomic_mutex_owner(mutex).compare_exchange_strong(expected, me_be, std::memory_order_seq_cst,
                                                              std::memory_order_relaxed)) {
            field<int32_t>(mutex, 0x20) = 1;
            return;
        }
        if (expected == me_be) {
            field<int32_t>(mutex, 0x20) += 1;
            return;
        }
        wait_until(lock, mutex, [&] {
            const uint32_t o = atomic_mutex_owner(mutex).load(std::memory_order_acquire);
            return o == 0 || o == me_be;
        }, glock::Site::kWaitMutex);
    }
}

void lock_mutex(KernelLock& lock, uint32_t mutex, uint32_t self) {
    wait_until(lock, mutex, [&] {
        const uint32_t owner = mutex_owner(mutex);
        return owner == 0 || owner == self;
    }, glock::Site::kWaitMutex);
    field<uint32_t>(mutex, 0x1C) = self;
    field<int32_t>(mutex, 0x20) += 1;
}

void unlock_mutex(uint32_t mutex, uint32_t self) {
    if (mutex_owner(mutex) != self) {
        fatal("OSUnlockMutex on 0x%08X by a thread that does not own it", mutex);
    }
    be<int32_t>& count = field<int32_t>(mutex, 0x20);
    count -= 1;
    if (count == 0) {
        field<uint32_t>(mutex, 0x1C) = 0;
        wake(mutex);
    }
}

} // namespace

void acquire_interrupt_lock(KernelLock& lock, Thread* self) {
    const auto free = [&] { return g_interrupt_owner == nullptr || g_interrupt_owner == self; };
    // Guest lock: never block on the interrupt lock while holding it (its owner may need the guest lock back).
    if (!free()) {
        ChannelWaiterGuard wg(kWaitInterrupts);
        int depth = glock::release_all();
        for (;;) {
            wait_channel(kWaitInterrupts).wait(lock, free);
            if (depth == 0) break;
            lock.unlock();
            glock::acquire_n(depth, glock::Site::kIrqLock);
            lock.lock();
            if (free()) break;
            depth = glock::release_all();
        }
    }
    g_interrupt_owner = self;
    self->interrupts_disabled = true;
}

void release_interrupt_lock_for_wait(Thread* self, bool& was_held) {
    was_held = self != nullptr && g_interrupt_owner == self;
    if (was_held) {
        g_interrupt_owner = nullptr;
        self->interrupts_disabled = false;
        wake(kWaitInterrupts);
    }
}

void reacquire_interrupt_lock_after_wait(KernelLock& lock, Thread* self, bool was_held) {
    if (was_held) {
        acquire_interrupt_lock(lock, self);
    }
}

namespace {

uint32_t OSDisableInterrupts() {
    KernelLock lock = lock_kernel();
    Thread* self = current_thread();
    if (self->interrupts_disabled) return 0;
    acquire_interrupt_lock(lock, self);
    return 1;
}

uint32_t OSRestoreInterrupts(uint32_t enable) {
    KernelLock lock = lock_kernel();
    Thread* self = current_thread();
    const uint32_t previous = self->interrupts_disabled ? 0 : 1;
    if (enable && self->interrupts_disabled) {
        bool held = false;
        release_interrupt_lock_for_wait(self, held);
    } else if (!enable && !self->interrupts_disabled) {
        acquire_interrupt_lock(lock, self);
    }
    return previous;
}

// ------------------------------------------------------------------ mutex
void OSInitMutex(GuestAddress mutex) {
    KernelLock lock = lock_kernel();
    std::memset(mutex.as<uint8_t>(), 0, 0x2C);
    field<uint32_t>(mutex.value, 0) = kMutexMagic;
}

void OSLockMutex(GuestAddress mutex) {
    const uint32_t self = current_thread()->guest;
    if (glock::fast_sync_enabled() && (mutex.value & 3u) == 0) {
        const uint32_t me_be = __builtin_bswap32(self);
        auto owner = atomic_mutex_owner(mutex.value);
        uint32_t cur = owner.load(std::memory_order_relaxed);
        if (cur == me_be) {
            field<int32_t>(mutex.value, 0x20) += 1;
            glock::record_fast_mutex();
            return;
        }
        if (cur == 0 && owner.compare_exchange_strong(cur, me_be, std::memory_order_acquire, std::memory_order_relaxed)) {
            field<int32_t>(mutex.value, 0x20) = 1;
            glock::record_fast_mutex();
            return;
        }
        KernelLock lock = lock_kernel();
        lock_mutex_atomic(lock, mutex.value, self);
        return;
    }
    KernelLock lock = lock_kernel();
    lock_mutex(lock, mutex.value, self);
}

bool OSTryLockMutex(GuestAddress mutex) {
    const uint32_t self = current_thread()->guest;
    if (glock::fast_sync_enabled() && (mutex.value & 3u) == 0) {
        const uint32_t me_be = __builtin_bswap32(self);
        auto owner = atomic_mutex_owner(mutex.value);
        uint32_t cur = owner.load(std::memory_order_relaxed);
        if (cur == me_be) {
            field<int32_t>(mutex.value, 0x20) += 1;
            glock::record_fast_mutex();
            return true;
        }
        if (cur == 0 && owner.compare_exchange_strong(cur, me_be, std::memory_order_acquire, std::memory_order_relaxed)) {
            field<int32_t>(mutex.value, 0x20) = 1;
            glock::record_fast_mutex();
            return true;
        }
        return false;
    }
    KernelLock lock = lock_kernel();
    const uint32_t owner = mutex_owner(mutex.value);
    if (owner != 0 && owner != self) return false;
    field<uint32_t>(mutex.value, 0x1C) = self;
    field<int32_t>(mutex.value, 0x20) += 1;
    return true;
}

void OSUnlockMutex(GuestAddress mutex) {
    const uint32_t self = current_thread()->guest;
    if (glock::fast_sync_enabled() && (mutex.value & 3u) == 0) {
        const uint32_t me_be = __builtin_bswap32(self);
        auto owner = atomic_mutex_owner(mutex.value);
        if (owner.load(std::memory_order_relaxed) != me_be) {
            fatal("OSUnlockMutex on 0x%08X by a thread that does not own it", mutex.value);
        }
        be<int32_t>& count = field<int32_t>(mutex.value, 0x20);
        const int32_t next_c = static_cast<int32_t>(count) - 1;
        count = next_c;
        if (next_c == 0) {
            owner.exchange(0u, std::memory_order_seq_cst);
            if (has_channel_waiters(mutex.value)) {
                KernelLock lock = lock_kernel();
                wake(mutex.value);
            } else {
                glock::record_wake_skipped();
            }
        }
        glock::record_fast_mutex();
        return;
    }
    KernelLock lock = lock_kernel();
    unlock_mutex(mutex.value, self);
}

// -------------------------------------------------------------- condition
void OSInitCond(GuestAddress cond) {
    KernelLock lock = lock_kernel();
    std::memset(cond.as<uint8_t>(), 0, 0x1C);
    field<uint32_t>(cond.value, 0) = kCondMagic;
}

// Releases the mutex completely, waits for a signal, then restores the
// mutex with its previous recursion count.
void OSWaitCond(GuestAddress cond, GuestAddress mutex) {
    KernelLock lock = lock_kernel();
    const uint32_t self = current_thread()->guest;
    const bool fast_m = glock::fast_sync_enabled() && (mutex.value & 3u) == 0;
    const uint32_t me_be = __builtin_bswap32(self);
    if (fast_m ? (atomic_mutex_owner(mutex.value).load(std::memory_order_acquire) != me_be)
               : (mutex_owner(mutex.value) != self)) {
        fatal("OSWaitCond with mutex 0x%08X not held by the caller", mutex.value);
    }
    const int32_t depth = field<int32_t>(mutex.value, 0x20);
    field<int32_t>(mutex.value, 0x20) = 0;
    if (fast_m) atomic_mutex_owner(mutex.value).exchange(0u, std::memory_order_seq_cst);
    else field<uint32_t>(mutex.value, 0x1C) = 0;
    wake(mutex.value);
    const uint64_t generation = g_generations[cond.value];
    wait_until(lock, cond.value, [&] { return g_generations[cond.value] != generation; }, glock::Site::kWaitMutex);
    if (fast_m) {
        ChannelWaiterGuard wg(mutex.value);
        for (;;) {
            uint32_t expected = 0;
            if (atomic_mutex_owner(mutex.value).compare_exchange_strong(expected, me_be, std::memory_order_seq_cst,
                                                                        std::memory_order_relaxed)) {
                break;
            }
            wait_until(lock, mutex.value, [&] {
                return atomic_mutex_owner(mutex.value).load(std::memory_order_acquire) == 0;
            }, glock::Site::kWaitMutex);
        }
        field<int32_t>(mutex.value, 0x20) = depth;
    } else {
        wait_until(lock, mutex.value, [&] { return mutex_owner(mutex.value) == 0; }, glock::Site::kWaitMutex);
        field<uint32_t>(mutex.value, 0x1C) = self;
        field<int32_t>(mutex.value, 0x20) = depth;
    }
}

// Wakes every thread waiting on the condition.
void OSSignalCond(GuestAddress cond) {
    KernelLock lock = lock_kernel();
    ++g_generations[cond.value];
    wake(cond.value);
}

// -------------------------------------------------------------- semaphore
// OSSemaphore: +0x0C count.
void OSInitSemaphore(GuestAddress semaphore, int32_t count) {
    KernelLock lock = lock_kernel();
    std::memset(semaphore.as<uint8_t>(), 0, 0x20);
    field<uint32_t>(semaphore.value, 0) = kSemaphoreMagic;
    field<int32_t>(semaphore.value, 0x0C) = count;
}

int32_t OSWaitSemaphore(GuestAddress semaphore) {
    KernelLock lock = lock_kernel();
    be<int32_t>& count = field<int32_t>(semaphore.value, 0x0C);
    wait_until(lock, semaphore.value, [&] { return count > 0; }, glock::Site::kWaitSem);
    const int32_t previous = count;
    count = previous - 1;
    return previous;
}

int32_t OSTryWaitSemaphore(GuestAddress semaphore) {
    KernelLock lock = lock_kernel();
    be<int32_t>& count = field<int32_t>(semaphore.value, 0x0C);
    const int32_t previous = count;
    if (previous > 0) count = previous - 1;
    return previous;
}

int32_t OSSignalSemaphore(GuestAddress semaphore) {
    KernelLock lock = lock_kernel();
    be<int32_t>& count = field<int32_t>(semaphore.value, 0x0C);
    const int32_t previous = count;
    count = previous + 1;
    wake(semaphore.value);
    return previous;
}

// ------------------------------------------------------------------ event
// OSEvent: +0x0C state (0 unsignalled, 1 signalled), +0x20 mode (0 manual
// reset, 1 auto reset). As on hardware, an auto-reset event signalled while
// threads wait hands the signal to a waiter (or, for SignalAll, to every
// waiter) and stays unsignalled; it only latches when nobody waits.
struct EventWaiters {
    uint32_t waiting = 0;
    uint32_t handoffs = 0;   // single wake-ups not yet claimed
    uint64_t generation = 0; // bumped to release every current waiter
};
std::unordered_map<uint32_t, EventWaiters> g_events;

bool event_auto(uint32_t e) { return field<uint32_t>(e, 0x20) == 1u; }

void OSInitEvent(GuestAddress event, uint32_t signalled, uint32_t mode) {
    // g_events is a host unordered_map shared across all guest threads; mutating
    // it without kernel_mutex() races with concurrent OSWaitEvent/OSSignalEvent.
    KernelLock lock(kernel_mutex());
    std::memset(event.as<uint8_t>(), 0, 0x24);
    field<uint32_t>(event.value, 0) = kEventMagic;
    field<uint32_t>(event.value, 0x0C) = signalled ? 1u : 0u;
    field<uint32_t>(event.value, 0x20) = mode;
    g_events.erase(event.value);
}

// Returns whether the event was obtained (false only on timeout).
bool wait_event(KernelLock& lock, uint32_t e, const uint64_t* timeout_ns) {
    be<uint32_t>& state = field<uint32_t>(e, 0x0C);
    if (state != 0u) {
        if (event_auto(e)) state = 0u;
        return true;
    }
    if (timeout_ns != nullptr && *timeout_ns == 0) return false;
    const uint64_t generation = g_events[e].generation;
    ++g_events[e].waiting;
    const auto ready = [&] {
        const auto it = g_events.find(e);
        return state != 0u || it == g_events.end() || it->second.handoffs > 0 || it->second.generation != generation;
    };
    bool obtained = true;
    if (timeout_ns != nullptr) {
        obtained = wait_until_for(lock, e, *timeout_ns, ready, glock::Site::kWaitEvent);
    } else {
        wait_until(lock, e, ready, glock::Site::kWaitEvent);
    }
    EventWaiters& w = g_events[e];
    if (w.waiting > 0) --w.waiting;
    if (!obtained) return false;
    if (w.generation != generation) return true;
    if (w.handoffs > 0) {
        --w.handoffs;
        return true;
    }
    if (event_auto(e)) state = 0u;
    return true;
}

void OSWaitEvent(GuestAddress event) {
    KernelLock lock = lock_kernel();
    wait_event(lock, event.value, nullptr);
}

bool OSWaitEventWithTimeout(GuestAddress event, uint64_t timeout_ns) {
    KernelLock lock = lock_kernel();
    return wait_event(lock, event.value, &timeout_ns);
}

void signal_event(uint32_t e, bool everyone) {
    be<uint32_t>& state = field<uint32_t>(e, 0x0C);
    if (state != 0u) return;
    EventWaiters& w = g_events[e];
    if (!event_auto(e)) {
        state = 1u;
        ++w.generation;
    } else if (w.waiting > w.handoffs) {
        if (everyone) {
            ++w.generation;
            w.handoffs = 0;
        } else {
            ++w.handoffs;
        }
    } else {
        state = 1u;
    }
    wake(e);
}

void OSSignalEvent(GuestAddress event) {
    KernelLock lock = lock_kernel();
    signal_event(event.value, false);
}

void OSSignalEventAll(GuestAddress event) {
    KernelLock lock = lock_kernel();
    signal_event(event.value, true);
}

void OSResetEvent(GuestAddress event) {
    KernelLock lock = lock_kernel();
    field<uint32_t>(event.value, 0x0C) = 0u;
    if (auto it = g_events.find(event.value); it != g_events.end()) it->second.handoffs = 0;
}

// ----------------------------------------------------------- message queue
// OSMessageQueue: +0x2C message array, +0x30 capacity, +0x34 first index,
// +0x38 used count. A message is four words.
constexpr uint32_t kMessageBlocking = 1;
constexpr uint32_t kMessageHighPriority = 2;

void OSInitMessageQueue(GuestAddress queue, uint32_t messages, int32_t count) {
    KernelLock lock = lock_kernel();
    std::memset(queue.as<uint8_t>(), 0, 0x3C);
    field<uint32_t>(queue.value, 0) = kQueueMagic;
    field<uint32_t>(queue.value, 0x2C) = messages;
    field<uint32_t>(queue.value, 0x30) = static_cast<uint32_t>(count);
}

bool OSSendMessage(GuestAddress queue, GuestAddress message, uint32_t flags) {
    KernelLock lock = lock_kernel();
    const uint32_t q = queue.value;
    const uint32_t capacity = field<uint32_t>(q, 0x30);
    be<uint32_t>& used = field<uint32_t>(q, 0x38);
    be<uint32_t>& first = field<uint32_t>(q, 0x34);
    if (used == capacity) {
        if (!(flags & kMessageBlocking)) return false;
        wait_until(lock, q, [&] { return used < capacity; }, glock::Site::kWaitMsg);
    }
    uint32_t slot;
    if (flags & kMessageHighPriority) {
        // Jammed messages go in front of everything queued.
        first = (first + capacity - 1) % capacity;
        slot = first;
    } else {
        slot = (first + used) % capacity;
    }
    std::memcpy(guest_pointer(field<uint32_t>(q, 0x2C) + slot * 16), message.as<uint8_t>(), 16);
    used += 1;
    wake(q);
    return true;
}

bool OSReceiveMessage(GuestAddress queue, GuestAddress message, uint32_t flags) {
    KernelLock lock = lock_kernel();
    const uint32_t q = queue.value;
    const uint32_t capacity = field<uint32_t>(q, 0x30);
    be<uint32_t>& used = field<uint32_t>(q, 0x38);
    be<uint32_t>& first = field<uint32_t>(q, 0x34);
    if (used == 0u) {
        if (!(flags & kMessageBlocking)) return false;
        wait_until(lock, q, [&] { return used != 0u; }, glock::Site::kWaitMsg);
    }
    std::memcpy(message.as<uint8_t>(), guest_pointer(field<uint32_t>(q, 0x2C) + first * 16), 16);
    first = (first + 1) % capacity;
    used -= 1;
    wake(q);
    return true;
}

// ----------------------------------------------------------- thread queue
void OSInitThreadQueue(GuestAddress queue) {
    KernelLock lock = lock_kernel();
    std::memset(queue.as<uint8_t>(), 0, 0x10);
}

void OSSleepThread(GuestAddress queue) {
    KernelLock lock = lock_kernel();
    const uint64_t generation = g_generations[queue.value];
    wait_until(lock, queue.value, [&] { return g_generations[queue.value] != generation; }, glock::Site::kSleepThr);
}

void OSWakeupThread(GuestAddress queue) {
    if (queue.value == 0) return;
    KernelLock lock = lock_kernel();
    ++g_generations[queue.value];
    wake(queue.value);
}

} // namespace

CAFE_EXPORT(coreinit, OSDisableInterrupts, OSDisableInterrupts);
CAFE_EXPORT(coreinit, OSRestoreInterrupts, OSRestoreInterrupts);
CAFE_EXPORT(coreinit, OSInitMutex, OSInitMutex);
CAFE_EXPORT(coreinit, OSLockMutex, OSLockMutex);
CAFE_EXPORT(coreinit, OSTryLockMutex, OSTryLockMutex);
CAFE_EXPORT(coreinit, OSUnlockMutex, OSUnlockMutex);
CAFE_EXPORT(coreinit, OSInitCond, OSInitCond);
CAFE_EXPORT(coreinit, OSWaitCond, OSWaitCond);
CAFE_EXPORT(coreinit, OSSignalCond, OSSignalCond);
CAFE_EXPORT(coreinit, OSInitSemaphore, OSInitSemaphore);
CAFE_EXPORT(coreinit, OSWaitSemaphore, OSWaitSemaphore);
CAFE_EXPORT(coreinit, OSTryWaitSemaphore, OSTryWaitSemaphore);
CAFE_EXPORT(coreinit, OSSignalSemaphore, OSSignalSemaphore);
CAFE_EXPORT(coreinit, OSInitEvent, OSInitEvent);
CAFE_EXPORT(coreinit, OSWaitEvent, OSWaitEvent);
CAFE_EXPORT(coreinit, OSWaitEventWithTimeout, OSWaitEventWithTimeout);
CAFE_EXPORT(coreinit, OSSignalEvent, OSSignalEvent);
CAFE_EXPORT(coreinit, OSSignalEventAll, OSSignalEventAll);
CAFE_EXPORT(coreinit, OSResetEvent, OSResetEvent);
CAFE_EXPORT(coreinit, OSInitMessageQueue, OSInitMessageQueue);
CAFE_EXPORT(coreinit, OSSendMessage, OSSendMessage);
CAFE_EXPORT(coreinit, OSReceiveMessage, OSReceiveMessage);
CAFE_EXPORT(coreinit, OSInitThreadQueue, OSInitThreadQueue);
CAFE_EXPORT(coreinit, OSSleepThread, OSSleepThread);
CAFE_EXPORT(coreinit, OSWakeupThread, OSWakeupThread);

} // namespace cafe::os
