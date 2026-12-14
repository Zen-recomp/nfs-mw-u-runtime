#pragma once
// Names the calling host thread (debuggers, profilers). macOS's pthread_setname_np takes only the name;
// Linux and MinGW's winpthread take the thread too.
#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

inline void cafe_set_thread_name(const char* name) {
#ifdef __APPLE__
    pthread_setname_np(name);
#else
    pthread_setname_np(pthread_self(), name);
#endif
}

enum class CafeThreadQos { kUserInteractive, kUtility };

inline bool cafe_thread_qos_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NFS_THREAD_QOS");
        const bool enabled = v != nullptr && v[0] == '1';
        if (enabled) std::fprintf(stderr, "nfs: qos: NFS_THREAD_QOS=1 active\n");
        return enabled;
    }();
    return on;
}

// Opt-in macOS thread QoS (NFS_THREAD_QOS=1, default off). No-op on Windows/Linux.
inline void cafe_set_thread_qos(const char* name, CafeThreadQos qos) {
    if (!cafe_thread_qos_enabled()) return;
#ifdef __APPLE__
    const qos_class_t cls = qos == CafeThreadQos::kUserInteractive ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_UTILITY;
    const char* label = qos == CafeThreadQos::kUserInteractive ? "USER_INTERACTIVE" : "UTILITY";
    const int rc = pthread_set_qos_class_self_np(cls, 0);
    std::fprintf(stderr, "nfs: qos: thread %s -> %s%s\n", name ? name : "?", label, rc == 0 ? "" : " (failed)");
#else
    (void)name;
    (void)qos;
#endif
}
