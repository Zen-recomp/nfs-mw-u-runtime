#pragma once
// Names the calling host thread (debuggers, profilers). macOS's pthread_setname_np takes only the name;
// Linux and MinGW's winpthread take the thread too.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

// Opt-in breakthrough flag helper: returns true if `sub_env` is "1", or if
// master `NFS_BT_THERMAL=1` is set and `sub_env` is not explicitly "0".
// Default OFF when neither is set.
inline bool cafe_bt_option(const char* sub_env) {
    if (const char* v = std::getenv(sub_env); v != nullptr && v[0] != '\0') {
        return std::strcmp(v, "1") == 0;
    }
    const char* m = std::getenv("NFS_BT_THERMAL");
    return m != nullptr && std::strcmp(m, "1") == 0;
}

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

inline bool cafe_bt_cp_ecore_enabled() {
    static const bool on = [] {
        const bool enabled = cafe_bt_option("NFS_BT_CP_ECORE");
        if (enabled) {
            std::fprintf(stderr, "nfs: bt_cp_ecore: NFS_BT_CP_ECORE=1 active (gpu/retire -> UTILITY E-core thermal offload)\n");
        }
        return enabled;
    }();
    return on;
}

// Opt-in macOS thread QoS (NFS_THREAD_QOS=1, default off). No-op on Windows/Linux.
inline void cafe_set_thread_qos(const char* name, CafeThreadQos qos, bool force = false) {
    if (!force && !cafe_thread_qos_enabled()) return;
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
