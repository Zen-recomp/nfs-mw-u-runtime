#pragma once

#include <cstdlib>
#include <string_view>

namespace cafe::os::jobwait {

inline bool flag(const char* key) {
    const char* p = std::getenv(key);
    return p && p[0] == '1' && p[1] == 0;
}
inline bool native() {
    static const bool on = flag("NFS_TRUE60");
    return on;
}
inline bool priority_enabled() {
    static const bool on = native() && flag("NFS_N60J_MAIN_PRIO");
    return on;
}
inline bool main_name(std::string_view s) {
    return s == "NFS:MW MAIN Thread" || s == "NFS:MW MAIN";
}

// Installed only across the original zero-delay thunk in an identified MAIN poll.
// Other titles and other guest threads keep the normal scheduler.
inline thread_local bool (*poll_yield)() = nullptr;

} // namespace cafe::os::jobwait
