#pragma once
// Names the calling host thread (debuggers, profilers). macOS's pthread_setname_np takes only the name;
// Linux and MinGW's winpthread take the thread too.
#include <pthread.h>
inline void cafe_set_thread_name(const char* name) {
#ifdef __APPLE__
    pthread_setname_np(name);
#else
    pthread_setname_np(pthread_self(), name);
#endif
}
