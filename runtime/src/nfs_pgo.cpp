// NFS_PGO=generate builds (CMakeLists.txt): write the profile while the game runs.
// The game is normally stopped by a signal or window close, not a clean exit, so the
// profile runtime's atexit writer would rarely run. A thread writes it every 30 s, and
// SIGTERM/SIGINT write it once more before exiting. Other builds compile nothing here.
#ifdef NFS_PGO_GENERATE
#include <chrono>
#include <csignal>
#include <cstdio>
#include <thread>
#include <unistd.h>

extern "C" int __llvm_profile_write_file(void);

namespace {
void nfs_pgo_on_signal(int) {
    __llvm_profile_write_file(); // (not async-signal-safe; acceptable for a measuring build)
    _exit(0);
}

struct NfsPgoWriter {
    NfsPgoWriter() {
        std::signal(SIGTERM, nfs_pgo_on_signal);
        std::signal(SIGINT, nfs_pgo_on_signal);
        std::thread([] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(30));
                __llvm_profile_write_file();
            }
        }).detach();
        std::fprintf(stderr, "nfs: PGO instrumented build: profile written every 30 s and on SIGTERM\n");
    }
} g_nfs_pgo_writer;
} // namespace
#endif
