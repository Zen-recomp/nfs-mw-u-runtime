// NFS_PGO=generate builds (CMakeLists.txt): write the profile when the game is stopped.
// The game is normally stopped by a signal, not a clean exit, so the profile runtime's
// atexit writer would not run: SIGTERM/SIGINT write it once (a single writer: a large
// profile takes seconds; trun.sh GRACE=60 waits for it) and exit. Other builds: nothing.
#ifdef NFS_PGO_GENERATE
#include <atomic>
#include <csignal>
#include <cstdio>
#include <unistd.h>

extern "C" int __llvm_profile_write_file(void);

namespace {
std::atomic<bool> g_nfs_pgo_writing{false};

void nfs_pgo_on_signal(int) {
    if (!g_nfs_pgo_writing.exchange(true)) __llvm_profile_write_file(); // (not async-signal-safe; a measuring build)
    _exit(0);
}

struct NfsPgoWriter {
    NfsPgoWriter() {
        std::signal(SIGTERM, nfs_pgo_on_signal);
        std::signal(SIGINT, nfs_pgo_on_signal);
        std::fprintf(stderr, "nfs: PGO instrumented build: profile written on SIGTERM/SIGINT\n");
    }
} g_nfs_pgo_writer;
} // namespace
#endif
