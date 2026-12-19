cmake_minimum_required(VERSION 3.20)
project(ttt2_recomp_tools LANGUAGES C CXX)

option(TTT2_WINDOWS_RUNTIME "Build experimental native Windows game runtime" OFF)
option(TTT2_TOOLS_ONLY "Build portable RPX/recompiler tools without the game runtime" OFF)
# Only the launcher's interface (launcher/ui), on Linux or Windows, nothing of
# the game or its tools: the Windows release .exe cross-built on Linux
# (launcher/windows/make_launcher_exe.py, cmake/toolchain-mingw64.cmake).
option(TTT2_LAUNCHER_ONLY "Build only the launcher's interface programs" OFF)
if(TTT2_LAUNCHER_ONLY)
    enable_testing()
    add_subdirectory(launcher)
    return()
endif()
if(TTT2_TOOLS_ONLY)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    include(FetchContent)
    set(ZLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(zlib URL https://zlib.net/fossils/zlib-1.3.1.tar.gz
        URL_HASH SHA256=9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23)
    FetchContent_MakeAvailable(zlib)
    if(NOT TARGET ZLIB::ZLIB)
        add_library(ZLIB::ZLIB ALIAS zlibstatic)
    endif()
    set(ZLIB_FOUND TRUE)
    set(ZLIB_INCLUDE_DIR "${zlib_SOURCE_DIR};${zlib_BINARY_DIR}")
    set(ZLIB_LIBRARY zlibstatic)
    set(ZSTD_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
    set(ZSTD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(ZSTD_BUILD_SHARED OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(zstd URL https://github.com/facebook/zstd/archive/refs/tags/v1.5.7.tar.gz
        URL_HASH SHA256=37d7284556b20954e56e1ca85b80226768902e2edabd3b649e9e72c0c9012ee3
        SOURCE_SUBDIR build/cmake)
    FetchContent_MakeAvailable(zstd)
    add_library(windows_zarchive STATIC third_party/ZArchive/src/zarchivereader.cpp
        third_party/ZArchive/src/zarchivewriter.cpp
        third_party/ZArchive/src/sha_256.c)
    target_include_directories(windows_zarchive PUBLIC third_party/ZArchive/include)
    target_compile_features(windows_zarchive PUBLIC cxx_std_20)
    target_link_libraries(windows_zarchive PRIVATE libzstd_static)
    # ZArchive's writer calls malloc and free without <cstdlib>, which newer
    # libc++ (MSYS2's CLANG64 since November 2026) no longer brings in through
    # its other headers.
    set_source_files_properties(third_party/ZArchive/src/zarchivewriter.cpp
        PROPERTIES COMPILE_OPTIONS "-include;cstdlib")
    if(WIN32)
        add_executable(wua_extract tools/wua_extract_windows.cpp)
        target_link_libraries(wua_extract PRIVATE windows_zarchive)
    endif()
    add_subdirectory(recomp)
    if(WIN32)
        file(GLOB WINDOWS_OS_SOURCES CONFIGURE_DEPENDS runtime/src/os/*.cpp)
        add_library(windows_runtime_core OBJECT ${WINDOWS_OS_SOURCES}
            runtime/src/memory.cpp runtime/src/diagnostics.cpp runtime/src/dispatch.cpp
            runtime/src/exports.cpp runtime/src/sysmem.cpp runtime/src/vfs.cpp runtime/src/wua.cpp)
        target_include_directories(windows_runtime_core PRIVATE runtime/include runtime/src recomp/src
            third_party/ZArchive/include)
        target_compile_features(windows_runtime_core PRIVATE cxx_std_20)
        target_compile_options(windows_runtime_core PRIVATE -march=x86-64-v3)
        add_executable(ttt2-play WIN32 tools/windows_launcher.cpp)
        target_compile_features(ttt2-play PRIVATE cxx_std_20)
        target_link_options(ttt2-play PRIVATE -municode -static)
        enable_testing()
        add_subdirectory(launcher/windows)
        set(SDL3_DIR "${CMAKE_SOURCE_DIR}/third_party/windows/SDL3-3.4.18/x86_64-w64-mingw32/lib/cmake/SDL3")
        find_package(SDL3 REQUIRED CONFIG)
        add_executable(windows_installer_driver tests/windows_installer_driver.cpp
            runtime/src/wua.cpp runtime/src/gpu/vulkan/png.cpp)
        target_include_directories(windows_installer_driver PRIVATE runtime/include runtime/src)
        target_compile_features(windows_installer_driver PRIVATE cxx_std_20)
        target_link_libraries(windows_installer_driver PRIVATE windows_zarchive SDL3::SDL3 bcrypt ole32 shell32 uuid)
        add_custom_command(TARGET windows_installer_driver POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:SDL3::SDL3-shared> $<TARGET_FILE_DIR:windows_installer_driver>)
        # The launcher's new interface on this SDL3 (its DLL beside the programs), with its logic (launcher/core's
        # portable part and launcher/model).
        add_subdirectory(launcher/core)
        add_subdirectory(launcher/model)
        add_subdirectory(launcher/backend)
        add_subdirectory(launcher/ui)
        # C1: the target ttt2-launcher a player's Set Up Game builds (tools/build_windows_*.ps1) is the native
        # launcher on this SDL3 DLL (launcher/app); the Tk window's starter (launcher/windows/entry.cpp) is
        # ttt2-launcher-classic.
        add_subdirectory(launcher/app)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        add_test(NAME windows_installer_test COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/windows_installer_test.py $<TARGET_FILE:windows_installer_driver>)

        add_executable(windows_host_smoke tests/windows_host_smoke.cpp)
        target_include_directories(windows_host_smoke PRIVATE runtime/src)
        target_compile_features(windows_host_smoke PRIVATE cxx_std_20)
        target_link_libraries(windows_host_smoke PRIVATE winpthread bcrypt)
        add_test(NAME windows_host_smoke COMMAND windows_host_smoke)
        add_executable(windows_vfs_smoke tests/windows_vfs_smoke.cpp runtime/src/vfs.cpp
            runtime/src/wua.cpp runtime/src/title/archive.cpp)
        target_include_directories(windows_vfs_smoke PRIVATE runtime/include runtime/src)
        target_compile_features(windows_vfs_smoke PRIVATE cxx_std_20)
        target_link_libraries(windows_vfs_smoke PRIVATE windows_zarchive ZLIB::ZLIB)
        add_test(NAME windows_vfs_smoke COMMAND windows_vfs_smoke)
        add_executable(windows_memory_smoke tests/windows_memory_smoke.cpp runtime/src/memory.cpp)
        target_include_directories(windows_memory_smoke PRIVATE runtime/include)
        target_compile_features(windows_memory_smoke PRIVATE cxx_std_20)
        add_test(NAME windows_memory_smoke COMMAND windows_memory_smoke)
    endif()
    if(TTT2_WINDOWS_RUNTIME)
        include(cmake/WindowsRuntime.cmake)
    endif()
    if(WIN32)
        # Every test above as one target (each is named after its program), so
        # the setup scripts build all that ctest runs: none is left "Not Run".
        add_custom_target(windows_checks)
        get_property(windows_tests DIRECTORY PROPERTY TESTS)
        foreach(windows_test IN LISTS windows_tests)
            if(TARGET ${windows_test})
                add_dependencies(windows_checks ${windows_test})
            endif()
        endforeach()
    endif()
    return()
endif()

if(NOT UNIX)
    message(FATAL_ERROR "The safe extraction utility currently requires a POSIX host.")
endif()

add_subdirectory(third_party/ZArchive EXCLUDE_FROM_ALL)

# AMD's surface address library (MIT), in its R600 variant for the Wii U GPU:
# GX2 surface layouts must match the console's exactly.
set(ADDRLIB_DIR ${CMAKE_SOURCE_DIR}/third_party/addrlib)
add_library(amd_addrlib STATIC EXCLUDE_FROM_ALL
    ${ADDRLIB_DIR}/src/addrinterface.cpp
    ${ADDRLIB_DIR}/src/core/addrelemlib.cpp
    ${ADDRLIB_DIR}/src/core/addrlib.cpp
    ${ADDRLIB_DIR}/src/core/addrobject.cpp
    ${ADDRLIB_DIR}/src/r600/r600addrlib.cpp)
target_include_directories(amd_addrlib SYSTEM PUBLIC ${ADDRLIB_DIR}/include)
target_include_directories(amd_addrlib PRIVATE ${ADDRLIB_DIR}/src)
target_compile_features(amd_addrlib PRIVATE cxx_std_17)
target_compile_options(amd_addrlib PRIVATE -w)

add_executable(wua_extract tools/wua_extract.cpp)
target_compile_features(wua_extract PRIVATE cxx_std_20)
target_link_libraries(wua_extract PRIVATE ZArchive::zarchive)
target_compile_options(wua_extract PRIVATE -Wall -Wextra -Wpedantic)

# Function-level PowerPC -> C++ recompiler for the standalone port.
add_subdirectory(recomp)
add_subdirectory(runtime)
enable_testing()
if(NOT APPLE) # (Linux-only tests; macOS port: NFS probe)
    add_subdirectory(tests)
endif()

# How the generated code is compiled, here and by the launcher's kit on the
# players' PCs (launcher/builder). Translated code is huge and flat: -O2
# compiles far faster than -O3 for the same result. FMA is required for exact
# fused multiply-add.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
    set(TTT2_GENERATED_OPTIONS -O2 -fno-exceptions -Wno-unused-label) # ARM64 has FMA natively
else()
    set(TTT2_GENERATED_OPTIONS -O2 -march=x86-64-v3 -fno-exceptions -Wno-unused-label)
endif()

# The port itself: runtime + code generated by cafe-recomp. Point
# TTT2_GENERATED_DIR at a cafe-recomp output directory to build it.
set(TTT2_GENERATED_DIR "" CACHE PATH "cafe-recomp output directory")
if(TTT2_GENERATED_DIR)
    include(${TTT2_GENERATED_DIR}/sources.cmake)
    add_library(ttt2_generated OBJECT ${CAFE_GENERATED_SOURCES})
    target_include_directories(ttt2_generated PRIVATE runtime/include)
    target_compile_features(ttt2_generated PRIVATE cxx_std_20)
    target_compile_options(ttt2_generated PRIVATE ${TTT2_GENERATED_OPTIONS})

    add_executable(ttt2 runtime/src/main.cpp)
    target_link_libraries(ttt2 PRIVATE cafe_runtime ttt2_generated)
    target_compile_options(ttt2 PRIVATE -Wall -Wextra -Wpedantic)
    if(NFS_PROBE) # NFS MW U on this runtime (docs/WIIU_STATUS.md): same additions as cmake/WindowsRuntime.cmake
        target_compile_definitions(ttt2 PRIVATE NFS_PROBE)
        file(GLOB NFS_PROBE_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/runtime/src/nfs_*.cpp)
        target_sources(ttt2 PRIVATE ${NFS_PROBE_SOURCES})
        target_include_directories(ttt2 PRIVATE runtime/src)
        file(GLOB NFS_H264BSD_SOURCES ${CMAKE_SOURCE_DIR}/../h264bsd/src/*.c)
        add_library(nfs_h264bsd STATIC ${NFS_H264BSD_SOURCES})
        target_include_directories(nfs_h264bsd PUBLIC ${CMAKE_SOURCE_DIR}/../h264bsd/src)
        target_compile_options(nfs_h264bsd PRIVATE -O2 -w)
        if(NOT TARGET ZLIB::ZLIB)
            find_package(ZLIB REQUIRED)
        endif()
        target_link_libraries(ttt2 PRIVATE nfs_h264bsd ZLIB::ZLIB)
    endif()
endif()

# Profile-guided optimisation (macOS/clang, opt-in, for measuring): NFS_PGO=generate builds an
# instrumented game that writes LLVM_PROFILE_FILE (default default.profraw) every 30 s and on SIGTERM
# (runtime/src/nfs_pgo.cpp); merge with `xcrun llvm-profdata merge -o nfs.profdata *.profraw`,
# then NFS_PGO=/path/nfs.profdata builds with the profile. Empty (default): no change.
set(NFS_PGO "" CACHE STRING "PGO: 'generate', or the path of a merged .profdata")
if(NFS_PGO AND TARGET ttt2)
    if(NFS_PGO STREQUAL "generate")
        set(NFS_PGO_FLAGS -fprofile-instr-generate)
        target_link_options(ttt2 PRIVATE -fprofile-instr-generate)
        target_compile_definitions(ttt2 PRIVATE NFS_PGO_GENERATE)
    else()
        set(NFS_PGO_FLAGS -fprofile-instr-use=${NFS_PGO} -Wno-profile-instr-out-of-date
            -Wno-profile-instr-unprofiled -Wno-profile-instr-missing)
    endif()
    foreach(t ttt2_generated cafe_runtime cafe_latte cafe_title ttt2)
        if(TARGET ${t})
            target_compile_options(${t} PRIVATE ${NFS_PGO_FLAGS})
        endif()
    endforeach()
    message(STATUS "NFS_PGO: ${NFS_PGO}")
endif()

# Native 60 build experiments (macOS/clang, opt-in, each off by default; measure one at a time on the M1):
#   NFS_CPU_TUNE=ON      -mcpu=apple-m1 for the game code and the runtime (M1 scheduling, LSE atomics)
#   NFS_THINLTO=ON       ThinLTO across the generated shards and the runtime (cross-file inlining)
#   NFS_ORDER_FILE=path  link order: the hottest functions first (mac_tests/profile.sh writes one)
option(NFS_CPU_TUNE "Tune generated code and runtime for apple-m1" OFF)
option(NFS_THINLTO "ThinLTO for generated code and runtime" OFF)
set(NFS_ORDER_FILE "" CACHE FILEPATH "Mach-O linker order file (hot functions first)")
if(TARGET ttt2)
    foreach(t ttt2_generated cafe_runtime cafe_latte cafe_title ttt2)
        if(TARGET ${t})
            if(NFS_CPU_TUNE)
                target_compile_options(${t} PRIVATE -mcpu=apple-m1)
            endif()
            if(NFS_THINLTO)
                target_compile_options(${t} PRIVATE -flto=thin)
            endif()
        endif()
    endforeach()
    if(NFS_THINLTO)
        target_link_options(ttt2 PRIVATE -flto=thin -Wl,-cache_path_lto,${CMAKE_BINARY_DIR}/lto-cache)
    endif()
    if(NFS_ORDER_FILE)
        target_link_options(ttt2 PRIVATE -Wl,-order_file,${NFS_ORDER_FILE})
    endif()
    message(STATUS "NFS build: CPU_TUNE=${NFS_CPU_TUNE} THINLTO=${NFS_THINLTO} ORDER_FILE=${NFS_ORDER_FILE}")
endif()

# Native 60 recompiler/codegen switches (opt-in, off by default):
#   NFS_DIRECT_CALLS=ON  non-weak definitions for unhooked guest functions (unlocks inlining on macOS)
#   NFS_NO_RETCHECK=ON   disable post-call PPC_CHECK_RETURN checks in generated code (PPC_CHECK_RETURNS=0)
#   NFS_FP_LEAN=ON       lean bit-exact FP helpers (cold/noinline rare paths) + dcbz pre-fence page check
option(NFS_DIRECT_CALLS "Direct (non-weak) definitions for unhooked guest functions" OFF)
option(NFS_NO_RETCHECK "Disable post-call PPC_CHECK_RETURN checks in generated code" OFF)
option(NFS_FP_LEAN "Lean bit-exact FP helpers and dcbz pre-fence check in ppc_ops.h" OFF)
if(TARGET ttt2)
    if(NFS_DIRECT_CALLS AND NOT NFS_PROBE)
        message(FATAL_ERROR "NFS_DIRECT_CALLS requires NFS_PROBE=ON (hook allowlist is for Hawaii.rpx)")
    endif()
    if(NFS_DIRECT_CALLS)
        target_compile_definitions(ttt2_generated PRIVATE NFS_DIRECT_CALLS=1)
        target_compile_definitions(ttt2 PRIVATE NFS_DIRECT_CALLS=1)
    endif()
    if(NFS_NO_RETCHECK)
        target_compile_definitions(ttt2_generated PRIVATE NFS_NO_RETCHECK=1 PPC_CHECK_RETURNS=0)
        target_compile_definitions(ttt2 PRIVATE NFS_NO_RETCHECK=1)
    endif()
    if(NFS_FP_LEAN)
        target_compile_definitions(ttt2_generated PRIVATE NFS_FP_LEAN=1)
        target_compile_definitions(ttt2 PRIVATE NFS_FP_LEAN=1)
    endif()
    if(NFS_DIRECT_CALLS OR NFS_NO_RETCHECK OR NFS_FP_LEAN)
        message(STATUS "NFS codegen: DIRECT_CALLS=${NFS_DIRECT_CALLS} NO_RETCHECK=${NFS_NO_RETCHECK} FP_LEAN=${NFS_FP_LEAN}")
    endif()
endif()

# The players' launcher (launcher/): builds the game program on the player's
# PC from their .wua, installs it and adds Tekken 7's characters.
if(NOT APPLE) # (the players' launcher is Linux/Windows; the macOS NFS port runs ttt2 directly)
    add_subdirectory(launcher)
endif()
