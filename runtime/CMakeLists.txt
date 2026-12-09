set(TTT2_INSTALL_SOURCE src/install.cpp)
if(NOT WIN32 AND NOT APPLE) # macOS: CommonCrypto (host/digest.h)
    find_package(OpenSSL 3 REQUIRED COMPONENTS Crypto)
endif()
find_package(ZLIB REQUIRED)

# Linked as objects, not an archive: strong import implementations here must
# replace the weak defaults in the generated imports.cpp, and the export
# registrations must not be dropped by the linker.
add_library(cafe_runtime OBJECT
    src/memory.cpp
    src/loader.cpp
    src/dispatch.cpp
    src/diagnostics.cpp
    src/exports.cpp
    src/sysmem.cpp
    src/os/thread.cpp
    src/os/sync.cpp
    src/os/alarm.cpp
    src/os/heap.cpp
    src/os/dynload.cpp
    src/os/coreinit_misc.cpp
    src/os/guest_format.cpp
    src/os/nn_services.cpp
    src/os/proc_ui.cpp
    src/os/system_config.cpp
    src/os/input.cpp
    src/os/fs.cpp
    src/os/ax.cpp
    src/os/snd_user.cpp
    src/os/network.cpp
    src/os/swkbd.cpp
    src/os/erreula.cpp
    src/os/dmae.cpp
    src/os/hardware.cpp
    src/vfs.cpp
    src/wua.cpp
    ${TTT2_INSTALL_SOURCE}
    src/gpu/command_processor.cpp
    src/gpu/display.cpp
    src/gpu/looks.cpp
    src/gpu/null_backend.cpp
    src/gpu/overlay.cpp
    src/gpu/replacements.cpp
    src/gpu/shader_dump.cpp
    src/gpu/tiling.cpp
    src/gpu/vulkan/context.cpp
    src/gpu/vulkan/draw.cpp
    src/gpu/vulkan/formats.cpp
    src/gpu/vulkan/interpolate.cpp
    src/gpu/vulkan/overlay.cpp
    src/gpu/vulkan/present.cpp
    src/gpu/vulkan/png.cpp
    src/gpu/vulkan/renderer.cpp
    src/gpu/vulkan/shadows.cpp
    src/gpu/vulkan/targets.cpp
    src/gpu/vulkan/textures.cpp
    src/host/audio.cpp
    src/host/display_settings.cpp
    src/host/game_settings.cpp
    src/host/keymap.cpp
    src/host/window.cpp
    src/gx2/cbpool.cpp
    src/gx2/display.cpp
    src/gx2/draw.cpp
    src/gx2/format.cpp
    src/gx2/gx2r.cpp
    src/gx2/registers.cpp
    src/gx2/shader.cpp
    src/gx2/state.cpp
    src/gx2/surface.cpp
    src/gx2/texture.cpp
    )
if(NOT NFS_PROBE)
  target_sources(cafe_runtime PRIVATE
    src/title/fight_camera.cpp
    src/title/giant_body.cpp
    src/title/framedata.cpp
    src/title/gauge.cpp
    src/title/input_delay.cpp
    src/title/paint.cpp
    src/title/player_name.cpp
    src/title/controllers.cpp
    src/title/practice.cpp
    src/title/presentation.cpp
    src/title/roster.cpp
    src/title/solo_ghost.cpp
    src/title/warp.cpp)
endif()
target_include_directories(cafe_runtime PUBLIC include PRIVATE src)
target_compile_features(cafe_runtime PUBLIC cxx_std_20)
find_package(Vulkan REQUIRED)
find_package(SDL3 REQUIRED CONFIG)
# GLSL -> SPIR-V at run time.
if(WIN32)
    target_include_directories(cafe_runtime PRIVATE ${CMAKE_SOURCE_DIR}/third_party/shaderc/libshaderc/include)
    target_link_libraries(cafe_runtime PUBLIC bcrypt winpthread ole32 shell32 uuid)
else()
    find_library(SHADERC_LIBRARY NAMES shaderc_shared REQUIRED HINTS $ENV{VULKAN_SDK}/lib)
    if(NOT APPLE)
        target_link_libraries(cafe_runtime PUBLIC OpenSSL::Crypto)
    else()
        enable_language(OBJCXX)
        target_sources(cafe_runtime PRIVATE src/gpu/vulkan/metalfx.mm)
        target_sources(cafe_runtime PRIVATE src/gpu/vulkan/metal_present.mm)
        target_sources(cafe_runtime PRIVATE src/gpu/metal/renderer.mm)
        set_source_files_properties(src/gpu/metal/renderer.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
        set_source_files_properties(src/gpu/vulkan/metal_present.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
        set_source_files_properties(src/gpu/vulkan/metalfx.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
        target_link_libraries(cafe_runtime PUBLIC
            "-framework Metal" "-framework MetalFX" "-framework QuartzCore" "-framework AppKit")
        # SPIRV-Cross (static libraries + headers) for the native Metal renderer: the Vulkan SDKs, else Homebrews.
        set(NFS_SPIRV_CROSS_ROOT "$ENV{VULKAN_SDK}" CACHE PATH "SPIRV-Cross install (lib/libspirv-cross-*.a, include/)")
        if(NOT EXISTS "${NFS_SPIRV_CROSS_ROOT}/lib/libspirv-cross-msl.a")
            execute_process(COMMAND brew --prefix spirv-cross OUTPUT_VARIABLE _nfs_brew_sc OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
            if(EXISTS "${_nfs_brew_sc}/lib/libspirv-cross-msl.a")
                set(NFS_SPIRV_CROSS_ROOT "${_nfs_brew_sc}" CACHE PATH "" FORCE)
            endif()
        endif()
        if(NOT EXISTS "${NFS_SPIRV_CROSS_ROOT}/lib/libspirv-cross-msl.a")
            message(FATAL_ERROR "SPIRV-Cross not found: set VULKAN_SDK or -DNFS_SPIRV_CROSS_ROOT=<prefix> (brew install spirv-cross)")
        endif()
        target_include_directories(cafe_runtime PRIVATE "${NFS_SPIRV_CROSS_ROOT}/include")
        foreach(_nfs_sc c msl glsl hlsl cpp reflect util core)
            target_link_libraries(cafe_runtime PUBLIC "${NFS_SPIRV_CROSS_ROOT}/lib/libspirv-cross-${_nfs_sc}.a")
        endforeach()
    endif()
endif()
target_link_libraries(cafe_runtime PUBLIC cafe_rpx cafe_title ZArchive::zarchive amd_addrlib cafe_latte
    Vulkan::Vulkan SDL3::SDL3 ${SHADERC_LIBRARY})
# NFS: Dolby Digital 5.1 output (NFS_SURROUND=ac3) with the vendored Aften encoder (tools/wiiu/aften, LGPL 2.1).
set(NFS_AFTEN_DIR ${CMAKE_SOURCE_DIR}/../aften)
if(EXISTS ${NFS_AFTEN_DIR}/libaften/a52enc.c)
    add_library(nfs_aften STATIC
        ${NFS_AFTEN_DIR}/libaften/a52enc.c ${NFS_AFTEN_DIR}/libaften/bitalloc.c ${NFS_AFTEN_DIR}/libaften/bitio.c
        ${NFS_AFTEN_DIR}/libaften/crc.c ${NFS_AFTEN_DIR}/libaften/dynrng.c ${NFS_AFTEN_DIR}/libaften/window.c
        ${NFS_AFTEN_DIR}/libaften/mdct.c ${NFS_AFTEN_DIR}/libaften/exponent.c ${NFS_AFTEN_DIR}/libaften/filter.c
        ${NFS_AFTEN_DIR}/libaften/util.c)
    target_include_directories(nfs_aften PUBLIC ${NFS_AFTEN_DIR}/libaften PRIVATE ${NFS_AFTEN_DIR})
    target_compile_definitions(nfs_aften PRIVATE HAVE_CONFIG_H PUBLIC AFTEN_STATIC)
    target_compile_options(nfs_aften PRIVATE -O2 -w)
    target_sources(cafe_runtime PRIVATE src/host/ac3_out.cpp)
    target_compile_definitions(cafe_runtime PRIVATE NFS_HAVE_AFTEN)
    target_link_libraries(cafe_runtime PUBLIC nfs_aften)
    if(APPLE)
        target_link_libraries(cafe_runtime PUBLIC "-framework CoreAudio" "-framework CoreFoundation")
    endif()
endif()
# Vulkan structures are initialised with only their sType.
target_compile_options(cafe_runtime PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)

# The title's file formats and the pictures and texts made from them
# (title/): no runtime, so tests use them on synthetic data.
add_library(cafe_title STATIC
    src/title/archive.cpp
    src/title/command_list.cpp
    src/title/draw.cpp
    src/title/font.cpp
    src/title/image.cpp
    src/title/item_names.cpp
    src/title/language.cpp
    src/title/lettering.cpp
    src/title/menudata.cpp
    src/title/pictures.cpp
    src/title/polish_pictures.cpp
    src/title/subtitles.cpp
    src/title/text.cpp
    src/title/title_screen.cpp)
target_include_directories(cafe_title PUBLIC src)
target_compile_features(cafe_title PUBLIC cxx_std_20)
target_link_libraries(cafe_title PUBLIC ZLIB::ZLIB)
target_compile_options(cafe_title PRIVATE -Wall -Wextra -Wpedantic)

# Latte shader decoding and translation, shared by the runtime and tools.
add_library(cafe_latte STATIC
    src/latte/isa.cpp
    src/latte/decode.cpp
    src/latte/disassemble.cpp
    src/latte/environment.cpp
    src/latte/translate.cpp)
target_include_directories(cafe_latte PUBLIC src)
target_compile_features(cafe_latte PUBLIC cxx_std_20)
target_compile_options(cafe_latte PRIVATE -Wall -Wextra -Wpedantic)

add_executable(cafe-shader src/latte/cafe_shader_main.cpp)
target_link_libraries(cafe-shader PRIVATE cafe_latte ${SHADERC_LIBRARY})
target_compile_options(cafe-shader PRIVATE -Wall -Wextra -Wpedantic)
