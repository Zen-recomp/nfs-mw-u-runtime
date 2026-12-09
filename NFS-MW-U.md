# Need for Speed: Most Wanted U (2012), Wii U runtime fork

This is the engine code of the native Mac port at
[Zen-recomp/Need.for.Speed.Most.Wanted.U-Zen](https://github.com/Zen-recomp/Need.for.Speed.Most.Wanted.U-Zen)
(installer, launcher and instructions live there).

It is a fork of [Golden-Fist-Launcher](https://github.com/Petexy/Golden-Fist-Launcher) by Petexy / Linexy
(MIT), the Wii U static recompiler and runtime made for Tekken Tag Tournament 2. The port's changes sit on top
of upstream as one commit per area, so each part can be read and reviewed on its own:

| Area | Where |
|---|---|
| Build for macOS / Apple Silicon, recompiler fixes | `CMakeLists.txt`, `recomp/`, `runtime/include/cafe/ppc_ops.h` |
| Cafe OS services, multi-core guest locking | `runtime/src/os/`, `wua.cpp`, `nfs_zlib.cpp` |
| GX2, command processor, Latte shader translation | `runtime/src/gx2/`, `gpu/command_processor.cpp`, `latte/` |
| Vulkan renderer fixes (Windows/Linux), first Mac path | `runtime/src/gpu/vulkan/` |
| **Native Metal renderer** | `runtime/src/gpu/metal/renderer.mm` |
| Audio, Dolby 5.1, H.264 movies | `host/audio.cpp`, `host/ac3_out.cpp`, `nfs_h264.cpp` |
| Window, keyboard, controllers | `host/window.cpp`, `nfs_analog.cpp` |
| Widescreen/ultrawide camera, True 60 | `nfs_aspect.cpp` |
| Diagnostics (off by default) | `nfs_diag_*.cpp` |

No game code or data is here: the installer translates your own copy of the game on your Mac.
The intermediate commits are split for reading; only the branch tip is built and tested.
