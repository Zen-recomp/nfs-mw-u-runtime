#pragma once

// NFS: NFS_SURROUND=ac3 — Dolby Digital 5.1 (AC-3, 640 kbps, Aften encoder) for soundbars and receivers that
// take only a bitstream (e.g. through a TV's ARC). Frames are wrapped as IEC 61937 bursts (one 6144-byte burst per
// 1536 samples, as FFmpeg's spdif muxer does) and written to an output that accepts AC-3:
//   macOS: a CoreAudio device whose output stream offers an AC-3 physical format, taken in exclusive (hog) mode
//          with mixing off (the same sequence as mpv's coreaudio_exclusive). NFS_AC3_DEVICE=<name part> picks one.
//   elsewhere / no such device: nothing here; the caller keeps 6-channel PCM through SDL.
// NFS_AC3_DUMP=<path> also writes the raw AC-3 stream to <path> and the IEC 61937 stream to <path>.spdif.

#include <cstdint>

namespace cafe::host::ac3 {

// Main thread, from open_audio(). True if a device now takes the bitstream (the caller then opens no SDL output).
bool open();
// Restores the CoreAudio device (physical format, mixing, hog mode) and closes dump files. Idempotent.
void close();
// True while the bitstream device is running.
bool device_active();
// 6-channel frames in SDL 5.1 order (FL FR FC LFE BL BR), [-1, 1], scaled by `volume`. AX thread.
void queue(const float* frames, uint32_t count, float volume);
// Frames queued ahead of the device (same meaning as host::queued_audio_frames).
uint32_t queued_frames();

} // namespace cafe::host::ac3
