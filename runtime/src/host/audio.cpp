#include "host/audio.h"
#if defined(NFS_HAVE_AFTEN)
#include "host/ac3_out.h"
#endif

#include <SDL3/SDL.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace cafe::host {
namespace {

SDL_AudioStream* g_stream = nullptr;
float g_volume = 1.0f; // TTT2_AUDIO_VOLUME, percent
// NFS_SURROUND=1: 5.1 PCM (SDL downmixes on stereo devices); =ac3: Dolby Digital 5.1 bitstream where a device
// takes it (host/ac3_out.h), else 5.1 PCM.
const bool g_ac3_mode = [] {
    const char* e = std::getenv("NFS_SURROUND");
    return e != nullptr && std::strcmp(e, "ac3") == 0;
}();
const uint32_t g_channels = [] {
    const char* e = std::getenv("NFS_SURROUND");
    return (e != nullptr && (e[0] == '1' || std::strcmp(e, "ac3") == 0)) ? 6u : 2u;
}();
bool g_ac3_out = false; // the AC-3 device is running: SDL output stays closed

// TTT2_AUDIO_DUMP: 16-bit stereo WAV; the header's sizes are rewritten
// every second so a run that is killed still leaves a valid file.
std::mutex g_dump_mutex;
FILE* g_dump = nullptr;
uint32_t g_dump_frames = 0;

void put_le(uint8_t* p, uint32_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}

void write_wav_header() {
    uint8_t h[44];
    const uint32_t data = g_dump_frames * 4;
    std::memcpy(h, "RIFF", 4);
    put_le(h + 4, 36 + data, 4);
    std::memcpy(h + 8, "WAVEfmt ", 8);
    put_le(h + 16, 16, 4);
    put_le(h + 20, 1, 2); // PCM
    put_le(h + 22, 2, 2);
    put_le(h + 24, kAudioRate, 4);
    put_le(h + 28, kAudioRate * 4, 4);
    put_le(h + 32, 4, 2);
    put_le(h + 34, 16, 2);
    std::memcpy(h + 36, "data", 4);
    put_le(h + 40, data, 4);
    std::fseek(g_dump, 0, SEEK_SET);
    std::fwrite(h, 1, sizeof h, g_dump);
    std::fseek(g_dump, 0, SEEK_END);
}

void dump(const float* frames, uint32_t count) {
    std::lock_guard lock(g_dump_mutex);
    int16_t samples[2 * 512];
    for (uint32_t done = 0; done < count;) {
        const uint32_t n = std::min<uint32_t>(count - done, 512);
        for (uint32_t i = 0; i < 2 * n; ++i) {
            const float* f = frames + (done + i / 2) * g_channels;
            float v = f[i & 1];
            // ITU-R BS.775 normalized 5.1 -> stereo folddown (avoids clipping loud 5.1 peaks and retains LFE).
            if (g_channels == 6) v = 0.5858f * (v + 0.7071f * (f[2] + f[4 + (i & 1)]) + 0.5f * f[3]);
            const float s = v * 32768.0f;
            samples[i] = static_cast<int16_t>(s >= 32767.0f ? 32767 : s <= -32768.0f ? -32768 : s);
        }
        std::fwrite(samples, 4, n, g_dump);
        const uint32_t before = g_dump_frames / kAudioRate;
        g_dump_frames += n;
        if (g_dump_frames / kAudioRate != before) {
            write_wav_header();
            std::fflush(g_dump);
        }
        done += n;
    }
}

} // namespace

void open_audio() {
    if (const char* path = std::getenv("TTT2_AUDIO_DUMP")) {
        g_dump = std::fopen(path, "wb");
        if (g_dump) write_wav_header();
        else std::fprintf(stderr, "ttt2: audio: cannot write %s\n", path);
    }
    if (const char* volume = std::getenv("TTT2_AUDIO_VOLUME")) {
        g_volume = std::clamp(static_cast<float>(std::atof(volume)) / 100.0f, 0.0f, 1.0f);
    }
    if (const char* setting = std::getenv("TTT2_AUDIO"); setting && std::strcmp(setting, "0") == 0) return;
#if defined(NFS_HAVE_AFTEN)
    if (g_ac3_mode && (g_ac3_out = ac3::open())) return;
#else
    if (g_ac3_mode) std::fprintf(stderr, "nfs: ac3: built without the Aften encoder; using 5.1 PCM%c", 10);
#endif
    // Without a window there is no event loop to act on SDL's quit event:
    // leave SIGINT/SIGTERM to their default action.
    if (SDL_WasInit(0) == 0) SDL_SetHint(SDL_HINT_NO_SIGNAL_HANDLERS, "1");
    if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
        std::fprintf(stderr, "ttt2: audio: %s; no sound\n", SDL_GetError());
        return;
    }
    const SDL_AudioSpec spec{SDL_AUDIO_F32, static_cast<int>(g_channels), static_cast<int>(kAudioRate)};
    g_stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, nullptr, nullptr);
    if (g_stream == nullptr) {
        std::fprintf(stderr, "ttt2: audio: %s; no sound\n", SDL_GetError());
        return;
    }
    SDL_ResumeAudioStreamDevice(g_stream);
    std::fprintf(stderr, "ttt2: audio: %s\n", SDL_GetAudioDeviceName(SDL_GetAudioStreamDevice(g_stream)));
    if (g_channels == 6) {
        SDL_AudioSpec dev{};
        SDL_GetAudioDeviceFormat(SDL_GetAudioStreamDevice(g_stream), &dev, nullptr);
        std::fprintf(stderr, "nfs: surround: game mixes 5.1, device has %d channels%s\n", dev.channels,
                     dev.channels < 6 ? " (SDL downmixes; set the HDMI output to 5.1 in Audio MIDI Setup / Windows Sound)" : "");
    }
}

void close_audio() {
#if defined(NFS_HAVE_AFTEN)
    if (g_ac3_mode) ac3::close();
#endif
}

bool audio_device_active() {
#if defined(NFS_HAVE_AFTEN)
    if (g_ac3_out) return ac3::device_active();
#endif
    return g_stream != nullptr;
}
uint32_t audio_channels() { return g_channels; }

void queue_audio(const float* frames, uint32_t count) {
#if defined(NFS_HAVE_AFTEN)
    if (g_ac3_mode) ac3::queue(frames, count, g_volume); // the bitstream device, and/or NFS_AC3_DUMP
#endif
    if (g_stream) {
        // A stalled device: drop the backlog rather than let it grow.
        const uint32_t queued = queued_audio_frames();
        if (queued > kAudioRate / 4) {
            std::fprintf(stderr, "ttt2: audio: output backlog over 250 ms, dropped\n");
            SDL_ClearAudioStream(g_stream);
        } else if (queued < count) {
            // About to run dry: refill to the target with silence.
            static const float silence[6 * kAudioQueueTarget] = {};
            SDL_PutAudioStreamData(g_stream, silence, static_cast<int>((kAudioQueueTarget - queued) * g_channels * sizeof(float)));
        }
        if (g_volume == 1.0f) {
            SDL_PutAudioStreamData(g_stream, frames, static_cast<int>(count * g_channels * sizeof(float)));
        } else {
            float scaled[6 * 512];
            for (uint32_t done = 0; done < count;) {
                const uint32_t n = std::min<uint32_t>(count - done, 512);
                for (uint32_t i = 0; i < g_channels * n; ++i) scaled[i] = frames[g_channels * done + i] * g_volume;
                SDL_PutAudioStreamData(g_stream, scaled, static_cast<int>(n * g_channels * sizeof(float)));
                done += n;
            }
        }
    }
    if (g_dump) dump(frames, count);
}

uint32_t queued_audio_frames() {
#if defined(NFS_HAVE_AFTEN)
    if (g_ac3_out) return ac3::queued_frames();
#endif
    if (g_stream == nullptr) return 0;
    const int bytes = SDL_GetAudioStreamQueued(g_stream);
    return bytes > 0 ? static_cast<uint32_t>(bytes) / (g_channels * sizeof(float)) : 0;
}

} // namespace cafe::host
