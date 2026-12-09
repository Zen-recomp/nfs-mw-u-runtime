// NFS: Dolby Digital 5.1 output (NFS_SURROUND=ac3). See ac3_out.h.
#include "host/ac3_out.h"

#include "aften.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <CoreAudio/CoreAudio.h>
#include <unistd.h>
#endif

namespace cafe::host::ac3 {
namespace {

constexpr uint32_t kFrameSamples = 1536;          // A/52 frame
constexpr uint32_t kBurstBytes = kFrameSamples * 4; // IEC 61937 burst = 1536 stereo 16-bit frames
constexpr uint32_t kRingBytes = kBurstBytes * 32;   // ~1 s

// ---------------------------------------------------------------- encoder + IEC 61937 wrapper

AftenContext g_enc;
bool g_enc_ok = false;
int g_bitrate = 640;
bool g_big_endian = false;
float g_pcm[kFrameSamples * 6];
uint32_t g_fill = 0; // frames in g_pcm
FILE* g_dump_ac3 = nullptr;
FILE* g_dump_spdif = nullptr;
std::mutex g_dump_mu;
std::atomic<bool> g_closed{false};
#if defined(__APPLE__)
std::atomic<bool> g_mac_closing{false};
#endif
std::atomic<bool> g_device_dead{false};

// Single-producer (AX thread) / single-consumer (device thread) byte ring.
uint8_t g_ring[kRingBytes];
std::atomic<uint64_t> g_write{0}, g_read{0};
std::atomic<bool> g_active{false};
std::atomic<bool> g_drop{false};       // producer asks the consumer to skip the backlog (only the consumer moves g_read)
std::atomic<uint32_t> g_underruns{0};  // counted on the device thread, logged from the AX thread
std::atomic<bool> g_producing{false};   // the game has queued audio (before that the silent burst is not a gap)

uint32_t ring_used() { return static_cast<uint32_t>(g_write.load(std::memory_order_acquire) - g_read.load(std::memory_order_acquire)); }

void ring_put(const uint8_t* p, uint32_t n) {
    if (kRingBytes - ring_used() < n) return; // full: drop the burst (backlog check normally prevents this)
    uint64_t w = g_write.load(std::memory_order_relaxed);
    for (uint32_t i = 0; i < n;) {
        const uint32_t at = static_cast<uint32_t>(w % kRingBytes);
        const uint32_t k = std::min(n - i, kRingBytes - at);
        std::memcpy(g_ring + at, p + i, k);
        i += k;
        w += k;
    }
    g_write.store(w, std::memory_order_release);
}

// Bursts the pacing keeps queued beyond the one the device is taking (NFS_AC3_CUSHION, 1-6). The device takes a
// whole 32 ms burst per callback (fpp 1536), so 1 (the old value) left ~40 ms against an AX stall: 172 underruns
// in the first seconds of every Mac run plus drops in play (2026-12-07). 2 = +32 ms latency, half the gaps' odds.
uint32_t g_cushion = 2;
// A valid AC-3 burst of silence, played where the ring runs dry: the receiver keeps its Dolby lock instead of
// seeing the bitstream stop (zeros) and re-locking (the stutter at start-up on the tester's Samsung soundbar).
uint8_t g_silent[kBurstBytes];
std::atomic<bool> g_have_silent{false};
uint32_t g_silent_pos = 0; // device thread only: bytes of the silent burst played so far (0 = none in progress)

// Fills `n` bytes for the device: queued bursts, else the silent burst (whole, so a real burst never starts
// inside it), else zeros (IEC 61937 null data).
[[maybe_unused]] void ring_get(uint8_t* p, uint32_t n) {
    uint64_t r = g_read.load(std::memory_order_relaxed);
    // Drop backlog only on a whole-burst boundary so we never slice an in-flight AC-3 payload,
    // and keep the cushion queued so the drop itself does not cause an underrun next.
    if (g_drop.load(std::memory_order_acquire) && (r % kBurstBytes) == 0) {
        g_drop.store(false, std::memory_order_relaxed);
        const uint64_t w = g_write.load(std::memory_order_acquire);
        const uint64_t keep = uint64_t{kBurstBytes} * g_cushion;
        if (w > r + keep) {
            r = w - keep;
            g_read.store(r, std::memory_order_release);
        }
    }
    bool under = false;
    for (uint32_t done = 0; done < n;) {
        if (g_silent_pos != 0) {
            const uint32_t k = std::min(n - done, kBurstBytes - g_silent_pos);
            std::memcpy(p + done, g_silent + g_silent_pos, k);
            done += k;
            g_silent_pos = (g_silent_pos + k) % kBurstBytes;
            continue;
        }
        const uint64_t w = g_write.load(std::memory_order_acquire);
        const uint32_t avail = w > r ? static_cast<uint32_t>(w - r) : 0u;
        const uint32_t have = std::min(n - done, avail) & ~3u;
        if (have != 0) {
            for (uint32_t i = 0; i < have;) {
                const uint32_t at = static_cast<uint32_t>(r % kRingBytes);
                const uint32_t k = std::min(have - i, kRingBytes - at);
                std::memcpy(p + done + i, g_ring + at, k);
                i += k;
                r += k;
            }
            done += have;
            continue;
        }
        under = true;
        if (g_have_silent.load(std::memory_order_acquire) && (r % kBurstBytes) == 0) {
            const uint32_t k = std::min(n - done, kBurstBytes);
            std::memcpy(p + done, g_silent, k);
            done += k;
            g_silent_pos = k % kBurstBytes;
            continue;
        }
        std::memset(p + done, 0, n - done);
        break;
    }
    g_read.store(r, std::memory_order_release);
    if (under && g_producing.load(std::memory_order_relaxed)) {
        g_underruns.fetch_add(1, std::memory_order_relaxed); // no stdio on the real-time thread
    }
}

bool init_encoder() {
    aften_set_defaults(&g_enc);
    g_enc.channels = 6;
    g_enc.samplerate = 48000;
    g_enc.acmod = A52_ACMOD_3_2;
    g_enc.lfe = 1;
    g_enc.sample_format = A52_SAMPLE_FMT_FLT;
    g_bitrate = 640;
    if (const char* b = std::getenv("NFS_AC3_BITRATE"); b != nullptr && b[0] != '\0') {
        const int req = std::atoi(b);
        static constexpr int kValid51[] = {192, 224, 256, 320, 384, 448, 512, 576, 640};
        for (int v : kValid51) {
            if (req == v) { g_bitrate = v; break; }
        }
    }
    g_enc.params.bitrate = g_bitrate;
    const char* lfe_f = std::getenv("NFS_AC3_LFE_FILTER");
    // Aften's 120 Hz LFE low-pass halves the game's frame rate on the M1 (13.5 vs 30 fps, 2026-12-07); soundbars low-pass LFE anyway.
    g_enc.params.use_lfe_filter = (lfe_f != nullptr && lfe_f[0] == '1') ? 1 : 0;
    g_enc.verbose = 0;
    if (aften_encode_init(&g_enc) != 0) {
        std::fprintf(stderr, "nfs: ac3: encoder init failed\n");
        return false;
    }
    return true;
}

// Encodes the full g_pcm frame, wraps it and hands the burst on.
// `capture`: keep the burst there instead of queueing it (the silent burst played on underruns).
void encode_frame(bool force_ring = false, uint8_t* capture = nullptr) {
    aften_remap_wav_to_a52(g_pcm, kFrameSamples, 6, A52_SAMPLE_FMT_FLT, A52_ACMOD_3_2); // FL FR FC LFE BL BR -> A/52
    uint8_t frame[A52_MAX_CODED_FRAME_SIZE];
    const int bytes = aften_encode_frame(&g_enc, frame, g_pcm);
    if (bytes <= 0) return; // first call primes the encoder's delay line
    if (bytes > static_cast<int>(kBurstBytes) - 8) return; // cannot happen at 640 kbps (2560 bytes); never overflow
    if (g_dump_ac3 && !force_ring) {
        std::lock_guard<std::mutex> dl(g_dump_mu);
        if (g_dump_ac3) std::fwrite(frame, 1, static_cast<size_t>(bytes), g_dump_ac3);
    }
    // IEC 61937 burst: Pa Pb Pc Pd + A/52 payload + zero padding to 6144 bytes (16-bit LE or BE to match stream).
    uint8_t burst[kBurstBytes] = {};
    const uint16_t pc = static_cast<uint16_t>(0x01 | ((frame[5] & 7) << 8)); // data type AC-3 | bitstream mode
    const uint16_t pd = static_cast<uint16_t>(((bytes + 1) & ~1) * 8);       // payload length in bits
    const uint16_t head[4] = {0xF872, 0x4E1F, pc, pd};
    if (g_big_endian) {
        for (int i = 0; i < 4; ++i) {
            burst[2 * i] = static_cast<uint8_t>(head[i] >> 8);
            burst[2 * i + 1] = static_cast<uint8_t>(head[i]);
        }
        std::memcpy(burst + 8, frame, static_cast<size_t>(bytes));
    } else {
        for (int i = 0; i < 4; ++i) {
            burst[2 * i] = static_cast<uint8_t>(head[i]);
            burst[2 * i + 1] = static_cast<uint8_t>(head[i] >> 8);
        }
        for (int i = 0; i + 1 < bytes; i += 2) { // A/52 frames are whole 16-bit words
            burst[8 + i] = frame[i + 1];
            burst[8 + i + 1] = frame[i];
        }
    }
    if (g_dump_spdif && !force_ring) {
        std::lock_guard<std::mutex> dl(g_dump_mu);
        if (g_dump_spdif) std::fwrite(burst, 1, sizeof burst, g_dump_spdif);
    }
    if (capture != nullptr) { std::memcpy(capture, burst, sizeof burst); return; }
    if (force_ring || g_active.load(std::memory_order_relaxed)) ring_put(burst, sizeof burst);
}

// ---------------------------------------------------------------- macOS: CoreAudio exclusive AC-3

#if defined(__APPLE__)
AudioDeviceID g_dev = kAudioObjectUnknown;
AudioStreamID g_stream = kAudioObjectUnknown;
UInt32 g_stream_idx = 0;
AudioStreamBasicDescription g_orig_fmt{};
Float64 g_orig_rate = 0.0;
bool g_rate_changed = false;
bool g_mixing_changed = false;
bool g_alive_listener = false;
AudioObjectPropertyScope g_hog_scope = kAudioObjectPropertyScopeOutput;
pid_t g_hog = -1;
AudioDeviceIOProcID g_proc = nullptr;

AudioObjectPropertyAddress addr(AudioObjectPropertySelector s,
                                AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal) {
    return {s, scope, kAudioObjectPropertyElementMain};
}

template <class T> std::vector<T> get_array(AudioObjectID o, AudioObjectPropertySelector s,
                                            AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal) {
    const auto a = addr(s, scope);
    UInt32 size = 0;
    if (AudioObjectGetPropertyDataSize(o, &a, 0, nullptr, &size) != noErr || size == 0) return {};
    std::vector<T> v(size / sizeof(T));
    if (AudioObjectGetPropertyData(o, &a, 0, nullptr, &size, v.data()) != noErr) return {};
    v.resize(size / sizeof(T));
    return v;
}

template <class T> bool get(AudioObjectID o, AudioObjectPropertySelector s, T& out,
                            AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal) {
    const auto a = addr(s, scope);
    UInt32 size = sizeof(T);
    return AudioObjectGetPropertyData(o, &a, 0, nullptr, &size, &out) == noErr;
}

template <class T> OSStatus set(AudioObjectID o, AudioObjectPropertySelector s, const T& v,
                                AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal) {
    const auto a = addr(s, scope);
    return AudioObjectSetPropertyData(o, &a, 0, nullptr, sizeof(T), &v);
}

bool is_compressed(UInt32 id) {
    return id == kAudioFormat60958AC3 || id == kAudioFormatAC3 || id == 'IAC3' || id == 'iac3' || id == 'CAC3';
}

void format_fourcc(UInt32 id, char out[5]) {
    out[0] = static_cast<char>((id >> 24) & 0xFF);
    out[1] = static_cast<char>((id >> 16) & 0xFF);
    out[2] = static_cast<char>((id >> 8) & 0xFF);
    out[3] = static_cast<char>(id & 0xFF);
    out[4] = '\0';
}

std::string device_name(AudioDeviceID d) {
    CFStringRef name = nullptr;
    if (!get(d, kAudioObjectPropertyName, name) || name == nullptr) return "?";
    char buf[256] = {};
    CFStringGetCString(name, buf, sizeof buf, kCFStringEncodingUTF8);
    CFRelease(name);
    return buf;
}

// An output stream of `d` with an AC-3 physical format at 48 kHz: prefer LE kAudioFormat60958AC3 ('cac3'),
// then other LE compressed formats, then BE compressed formats as a last resort.
bool find_ac3_stream(AudioDeviceID d, AudioStreamID& stream, UInt32& index, AudioStreamBasicDescription& fmt) {
    const auto streams = get_array<AudioStreamID>(d, kAudioDevicePropertyStreams, kAudioObjectPropertyScopeOutput);
    int best_score = 0;
    for (UInt32 i = 0; i < streams.size(); ++i) {
        for (const auto& f : get_array<AudioStreamRangedDescription>(streams[i], kAudioStreamPropertyAvailablePhysicalFormats)) {
            if (!is_compressed(f.mFormat.mFormatID)) continue;
            const bool rate48 = f.mFormat.mSampleRate == 48000.0 ||
                                (f.mFormat.mSampleRate == 0 && f.mSampleRateRange.mMinimum <= 48000 &&
                                 f.mSampleRateRange.mMaximum >= 48000);
            if (!rate48) continue;
            const bool be = (f.mFormat.mFormatFlags & kAudioFormatFlagIsBigEndian) != 0;
            const bool is_60958 = f.mFormat.mFormatID == kAudioFormat60958AC3 || f.mFormat.mFormatID == 'CAC3';
            const int score = (be ? 1 : 10) + (is_60958 ? 4 : 0);
            if (score > best_score) {
                best_score = score;
                stream = streams[i];
                index = i;
                fmt = f.mFormat;
                fmt.mSampleRate = 48000;
            }
        }
    }
    return best_score > 0;
}

OSStatus on_device_alive(AudioObjectID dev, UInt32, const AudioObjectPropertyAddress*, void*) {
    UInt32 alive = 1;
    if (!get(dev, kAudioDevicePropertyDeviceIsAlive, alive) || alive == 0) {
        g_device_dead.store(true, std::memory_order_release);
        g_active.store(false, std::memory_order_release);
    }
    return noErr;
}

OSStatus io_proc(AudioObjectID, const AudioTimeStamp*, const AudioBufferList*, const AudioTimeStamp*,
                 AudioBufferList* out, const AudioTimeStamp*, void*) {
    if (g_device_dead.load(std::memory_order_relaxed)) return noErr;
    for (UInt32 b = 0; b < out->mNumberBuffers; ++b) {
        AudioBuffer& buf = out->mBuffers[b];
        if (buf.mData == nullptr) continue;
        if (b == g_stream_idx) ring_get(static_cast<uint8_t*>(buf.mData), buf.mDataByteSize);
        else std::memset(buf.mData, 0, buf.mDataByteSize);
    }
    return noErr;
}

void mac_close() {
    if (g_mac_closing.exchange(true, std::memory_order_acq_rel)) return;
    if (g_dev == kAudioObjectUnknown) {
        g_mac_closing.store(false, std::memory_order_release);
        return;
    }
    g_active.store(false, std::memory_order_release);
    const bool dead = g_device_dead.load(std::memory_order_acquire);
    if (g_alive_listener) {
        const auto a = addr(kAudioDevicePropertyDeviceIsAlive);
        AudioObjectRemovePropertyListener(g_dev, &a, on_device_alive, nullptr);
        g_alive_listener = false;
    }
    if (g_proc) {
        AudioDeviceStop(g_dev, g_proc);
        AudioDeviceDestroyIOProcID(g_dev, g_proc);
        g_proc = nullptr;
    }
    if (!dead) {
        if (g_stream != kAudioObjectUnknown && g_orig_fmt.mFormatID != 0)
            set(g_stream, kAudioStreamPropertyPhysicalFormat, g_orig_fmt);
        if (g_rate_changed && g_orig_rate > 0.0)
            set(g_dev, kAudioDevicePropertyNominalSampleRate, g_orig_rate);
        if (g_mixing_changed) set(g_dev, kAudioDevicePropertySupportsMixing, UInt32{1});
        if (g_hog == getpid()) set(g_dev, kAudioDevicePropertyHogMode, pid_t{-1}, g_hog_scope);
    }
    g_rate_changed = false;
    g_mixing_changed = false;
    g_hog = -1;
    g_stream = kAudioObjectUnknown;
    g_dev = kAudioObjectUnknown;
    g_mac_closing.store(false, std::memory_order_release);
}

bool mac_open() {
    const char* want = std::getenv("NFS_AC3_DEVICE");
    AudioDeviceID def = kAudioObjectUnknown;
    get(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice, def);
    std::vector<AudioDeviceID> devices = get_array<AudioDeviceID>(kAudioObjectSystemObject, kAudioHardwarePropertyDevices);
    std::stable_partition(devices.begin(), devices.end(), [&](AudioDeviceID d) { return d == def; }); // default first
    AudioStreamBasicDescription fmt{};
    for (AudioDeviceID d : devices) {
        const std::string name = device_name(d);
        if (want && name.find(want) == std::string::npos) continue;
        AudioStreamID s;
        UInt32 idx;
        if (find_ac3_stream(d, s, idx, fmt)) {
            g_dev = d;
            g_stream = s;
            g_stream_idx = idx;
            char fourcc[5];
            format_fourcc(fmt.mFormatID, fourcc);
            std::fprintf(stderr, "nfs: ac3: device \"%s\" stream %u format '%s' flags 0x%X bits %u bpf %u ch %u fpp %u\n",
                         name.c_str(), static_cast<unsigned>(idx), fourcc, static_cast<unsigned>(fmt.mFormatFlags),
                         static_cast<unsigned>(fmt.mBitsPerChannel), static_cast<unsigned>(fmt.mBytesPerFrame),
                         static_cast<unsigned>(fmt.mChannelsPerFrame), static_cast<unsigned>(fmt.mFramesPerPacket));
            break;
        }
    }
    if (g_dev == kAudioObjectUnknown) {
        std::fprintf(stderr, "nfs: ac3: no output device offers AC-3 (HDMI to a Dolby-capable TV/receiver needed)%s\n",
                     want ? " matching NFS_AC3_DEVICE" : "");
        return false;
    }
    // Hog mode (exclusive access): try Output scope first (CoreAudio header & mpv), fallback to Global.
    const pid_t pid = getpid();
    pid_t owner = -1;
    g_hog_scope = kAudioObjectPropertyScopeOutput;
    if (set(g_dev, kAudioDevicePropertyHogMode, pid, g_hog_scope) != noErr) {
        g_hog_scope = kAudioObjectPropertyScopeGlobal;
        set(g_dev, kAudioDevicePropertyHogMode, pid, g_hog_scope);
    }
    if (get(g_dev, kAudioDevicePropertyHogMode, owner, g_hog_scope) && owner == pid) {
        g_hog = pid;
    } else {
        std::fprintf(stderr, "nfs: ac3: could not take the device exclusively (hog mode owner=%d); falling back to PCM\n",
                     static_cast<int>(owner));
        mac_close();
        return false;
    }
    {
        const auto a = addr(kAudioDevicePropertySupportsMixing);
        Boolean settable = false;
        if (AudioObjectHasProperty(g_dev, &a) && AudioObjectIsPropertySettable(g_dev, &a, &settable) == noErr && settable &&
            set(g_dev, kAudioDevicePropertySupportsMixing, UInt32{0}) == noErr)
            g_mixing_changed = true;
    }
    if (get(g_dev, kAudioDevicePropertyNominalSampleRate, g_orig_rate) && g_orig_rate != 48000.0) {
        if (set(g_dev, kAudioDevicePropertyNominalSampleRate, Float64{48000.0}) == noErr) g_rate_changed = true;
    }
    get(g_stream, kAudioStreamPropertyPhysicalFormat, g_orig_fmt);
    set(g_stream, kAudioStreamPropertyPhysicalFormat, fmt);
    // The change is asynchronous: wait up to 2 s for it to take.
    AudioStreamBasicDescription now{};
    bool ok = false;
    for (int i = 0; i < 200 && !ok; ++i) {
        ok = get(g_stream, kAudioStreamPropertyPhysicalFormat, now) && is_compressed(now.mFormatID);
        if (!ok) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!ok) {
        std::fprintf(stderr, "nfs: ac3: the device refused the AC-3 format\n");
        mac_close();
        return false;
    }
    // Verify CoreAudio's virtual format is not float LPCM (which would turn IEC 61937 bytes into static).
    AudioStreamBasicDescription vfmt{};
    if (get(g_stream, kAudioStreamPropertyVirtualFormat, vfmt)) {
        char vcc[5];
        format_fourcc(vfmt.mFormatID, vcc);
        std::fprintf(stderr, "nfs: ac3: virtual format '%s' flags 0x%X bits %u bpf %u ch %u\n",
                     vcc, static_cast<unsigned>(vfmt.mFormatFlags), static_cast<unsigned>(vfmt.mBitsPerChannel),
                     static_cast<unsigned>(vfmt.mBytesPerFrame), static_cast<unsigned>(vfmt.mChannelsPerFrame));
        if (vfmt.mFormatID == kAudioFormatLinearPCM && (vfmt.mFormatFlags & kAudioFormatFlagIsFloat)) {
            std::fprintf(stderr, "nfs: ac3: stream stayed in float PCM (mixer still active); falling back to PCM\n");
            mac_close();
            return false;
        }
        g_big_endian = (vfmt.mFormatFlags & kAudioFormatFlagIsBigEndian) != 0;
    } else {
        g_big_endian = (now.mFormatFlags & kAudioFormatFlagIsBigEndian) != 0;
    }
    // Pre-fill 2 silent AC-3 bursts (3072 frames = 64 ms) before starting IOProc so the pacing loop
    // starts at steady state instead of spending ~12 s ramping up at +0.5% with continuous underruns.
    // The first silent frame primes the encoder's delay line (no output); the next one is the underrun burst.
    for (int i = 0; i < 3 && !g_have_silent.load(std::memory_order_relaxed); ++i) {
        std::memset(g_pcm, 0, sizeof g_pcm);
        encode_frame(true, g_silent);
        if (g_silent[0] != 0 || g_silent[1] != 0) g_have_silent.store(true, std::memory_order_release);
    }
    for (uint32_t i = 0; i < g_cushion + 1; ++i) {
        std::memset(g_pcm, 0, sizeof g_pcm);
        encode_frame(true);
    }
    {
        const auto a = addr(kAudioDevicePropertyDeviceIsAlive);
        if (AudioObjectAddPropertyListener(g_dev, &a, on_device_alive, nullptr) == noErr) g_alive_listener = true;
    }
    g_device_dead.store(false, std::memory_order_relaxed);
    g_active.store(true, std::memory_order_release);
    if (AudioDeviceCreateIOProcID(g_dev, io_proc, nullptr, &g_proc) != noErr || AudioDeviceStart(g_dev, g_proc) != noErr) {
        std::fprintf(stderr, "nfs: ac3: could not start the device\n");
        mac_close();
        return false;
    }
    std::atexit(close);
    return true;
}
#endif

} // namespace

bool open() {
    if (const char* path = std::getenv("NFS_AC3_DUMP")) {
        g_dump_ac3 = std::fopen(path, "wb");
        g_dump_spdif = std::fopen((std::string(path) + ".spdif").c_str(), "wb");
    }
    g_enc_ok = init_encoder();
    if (!g_enc_ok) return false;
    if (const char* c = std::getenv("NFS_AC3_CUSHION"); c != nullptr && c[0] >= '1' && c[0] <= '6' && c[1] == '\0') {
        g_cushion = static_cast<uint32_t>(c[0] - '0');
    }
    std::fprintf(stderr, "nfs: ac3: Dolby Digital 5.1 encoder ready (Aften %s, %d kbps, lfe_filter=%d, cushion %u)\n",
                 aften_get_version(), g_bitrate, g_enc.params.use_lfe_filter, g_cushion);
#if defined(__APPLE__)
    return mac_open();
#else
    std::fprintf(stderr, "nfs: ac3: bitstream output is macOS-only for now; using 6-channel PCM\n");
    return false;
#endif
}

void close() {
    if (g_closed.exchange(true, std::memory_order_acq_rel)) return;
#if defined(__APPLE__)
    mac_close();
#endif
    std::lock_guard<std::mutex> dl(g_dump_mu);
    if (g_dump_ac3) { std::fflush(g_dump_ac3); std::fclose(g_dump_ac3); g_dump_ac3 = nullptr; }
    if (g_dump_spdif) { std::fflush(g_dump_spdif); std::fclose(g_dump_spdif); g_dump_spdif = nullptr; }
}

bool device_active() { return g_active.load(std::memory_order_relaxed) && !g_device_dead.load(std::memory_order_relaxed); }

void queue(const float* frames, uint32_t count, float volume) {
    // Without the device and without a dump the stream would go nowhere: don't encode (5.1 PCM plays via SDL).
    const bool active = device_active();
    if (g_device_dead.load(std::memory_order_relaxed)) {
        static bool logged_dead = false;
        if (!logged_dead) {
            logged_dead = true;
            std::fprintf(stderr, "nfs: ac3: output device disconnected; stopping bitstream\n");
        }
    }
    if (!g_enc_ok || g_closed.load(std::memory_order_relaxed) || (!active && g_dump_ac3 == nullptr && g_dump_spdif == nullptr)) return;
    if (active && ring_used() > kBurstBytes * 12 && !g_drop.load(std::memory_order_relaxed)) { // > ~0.4 s: stalled
        std::fprintf(stderr, "nfs: ac3: output backlog, dropped\n");
        g_drop.store(true, std::memory_order_release);
    }
    const uint32_t new_underruns = g_underruns.exchange(0, std::memory_order_relaxed);
    if (new_underruns != 0) {
        static uint32_t total;
        const uint32_t before = total;
        total += new_underruns;
        if (before == 0 || before / 100 != total / 100) std::fprintf(stderr, "nfs: ac3: device underruns: %u\n", total);
    }
    // NFS_AC3_TRACE=1: once a second, underruns, the lowest queue (bursts of 32 ms) and the longest gap between
    // AX frames (3 ms when steady): tells a stalled game (gap) from a thin queue (low level, no gap).
    static const bool trace = [] { const char* e = std::getenv("NFS_AC3_TRACE"); return e != nullptr && e[0] == '1'; }();
    if (trace && active) {
        using clock = std::chrono::steady_clock;
        static const clock::time_point start = clock::now();
        static clock::time_point last = start, second = start;
        static double max_gap_ms = 0.0;
        static uint32_t lowest = UINT32_MAX, under = 0;
        const clock::time_point now = clock::now();
        max_gap_ms = std::max(max_gap_ms, std::chrono::duration<double, std::milli>(now - last).count());
        last = now;
        lowest = std::min(lowest, ring_used());
        under += new_underruns;
        if (now - second >= std::chrono::seconds(1)) {
            std::fprintf(stderr, "nfs: ac3: t=%.0f s underruns %u, lowest %.2f bursts, longest AX gap %.0f ms\n",
                         std::chrono::duration<double>(now - start).count(), under,
                         static_cast<double>(lowest) / kBurstBytes, max_gap_ms);
            second = now;
            max_gap_ms = 0.0;
            lowest = UINT32_MAX;
            under = 0;
        }
    }
    if (active) g_producing.store(true, std::memory_order_relaxed);
    if (!active) volume = 1.0f; // dump only (diagnostic): full level even when muted
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t c = 0; c < 6; ++c) g_pcm[g_fill * 6 + c] = std::clamp(frames[i * 6 + c] * volume, -1.0f, 1.0f);
        if (++g_fill == kFrameSamples) {
            encode_frame();
            g_fill = 0;
        }
    }
}

uint32_t queued_frames() {
    // Data reaches the device a whole burst at a time: count `g_cushion` bursts less so the pacing target
    // (2048 frames) keeps that many more queued (cushion 2: ~3.3 bursts, ~107 ms).
    const uint32_t frames = ring_used() / 4 + g_fill;
    const uint32_t hold = kFrameSamples * g_cushion;
    return frames > hold ? frames - hold : 0;
}

} // namespace cafe::host::ac3
