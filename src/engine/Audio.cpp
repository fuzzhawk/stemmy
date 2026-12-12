#include "Audio.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>
#endif

namespace stm {

namespace fs = std::filesystem;

static fs::path toPath(const std::string& utf8) {
    return fs::path(std::u8string(utf8.begin(), utf8.end()));
}
static std::string fromPath(const fs::path& p) {
    const std::u8string s = p.u8string();
    return std::string(s.begin(), s.end());
}

bool makeDirectories(const std::string& p) {
    std::error_code ec;
    fs::create_directories(toPath(p), ec);
    return fs::is_directory(toPath(p), ec);
}
bool fileExists(const std::string& p) {
    std::error_code ec;
    return fs::exists(toPath(p), ec);
}
std::string fileSignature(const std::string& p) {
    std::error_code ec;
    const auto size = fs::file_size(toPath(p), ec);
    if (ec) return {};
    const auto time = fs::last_write_time(toPath(p), ec);
    if (ec) return {};
    return std::to_string(size) + "@" + std::to_string(time.time_since_epoch().count());
}
std::string joinPath(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    return fromPath(toPath(a) / toPath(b));
}
std::string fileStem(const std::string& p) { return fromPath(toPath(p).stem()); }
std::string parentPath(const std::string& p) { return fromPath(toPath(p).parent_path()); }

bool writeTextFile(const std::string& p, const std::string& text) {
    std::ofstream f(toPath(p), std::ios::binary);
    if (!f) return false;
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(f);
}
bool readTextFile(const std::string& p, std::string& out) {
    std::ifstream f(toPath(p), std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}
bool writeBinaryFile(const std::string& p, const std::vector<std::uint8_t>& data) {
    std::ofstream f(toPath(p), std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(f);
}

// ---------------------------------------------------------------------------

Audio Audio::silent(int ch, size_t n, int sr) {
    Audio a;
    a.sampleRate = sr;
    a.channels.assign(ch, std::vector<float>(n, 0.0f));
    return a;
}

std::vector<float> Audio::mono() const {
    std::vector<float> m(frames(), 0.0f);
    if (channels.empty()) return m;
    const float g = 1.0f / channelCount();
    for (const auto& c : channels)
        for (size_t i = 0; i < m.size(); ++i) m[i] += c[i] * g;
    return m;
}

Audio Audio::slice(size_t start, size_t count) const {
    Audio a = silent(channelCount(), count, sampleRate);
    const size_t n = frames();
    for (int c = 0; c < channelCount(); ++c)
        for (size_t i = 0; i < count && start + i < n; ++i) a.channels[c][i] = channels[c][start + i];
    return a;
}

void Audio::mixIn(const Audio& o, float gain) {
    for (int c = 0; c < std::min(channelCount(), o.channelCount()); ++c) {
        const size_t n = std::min(frames(), o.frames());
        for (size_t i = 0; i < n; ++i) channels[c][i] += o.channels[c][i] * gain;
    }
}

float Audio::peak() const {
    float p = 0.0f;
    for (const auto& c : channels)
        for (float v : c) p = std::max(p, std::fabs(v));
    return p;
}

// ---------------------------------------------------------------------------
// WAV

namespace {

std::uint32_t rd32(const std::uint8_t* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (std::uint32_t(p[3]) << 24); }
std::uint16_t rd16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }

bool decodeWav(const std::vector<std::uint8_t>& b, Audio& out, std::string* err) {
    auto fail = [&](const char* m) { if (err) *err = m; return false; };
    if (b.size() < 12 || std::memcmp(b.data(), "RIFF", 4) != 0 || std::memcmp(b.data() + 8, "WAVE", 4) != 0)
        return fail("not a WAV file");
    int format = 0, ch = 0, bits = 0;
    std::uint32_t sr = 0;
    const std::uint8_t* data = nullptr;
    size_t dataSize = 0;
    size_t pos = 12;
    while (pos + 8 <= b.size()) {
        const std::uint32_t size = rd32(b.data() + pos + 4);
        const std::uint8_t* body = b.data() + pos + 8;
        const size_t avail = b.size() - pos - 8;
        if (std::memcmp(b.data() + pos, "fmt ", 4) == 0 && avail >= 16) {
            format = rd16(body);
            ch = rd16(body + 2);
            sr = rd32(body + 4);
            bits = rd16(body + 14);
            if (format == 0xFFFE && size >= 26 && avail >= 26) format = rd16(body + 24);
        } else if (std::memcmp(b.data() + pos, "data", 4) == 0) {
            data = body;
            dataSize = std::min<size_t>(size, avail);
        }
        pos += 8 + size + (size & 1);
    }
    if (!data || ch <= 0 || sr == 0) return fail("WAV file has no audio");
    const int bytes = bits / 8;
    if (!((format == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) ||
          (format == 3 && (bits == 32 || bits == 64))))
        return fail("unsupported WAV sample format");
    const size_t frames = dataSize / (static_cast<size_t>(bytes) * ch);
    out = Audio::silent(ch, frames, static_cast<int>(sr));
    for (size_t i = 0; i < frames; ++i) {
        for (int c = 0; c < ch; ++c) {
            const std::uint8_t* p = data + (i * ch + c) * bytes;
            float v = 0.0f;
            if (format == 3) {
                if (bits == 32) { float f; std::memcpy(&f, p, 4); v = f; }
                else { double d; std::memcpy(&d, p, 8); v = static_cast<float>(d); }
            } else if (bits == 8) v = (p[0] - 128) / 128.0f;
            else if (bits == 16) v = static_cast<std::int16_t>(rd16(p)) / 32768.0f;
            else if (bits == 24) {
                std::int32_t s = p[0] | (p[1] << 8) | (p[2] << 16);
                if (s & 0x800000) s |= ~0xFFFFFF;
                v = s / 8388608.0f;
            } else v = static_cast<std::int32_t>(rd32(p)) / 2147483648.0f;
            out.channels[c][i] = v;
        }
    }
    return true;
}

#ifdef _WIN32
std::wstring widen(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

template <class T> struct ComPtr {
    T* p = nullptr;
    ~ComPtr() { if (p) p->Release(); }
    T** operator&() { return &p; }
    T* operator->() { return p; }
};

bool decodeMediaFoundation(const std::string& path, Audio& out, std::string* err) {
    auto fail = [&](const char* m) { if (err) *err = m; return false; };
    const HRESULT co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(MFStartup(MF_VERSION, MFSTARTUP_LITE))) return fail("Media Foundation is unavailable");
    bool ok = false;
    {
        ComPtr<IMFSourceReader> reader;
        if (FAILED(MFCreateSourceReaderFromURL(widen(path).c_str(), nullptr, &reader))) {
            fail("could not open that file (no decoder for its format?)");
        } else {
            ComPtr<IMFMediaType> want;
            MFCreateMediaType(&want);
            want->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio);
            want->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_Float);
            reader->SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS, FALSE);
            reader->SetStreamSelection(MF_SOURCE_READER_FIRST_AUDIO_STREAM, TRUE);
            if (FAILED(reader->SetCurrentMediaType(MF_SOURCE_READER_FIRST_AUDIO_STREAM, nullptr, want.p))) {
                fail("could not decode to float");
            } else {
                ComPtr<IMFMediaType> got;
                reader->GetCurrentMediaType(MF_SOURCE_READER_FIRST_AUDIO_STREAM, &got);
                UINT32 ch = 0, sr = 0;
                got->GetUINT32(MF_MT_AUDIO_NUM_CHANNELS, &ch);
                got->GetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, &sr);
                out = Audio::silent(static_cast<int>(ch), 0, static_cast<int>(sr));
                for (;;) {
                    DWORD flags = 0;
                    ComPtr<IMFSample> sample;
                    if (FAILED(reader->ReadSample(MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, nullptr,
                                                  &flags, nullptr, &sample))) break;
                    if (flags & MF_SOURCE_READERF_ENDOFSTREAM) break;
                    if (!sample.p) continue;
                    ComPtr<IMFMediaBuffer> buffer;
                    sample->ConvertToContiguousBuffer(&buffer);
                    BYTE* bytes = nullptr;
                    DWORD len = 0;
                    buffer->Lock(&bytes, nullptr, &len);
                    const float* f = reinterpret_cast<const float*>(bytes);
                    const size_t n = len / sizeof(float) / ch;
                    for (UINT32 c = 0; c < ch; ++c) {
                        auto& dst = out.channels[c];
                        const size_t base = dst.size();
                        dst.resize(base + n);
                        for (size_t i = 0; i < n; ++i) dst[base + i] = f[i * ch + c];
                    }
                    buffer->Unlock();
                }
                ok = !out.empty();
                if (!ok) fail("the file decoded to nothing");
            }
        }
    }
    MFShutdown();
    if (SUCCEEDED(co)) CoUninitialize();
    return ok;
}
#endif

} // namespace

bool loadAudio(const std::string& path, Audio& out, std::string* err) {
    std::ifstream f(toPath(path), std::ios::binary);
    if (!f) { if (err) *err = "could not open " + path; return false; }
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0) {
        std::string werr;
        if (decodeWav(bytes, out, &werr)) return true;
#ifndef _WIN32
        if (err) *err = werr;
        return false;
#endif
    }
#ifdef _WIN32
    return decodeMediaFoundation(path, out, err);
#else
    if (err) *err = "only WAV files can be read on this platform";
    return false;
#endif
}

bool writeWav(const std::string& path, const Audio& a, SampleFormat fmt, std::string* err) {
    const int ch = a.channelCount();
    const int bytes = fmt == SampleFormat::Pcm16 ? 2 : fmt == SampleFormat::Pcm24 ? 3 : 4;
    const size_t frames = a.frames();
    const std::uint32_t dataSize = static_cast<std::uint32_t>(frames * ch * bytes);
    std::vector<std::uint8_t> b;
    b.reserve(44 + dataSize);
    auto put = [&](const void* p, size_t n) { const auto* c = static_cast<const std::uint8_t*>(p); b.insert(b.end(), c, c + n); };
    auto u32 = [&](std::uint32_t v) { put(&v, 4); };
    auto u16 = [&](std::uint16_t v) { put(&v, 2); };
    put("RIFF", 4); u32(36 + dataSize); put("WAVE", 4);
    put("fmt ", 4); u32(16);
    u16(fmt == SampleFormat::Float32 ? 3 : 1); u16(static_cast<std::uint16_t>(ch));
    u32(static_cast<std::uint32_t>(a.sampleRate));
    u32(static_cast<std::uint32_t>(a.sampleRate * ch * bytes));
    u16(static_cast<std::uint16_t>(ch * bytes)); u16(static_cast<std::uint16_t>(bytes * 8));
    put("data", 4); u32(dataSize);
    for (size_t i = 0; i < frames; ++i) {
        for (int c = 0; c < ch; ++c) {
            const float v = a.channels[c][i];
            if (fmt == SampleFormat::Float32) { put(&v, 4); continue; }
            const float cl = std::clamp(v, -1.0f, 1.0f);
            if (fmt == SampleFormat::Pcm16) {
                const std::int16_t s = static_cast<std::int16_t>(std::lround(cl * 32767.0f));
                put(&s, 2);
            } else {
                const std::int32_t s = static_cast<std::int32_t>(std::lround(cl * 8388607.0f));
                const std::uint8_t t[3] = { std::uint8_t(s), std::uint8_t(s >> 8), std::uint8_t(s >> 16) };
                put(t, 3);
            }
        }
    }
    if (!writeBinaryFile(path, b)) { if (err) *err = "could not write " + path; return false; }
    return true;
}

Audio resample(const Audio& in, int target) {
    if (in.sampleRate == target || in.empty()) { Audio a = in; a.sampleRate = target; return a; }
    const double ratio = double(target) / in.sampleRate;
    const size_t outN = static_cast<size_t>(std::ceil(in.frames() * ratio));
    Audio out = Audio::silent(in.channelCount(), outN, target);
    const double cutoff = std::min(1.0, ratio) * 0.97;
    const int taps = 32;
    const double step = 1.0 / ratio;
    for (int c = 0; c < in.channelCount(); ++c) {
        const auto& x = in.channels[c];
        const long n = static_cast<long>(x.size());
        for (size_t i = 0; i < outN; ++i) {
            const double pos = i * step;
            const long centre = static_cast<long>(std::floor(pos));
            double acc = 0, wsum = 0;
            for (long k = centre - taps + 1; k <= centre + taps; ++k) {
                const double d = pos - k;
                const double arg = 3.141592653589793 * d * cutoff;
                const double sinc = std::fabs(d) < 1e-9 ? 1.0 : std::sin(arg) / arg;
                const double w = 0.5 + 0.5 * std::cos(3.141592653589793 * d / taps);
                const double h = sinc * w * cutoff;
                wsum += h;
                if (k >= 0 && k < n) acc += x[k] * h;
            }
            out.channels[c][i] = static_cast<float>(wsum > 0 ? acc / wsum * 1.0 : acc);
        }
    }
    return out;
}

Audio toStereo(const Audio& in) {
    if (in.channelCount() == 2) return in;
    Audio out = Audio::silent(2, in.frames(), in.sampleRate);
    if (in.channelCount() == 1) {
        out.channels[0] = in.channels[0];
        out.channels[1] = in.channels[0];
    } else if (in.channelCount() > 2) {
        for (int c = 0; c < in.channelCount(); ++c) {
            auto& dst = out.channels[c % 2];
            for (size_t i = 0; i < in.frames(); ++i) dst[i] += in.channels[c][i] * (2.0f / in.channelCount());
        }
    }
    return out;
}

} // namespace stm

namespace stm {
std::string executableDirectory() {
#ifdef _WIN32
    wchar_t buf[4096];
    const DWORD n = GetModuleFileNameW(nullptr, buf, 4096);
    return fromPath(fs::path(std::wstring(buf, n)).parent_path());
#else
    std::error_code ec;
    return fromPath(fs::read_symlink("/proc/self/exe", ec).parent_path());
#endif
}

std::vector<std::string> listAudioFiles(const std::string& folder) {
    std::vector<std::string> out;
    std::error_code ec;
    static const char* exts[] = { ".wav", ".mp3", ".flac", ".m4a", ".aac", ".wma", ".aif", ".aiff", ".ogg" };
    for (const auto& e : fs::directory_iterator(toPath(folder), ec)) {
        if (!e.is_regular_file()) continue;
        std::string ext = fromPath(e.path().extension());
        for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        for (const char* x : exts) if (ext == x) { out.push_back(fromPath(e.path())); break; }
    }
    std::sort(out.begin(), out.end());
    return out;
}
}
