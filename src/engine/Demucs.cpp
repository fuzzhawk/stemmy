#include "Demucs.h"
#include "Json.h"

#include <onnxruntime_cxx_api.h>
#ifdef STEMMY_DIRECTML
// Exported by the DirectML build of onnxruntime.dll. Declared here rather than
// through dml_provider_factory.h, which drags in the Windows SDK's DirectML.h.
extern "C" OrtStatus* ORT_API_CALL OrtSessionOptionsAppendExecutionProvider_DML(OrtSessionOptions* options, int deviceId);
#endif

#include <algorithm>
#include <cmath>
#include <random>

namespace stm {

static constexpr double kPi = 3.14159265358979323846;

bool loadManifest(const std::string& dir, std::vector<ModelInfo>& out, std::string* err) {
    std::string text;
    if (!readTextFile(joinPath(dir, "manifest.json"), text)) {
        if (err) *err = "no models/manifest.json found in " + dir;
        return false;
    }
    JsonValue root;
    if (!parseJson(text, root, err)) return false;
    out.clear();
    for (const JsonValue& m : root["models"].array) {
        ModelInfo i;
        i.name = m["name"].str;
        i.file = joinPath(dir, m["file"].str);
        for (const auto& s : m["sources"].array) i.sources.push_back(s.str);
        for (const auto& s : m["take"].array) i.take.push_back(s.str);
        i.segment = static_cast<int>(m["segment"].num);
        i.frames = static_cast<int>(m["frames"].num);
        i.sampleRate = static_cast<int>(m["samplerate"].num);
        if (i.take.empty()) i.take = i.sources;
        out.push_back(std::move(i));
    }
    return !out.empty();
}

// ---------------------------------------------------------------------------

DemucsSpec::DemucsSpec() : fft_(kNfft), window_(kNfft) {
    for (int i = 0; i < kNfft; ++i) window_[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * i / kNfft));
}

static inline long reflect(long i, long n) {
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}

void DemucsSpec::forward(const float* x, int length, float* re, float* im) const {
    const int T = frames(length);
    std::vector<cf> buf(kNfft);
    const float norm = 1.0f / std::sqrt(static_cast<float>(kNfft));
    for (int t = 0; t < T; ++t) {
        const long centre = static_cast<long>(t) * kHop + kHop / 2;
        const long start = centre - kNfft / 2;
        for (int i = 0; i < kNfft; ++i) buf[i] = cf(x[reflect(start + i, length)] * window_[i], 0.0f);
        fft_.forward(buf.data());
        for (int f = 0; f < kBins; ++f) {
            re[static_cast<size_t>(f) * T + t] = buf[f].real() * norm;
            im[static_cast<size_t>(f) * T + t] = buf[f].imag() * norm;
        }
    }
}

void DemucsSpec::inverse(const float* re, const float* im, int T, int length, float* out) const {
    // Frames t = -2 .. T+1 exist in Demucs' padded inverse (the outer four are
    // zero) and they all count towards the window envelope.
    const long first = -2, last = T + 1;
    const long originCentre = kHop / 2;
    std::vector<double> acc(length, 0.0), env(length, 0.0);
    std::vector<cf> buf(kNfft);
    const float scale = std::sqrt(static_cast<float>(kNfft)) / kNfft;
    for (long t = first; t <= last; ++t) {
        const long start = t * kHop + originCentre - kNfft / 2;
        const bool zero = t < 0 || t >= T;
        if (!zero) {
            for (int f = 0; f < kBins; ++f) buf[f] = cf(re[static_cast<size_t>(f) * T + t], im[static_cast<size_t>(f) * T + t]);
            buf[kBins] = cf(0.0f, 0.0f);
            for (int f = kBins + 1; f < kNfft; ++f) buf[f] = std::conj(buf[kNfft - f]);
            fft_.inverse(buf.data());
        }
        for (int i = 0; i < kNfft; ++i) {
            const long j = start + i;
            if (j < 0 || j >= length) continue;
            if (!zero) acc[j] += buf[i].real() * scale * window_[i];
            env[j] += window_[i] * window_[i];
        }
    }
    for (int i = 0; i < length; ++i) out[i] = static_cast<float>(env[i] > 1e-11 ? acc[i] / env[i] : 0.0);
}

// ---------------------------------------------------------------------------

struct DemucsNetwork::Impl {
    Ort::Env env{ ORT_LOGGING_LEVEL_WARNING, "stemmy" };
    std::unique_ptr<Ort::Session> session;
};

DemucsNetwork::DemucsNetwork() : impl_(std::make_unique<Impl>()) {}
DemucsNetwork::~DemucsNetwork() = default;

#ifdef _WIN32
static std::wstring widenPath(const std::string& s) {
    std::wstring w;
    // Minimal UTF-8 -> UTF-16 for paths.
    for (size_t i = 0; i < s.size();) {
        unsigned c = static_cast<unsigned char>(s[i]);
        unsigned cp; int n;
        if (c < 0x80) { cp = c; n = 1; }
        else if ((c >> 5) == 6) { cp = c & 0x1F; n = 2; }
        else if ((c >> 4) == 14) { cp = c & 0x0F; n = 3; }
        else { cp = c & 0x07; n = 4; }
        for (int k = 1; k < n && i + k < s.size(); ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
        i += n;
        if (cp >= 0x10000) { cp -= 0x10000; w += wchar_t(0xD800 + (cp >> 10)); w += wchar_t(0xDC00 + (cp & 0x3FF)); }
        else w += wchar_t(cp);
    }
    return w;
}
#endif

bool DemucsNetwork::load(const ModelInfo& info, Device device, std::string* err) {
    info_ = info;
    onGpu_ = false;
    auto make = [&](bool gpu) -> bool {
        Ort::SessionOptions so;
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        so.SetIntraOpNumThreads(0);
#ifdef STEMMY_DIRECTML
        if (gpu) {
            so.DisableMemPattern();
            so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(so, 0));
        }
#else
        if (gpu) return false;
#endif
#ifdef _WIN32
        impl_->session = std::make_unique<Ort::Session>(impl_->env, widenPath(info.file).c_str(), so);
#else
        impl_->session = std::make_unique<Ort::Session>(impl_->env, info.file.c_str(), so);
#endif
        return true;
    };
    std::string gpuError;
    if (device != Device::Cpu) {
        try {
            if (make(true)) { onGpu_ = true; return true; }
            gpuError = "this build has no GPU support";
        } catch (const std::exception& e) {
            gpuError = e.what();
        }
        if (device == Device::Gpu) { if (err) *err = "GPU unavailable: " + gpuError; return false; }
    }
    try {
        make(false);
        return true;
    } catch (const std::exception& e) {
        if (err) *err = std::string("could not load ") + info.file + ": " + e.what();
        return false;
    }
}

bool DemucsNetwork::run(const float* left, const float* right, std::vector<float>& out, std::string* err) {
    const int L = info_.segment, T = spec_.frames(L), F = DemucsSpec::kBins;
    const int S = static_cast<int>(info_.sources.size());
    std::vector<float> mix(2 * static_cast<size_t>(L));
    std::copy(left, left + L, mix.begin());
    std::copy(right, right + L, mix.begin() + L);
    std::vector<float> spec(4 * static_cast<size_t>(F) * T);
    const size_t plane = static_cast<size_t>(F) * T;
    spec_.forward(left, L, spec.data(), spec.data() + plane);
    spec_.forward(right, L, spec.data() + 2 * plane, spec.data() + 3 * plane);

    try {
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const int64_t mixShape[3] = { 1, 2, L };
        const int64_t specShape[4] = { 1, 4, F, T };
        Ort::Value inputs[2] = {
            Ort::Value::CreateTensor<float>(mem, mix.data(), mix.size(), mixShape, 3),
            Ort::Value::CreateTensor<float>(mem, spec.data(), spec.size(), specShape, 4),
        };
        const char* inNames[2] = { "mix", "spec" };
        const char* outNames[2] = { "freq", "time" };
        auto results = impl_->session->Run(Ort::RunOptions{ nullptr }, inNames, inputs, 2, outNames, 2);
        const float* freq = results[0].GetTensorData<float>();   // [1,S,4,F,T]
        const float* time = results[1].GetTensorData<float>();   // [1,S,2,L]
        out.assign(static_cast<size_t>(S) * 2 * L, 0.0f);
        std::vector<float> wave(L);
        for (int s = 0; s < S; ++s) {
            for (int c = 0; c < 2; ++c) {
                const float* re = freq + ((static_cast<size_t>(s) * 4 + c * 2) * plane);
                const float* im = re + plane;
                spec_.inverse(re, im, T, L, wave.data());
                const float* tb = time + (static_cast<size_t>(s) * 2 + c) * L;
                float* dst = out.data() + (static_cast<size_t>(s) * 2 + c) * L;
                for (int i = 0; i < L; ++i) dst[i] = wave[i] + tb[i];
            }
        }
    } catch (const std::exception& e) {
        if (err) *err = std::string("inference failed: ") + e.what();
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------

bool applyNetwork(DemucsNetwork& net, const Audio& mixIn, const InferenceOptions& opt,
                  std::vector<Audio>& out, const Progress& progress,
                  float base, float span, std::string* err) {
    const ModelInfo& info = net.info();
    const int S = static_cast<int>(info.sources.size());
    const size_t N = mixIn.frames();
    const int seg = info.segment;

    // Whole-track normalisation, as Demucs does it.
    std::vector<float> ref = mixIn.mono();
    double mean = 0, var = 0;
    for (float v : ref) mean += v;
    mean /= std::max<size_t>(1, N);
    for (float v : ref) var += (v - mean) * (v - mean);
    const double stdev = std::sqrt(var / std::max<size_t>(1, N - 1)) + 1e-8;

    const int shifts = std::max(1, opt.shifts);
    const int maxShift = opt.shifts > 0 ? info.sampleRate / 2 : 0;
    std::mt19937 rng(opt.seed);

    out.assign(S, Audio::silent(2, N, info.sampleRate));

    const float overlap = std::clamp(opt.overlap, 0.0f, 0.9f);
    const size_t stride = std::max<size_t>(1, static_cast<size_t>((1.0f - overlap) * seg));
    // Triangular cross-fade weights.
    std::vector<float> weight(seg);
    for (int i = 0; i < seg; ++i) weight[i] = static_cast<float>(std::min(i + 1, seg - i));
    const float wmax = *std::max_element(weight.begin(), weight.end());
    for (float& w : weight) w /= wmax;

    const size_t padded = N + 2 * static_cast<size_t>(maxShift);
    const size_t chunksPerShift = (padded + stride - 1) / stride;
    const size_t totalChunks = chunksPerShift * shifts;
    size_t doneChunks = 0;

    std::vector<float> l(seg), r(seg), res;
    for (int sh = 0; sh < shifts; ++sh) {
        const int offset = maxShift > 0 ? static_cast<int>(rng() % static_cast<unsigned>(maxShift)) : 0;
        // Shifted, padded track: sample k of it is original sample k - maxShift + offset.
        const long origin = static_cast<long>(offset) - maxShift;
        const size_t len = N + maxShift - offset;   // region we must cover
        std::vector<std::vector<float>> acc(static_cast<size_t>(S) * 2, std::vector<float>(len, 0.0f));
        std::vector<float> wsum(len, 0.0f);
        for (size_t start = 0; start < len; start += stride) {
            if (progress.cancelled()) { if (err) *err = "cancelled"; return false; }
            for (int i = 0; i < seg; ++i) {
                const long src = origin + static_cast<long>(start) + i;
                const bool inside = src >= 0 && src < static_cast<long>(N) && start + i < len;
                l[i] = inside ? static_cast<float>((mixIn.channels[0][src] - mean) / stdev) : 0.0f;
                r[i] = inside ? static_cast<float>((mixIn.channels[1][src] - mean) / stdev) : 0.0f;
            }
            if (!net.run(l.data(), r.data(), res, err)) return false;
            const size_t n = std::min<size_t>(seg, len - start);
            for (int s = 0; s < S; ++s)
                for (int c = 0; c < 2; ++c) {
                    const float* src = res.data() + (static_cast<size_t>(s) * 2 + c) * seg;
                    float* dst = acc[s * 2 + c].data() + start;
                    for (size_t i = 0; i < n; ++i) dst[i] += src[i] * weight[i];
                }
            for (size_t i = 0; i < n; ++i) wsum[start + i] += weight[i];
            ++doneChunks;
            progress(base + span * float(doneChunks) / float(totalChunks),
                     info.name + (net.onGpu() ? " (GPU)" : " (CPU)"));
        }
        // Map back: original sample k sits at k + maxShift - offset in this pass.
        const size_t lead = static_cast<size_t>(maxShift - offset);
        for (int s = 0; s < S; ++s)
            for (int c = 0; c < 2; ++c) {
                auto& dst = out[s].channels[c];
                const auto& a = acc[s * 2 + c];
                for (size_t k = 0; k < N; ++k) {
                    const size_t j = k + lead;
                    if (j < len && wsum[j] > 0) dst[k] += a[j] / wsum[j] / shifts;
                }
            }
    }
    for (auto& a : out)
        for (auto& ch : a.channels)
            for (float& v : ch) v = static_cast<float>(v * stdev + mean);
    return true;
}

} // namespace stm
