#include "Demucs.h"
#include "Json.h"

#include "OrtRuntime.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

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

// One environment for the whole process, as ONNX Runtime recommends.
static Ort::Env& ortEnv() {
    const OrtRuntimeInfo& rt = ensureOrtRuntime();
    if (!rt.loaded) throw std::runtime_error(rt.error.empty() ? "ONNX Runtime not loaded" : rt.error);
    // Errors only: its warnings (CPU fallbacks for shape ops, memcpy nodes)
    // are expected here and would only alarm.
    static Ort::Env env{ ORT_LOGGING_LEVEL_ERROR, "stemmy" };
    return env;
}

struct DemucsNetwork::Impl {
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

std::string GpuConfig::label() const {
    std::string s = cuda ? "CUDA" : "DirectML";
    std::vector<std::string> parts;
    if (lowMemory) parts.push_back("low-memory convolutions");
    if (noMetacommands) parts.push_back("metacommands off");
    if (noFusion) parts.push_back("graph fusion off");
    if (level == 1) parts.push_back("basic optimisation");
    if (level == 2) parts.push_back("no optimisation");
    for (size_t i = 0; i < parts.size(); ++i) s += (i ? ", " : " (") + parts[i];
    if (!parts.empty()) s += ")";
    return s;
}

std::vector<GpuConfig> gpuCandidates() {
    const OrtRuntimeInfo& rt = ensureOrtRuntime();
    std::vector<GpuConfig> c;
    if (!rt.loaded) return c;
    if (rt.cuda) {
        // Full graph optimisation is not the fastest here: it rewrites parts
        // of the graph into operators CUDA lacks, which then run on the CPU
        // with copies either side (a GTX 1650 measured 3.4 s per segment
        // with it, 0.73 s without). All are timed and the fastest kept.
        GpuConfig a; a.cuda = true;
        a.level = 2; c.push_back(a);
        a.level = 1; c.push_back(a);
        a.level = 0; c.push_back(a);
        a.level = 2; a.lowMemory = true;   // for cards short of memory
        c.push_back(a);
    } else if (rt.directml) {
        // Some drivers compute DirectML's fused or vendor ("metacommand")
        // kernels wrongly; each switch below routes around one of them.
        GpuConfig a;
        c.push_back(a);
        a.noMetacommands = true;
        c.push_back(a);
        a.noMetacommands = false; a.noFusion = true;
        c.push_back(a);
        a.noMetacommands = true; a.level = 2;
        c.push_back(a);
    }
    return c;
}

namespace {

// gpu: null for the CPU.
std::unique_ptr<Ort::Session> makeSession(const std::string& file, const GpuConfig* gpu) {
    Ort::Env& env = ortEnv();
    Ort::SessionOptions so;
    const int level = gpu ? gpu->level : 0;
    so.SetGraphOptimizationLevel(level == 0 ? GraphOptimizationLevel::ORT_ENABLE_ALL
                                 : level == 1 ? GraphOptimizationLevel::ORT_ENABLE_BASIC
                                              : GraphOptimizationLevel::ORT_DISABLE_ALL);
    so.SetIntraOpNumThreads(0);
    if (gpu && gpu->cuda) {
        const OrtApi& api = Ort::GetApi();
        OrtCUDAProviderOptionsV2* raw = nullptr;
        Ort::ThrowOnError(api.CreateCUDAProviderOptions(&raw));
        std::unique_ptr<OrtCUDAProviderOptionsV2, void (*)(OrtCUDAProviderOptionsV2*)> opts(raw, api.ReleaseCUDAProviderOptions);
        std::vector<const char*> keys = { "device_id", "arena_extend_strategy" };
        std::vector<const char*> vals = { "0", "kSameAsRequested" };
        if (gpu->lowMemory) {
            keys.push_back("cudnn_conv_use_max_workspace"); vals.push_back("0");
            keys.push_back("cudnn_conv_algo_search"); vals.push_back("HEURISTIC");
        }
        Ort::ThrowOnError(api.UpdateCUDAProviderOptions(opts.get(), keys.data(), vals.data(), keys.size()));
        so.AppendExecutionProvider_CUDA_V2(*opts);
    } else if (gpu) {
        so.DisableMemPattern();
        so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        if (gpu->noFusion) so.AddConfigEntry("ep.dml.disable_graph_fusion", "1");
        if (gpu->noMetacommands) {
            so.AppendExecutionProvider("DML", { { "device_id", "0" }, { "disable_metacommands", "true" } });
        } else {
            DmlAppendFn append = directMlAppend();
            if (!append) throw std::runtime_error("this ONNX Runtime has no DirectML support");
            Ort::ThrowOnError(static_cast<OrtStatus*>(append(static_cast<OrtSessionOptions*>(so), 0)));
        }
    }
#ifdef _WIN32
    return std::make_unique<Ort::Session>(env, widenPath(file).c_str(), so);
#else
    return std::make_unique<Ort::Session>(env, file.c_str(), so);
#endif
}

// Runs the graph: mix [1,2,L] and spec [1,4,F,T] in, waveform sources out.
bool runSession(Ort::Session& session, const DemucsSpec& specT, const ModelInfo& info,
                const float* left, const float* right, std::vector<float>& out, std::string* err) {
    const int L = info.segment, T = specT.frames(L), F = DemucsSpec::kBins;
    const int S = static_cast<int>(info.sources.size());
    std::vector<float> mix(2 * static_cast<size_t>(L));
    std::copy(left, left + L, mix.begin());
    std::copy(right, right + L, mix.begin() + L);
    std::vector<float> spec(4 * static_cast<size_t>(F) * T);
    const size_t plane = static_cast<size_t>(F) * T;
    // Channel order is the one view_as_real/permute produces: L.re, L.im, R.re, R.im.
    {
        std::thread other([&] { specT.forward(right, L, spec.data() + 2 * plane, spec.data() + 3 * plane); });
        specT.forward(left, L, spec.data(), spec.data() + plane);
        other.join();
    }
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
        auto results = session.Run(Ort::RunOptions{ nullptr }, inNames, inputs, 2, outNames, 2);
        const float* freq = results[0].GetTensorData<float>();   // [1,S,4,F,T]
        const float* time = results[1].GetTensorData<float>();   // [1,S,2,L]
        out.assign(static_cast<size_t>(S) * 2 * L, 0.0f);
        // One inverse STFT per source and channel, spread over the cores:
        // done serially it costs as much as the network itself on a GPU.
        std::atomic<int> next{ 0 };
        auto worker = [&] {
            std::vector<float> wave(L);
            for (int k = next++; k < S * 2; k = next++) {
                const int s = k / 2, c = k % 2;
                const float* re = freq + ((static_cast<size_t>(s) * 4 + c * 2) * plane);
                const float* im = re + plane;
                specT.inverse(re, im, T, L, wave.data());
                const float* tb = time + (static_cast<size_t>(s) * 2 + c) * L;
                float* dst = out.data() + (static_cast<size_t>(s) * 2 + c) * L;
                for (int i = 0; i < L; ++i) dst[i] = wave[i] + tb[i];
            }
        };
        const int threads = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, S * 2);
        std::vector<std::thread> pool;
        for (int t = 1; t < threads; ++t) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
    } catch (const std::exception& e) {
        if (err) *err = std::string("inference failed: ") + e.what();
        return false;
    }
    return true;
}

// Whether a GPU configuration reproduces the CPU, per model file. Kept in
// memory so the analysis pass and the separation do not both pay for the
// check, and on disk so the next start does not either. The key names the
// runtime, the GPU and the model file's size and date, so changing any of
// them checks again.
struct GpuVerdict { int config = -1; double error = -1, seconds = 0; std::string reason; };
std::mutex verdictMutex;
std::map<std::string, GpuVerdict> verdicts;
bool verdictsLoaded = false;

constexpr double kGpuTolerance = 0.02;

std::string runtimeKey() {
    const OrtRuntimeInfo& rt = ensureOrtRuntime();
    return "v3|" + rt.path + "|" + rt.nvidiaGpu + "|" + std::to_string(rt.cudaDriverVersion);
}
std::string verdictKey(const ModelInfo& info) {
    return runtimeKey() + "|" + info.file + "|" + fileSignature(info.file);
}
// The configuration that won last on this runtime and GPU.
std::string preferredKey() { return runtimeKey() + "|preferred"; }

void loadVerdictsLocked() {
    if (verdictsLoaded) return;
    verdictsLoaded = true;
    const std::string path = gpuCheckCachePath();
    std::string text;
    JsonValue root;
    if (path.empty() || !readTextFile(path, text) || !parseJson(text, root)) return;
    for (const auto& [key, v] : root.object) {
        GpuVerdict g;
        g.config = static_cast<int>(v.numOr("config", -1));
        g.error = v.numOr("error", -1);
        g.seconds = v.numOr("seconds", 0);
        g.reason = v.strOr("reason", "");
        verdicts[key] = g;
    }
}

void saveVerdictsLocked() {
    const std::string path = gpuCheckCachePath();
    if (path.empty()) return;
    JsonWriter w;
    w.beginObject();
    for (const auto& [key, g] : verdicts) {
        if (g.config < 0 && g.error < 0) continue;   // never ran: not a verdict
        w.key(key).beginObject();
        w.field("config", g.config).field("error", g.error).field("seconds", g.seconds).field("reason", g.reason);
        w.endObject();
    }
    w.endObject();
    makeDirectories(parentPath(path));
    writeTextFile(path, w.str());
}

double secondsSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

void forgetGpuChecks() {
    std::lock_guard<std::mutex> lock(verdictMutex);
    loadVerdictsLocked();
    verdicts.clear();
    saveVerdictsLocked();
}

std::vector<float> demucsTestSegment(int L) {
    std::vector<float> x(2 * static_cast<size_t>(L));
    std::mt19937 rng(20261212);
    std::normal_distribution<float> noise(0.0f, 1.0f);
    const double sr = 44100.0;
    const double chord[4] = { 110.0, 220.0 * 1.2599, 220.0 * 1.4983, 440.0 };
    for (int i = 0; i < L; ++i) {
        const double t = i / sr;
        double v = 0;
        for (int k = 0; k < 4; ++k) v += 0.25 * std::sin(2 * kPi * chord[k] * t) * (0.6 + 0.4 * std::sin(2 * kPi * (0.3 + k * 0.1) * t));
        // A drum-ish burst every half second.
        const double ph = std::fmod(t, 0.5);
        const double hit = std::exp(-ph * 30.0) * (std::sin(2 * kPi * 60.0 * ph) + 0.5 * noise(rng));
        x[i] = static_cast<float>(v + hit + 0.05 * noise(rng));
        x[static_cast<size_t>(L) + i] = static_cast<float>(0.8 * v + hit + 0.05 * noise(rng));
    }
    // Unit variance, as the networks see a track after normalisation.
    double m = 0, q = 0;
    for (float v : x) m += v;
    m /= x.size();
    for (float v : x) q += (v - m) * (v - m);
    const double sd = std::sqrt(q / x.size()) + 1e-9;
    for (float& v : x) v = static_cast<float>((v - m) / sd);
    return x;
}

double relativeError(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9;
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) return 1e9;
        const double d = double(a[i]) - b[i];
        num += d * d;
        den += double(b[i]) * b[i];
    }
    return std::sqrt(num / (den + 1e-20));
}

bool DemucsNetwork::load(const ModelInfo& info, Device device, std::string* err, bool validate) {
    info_ = info;
    onGpu_ = false;
    note_.clear();
    deviceLabel_ = "CPU";
    impl_->session.reset();
    std::string gpuError;
    if (device != Device::Cpu) {
        const std::vector<GpuConfig> candidates = gpuCandidates();
        GpuVerdict verdict;
        std::unique_ptr<Ort::Session> checked;   // the session that passed, reused
        if (candidates.empty()) {
            const OrtRuntimeInfo& rt = ensureOrtRuntime();
            verdict.reason = rt.loaded ? "this build has no GPU support" : rt.error;
        } else if (!validate) {
            verdict.config = 0;
        } else {
            const std::string key = verdictKey(info);
            bool known = false;
            {
                std::lock_guard<std::mutex> lock(verdictMutex);
                loadVerdictsLocked();
                auto it = verdicts.find(key);
                if (it != verdicts.end() && it->second.config < static_cast<int>(candidates.size())) {
                    verdict = it->second;
                    known = true;
                }
            }
            if (!known) {
                // Reference on the CPU, then the GPU configurations: each must
                // agree with the CPU (a GPU path that computes wrongly makes
                // noise, not music), and the fastest that does is kept.
                std::vector<float> ref, got;
                const std::vector<float> seg = demucsTestSegment(info.segment);
                double cpuSeconds = 0;
                try {
                    auto cpu = makeSession(info.file, nullptr);
                    const auto t0 = std::chrono::steady_clock::now();
                    if (!runSession(*cpu, spec_, info, seg.data(), seg.data() + info.segment, ref, err)) return false;
                    cpuSeconds = secondsSince(t0);
                } catch (const std::exception& e) {
                    if (err) *err = std::string("could not load ") + info.file + ": " + e.what();
                    return false;
                }
                // The networks share one architecture, so the configuration
                // that won for an earlier one is tried first and, if it still
                // passes, accepted without timing the rest.
                int preferred = -1;
                {
                    std::lock_guard<std::mutex> lock(verdictMutex);
                    auto it = verdicts.find(preferredKey());
                    if (it != verdicts.end()) preferred = it->second.config;
                }
                std::vector<int> order;
                if (preferred >= 0 && preferred < static_cast<int>(candidates.size())) order.push_back(preferred);
                for (int i = 0; i < static_cast<int>(candidates.size()); ++i) if (i != preferred) order.push_back(i);
                bool anyRan = false;
                std::string lastReason;
                double mismatch = -1;
                for (int i : order) {
                    const GpuConfig& cfg = candidates[i];
                    try {
                        auto gpu = makeSession(info.file, &cfg);
                        std::string runErr;
                        // First run: correctness, and the one-off kernel set-up.
                        if (!runSession(*gpu, spec_, info, seg.data(), seg.data() + info.segment, got, &runErr)) {
                            lastReason = cfg.label() + ": " + runErr;
                            continue;
                        }
                        anyRan = true;
                        const double e = relativeError(got, ref);
                        if (e >= kGpuTolerance) {
                            mismatch = e;
                            lastReason = cfg.label() + " output differs from CPU (error " + std::to_string(e) + ")";
                            continue;
                        }
                        const auto t0 = std::chrono::steady_clock::now();
                        if (!runSession(*gpu, spec_, info, seg.data(), seg.data() + info.segment, got, &runErr)) {
                            lastReason = cfg.label() + ": " + runErr;
                            continue;
                        }
                        const double secs = secondsSince(t0);
                        if (verdict.config < 0 || secs < verdict.seconds) {
                            verdict.config = i;
                            verdict.error = e;
                            verdict.seconds = secs;
                            checked = std::move(gpu);
                        }
                        if (i == preferred) break;
                    } catch (const std::exception& e) {
                        lastReason = cfg.label() + ": " + e.what();
                    }
                }
                while (!lastReason.empty() && (lastReason.back() == '\n' || lastReason.back() == '\r')) lastReason.pop_back();
                if (verdict.config >= 0 && verdict.seconds > cpuSeconds) {
                    char buf[160];
                    std::snprintf(buf, sizeof buf, "the GPU is slower than the CPU here (%.2f s vs %.2f s per segment)",
                                  verdict.seconds, cpuSeconds);
                    verdict.reason = buf;
                    verdict.config = -1;
                    checked.reset();
                } else if (verdict.config < 0) {
                    verdict.error = anyRan ? mismatch : -1;
                    verdict.reason = (anyRan ? "no GPU setting matched the CPU (" : "the GPU could not start (") + lastReason + ")";
                }
                std::lock_guard<std::mutex> lock(verdictMutex);
                verdicts[key] = verdict;
                if (verdict.config >= 0 && verdict.config != preferred) {
                    GpuVerdict p;
                    p.config = verdict.config;
                    p.error = 0;
                    verdicts[preferredKey()] = p;
                }
                // Only a real comparison goes to disk: a GPU that merely could
                // not start (memory taken by another program, say) is tried
                // again next time.
                if (verdict.error >= 0) saveVerdictsLocked();
            }
        }
        if (verdict.config >= 0) {
            const GpuConfig& cfg = candidates[verdict.config];
            try {
                impl_->session = checked ? std::move(checked) : makeSession(info.file, &cfg);
                onGpu_ = true;
                deviceLabel_ = std::string("GPU (") + (cfg.cuda ? "CUDA" : "DirectML") + ")";
                note_ = fileStem(info.file) + ": GPU, " + cfg.label();
                if (verdict.seconds > 0) {
                    char buf[64];
                    std::snprintf(buf, sizeof buf, ", %.2f s per segment", verdict.seconds);
                    note_ += buf;
                }
                return true;
            } catch (const std::exception& e) {
                verdict.reason = e.what();
            }
        }
        gpuError = verdict.reason.empty() ? "unavailable" : verdict.reason;
        if (device == Device::Gpu) { if (err) *err = "GPU unusable: " + gpuError; return false; }
    }
    try {
        impl_->session = makeSession(info.file, nullptr);
        note_ = fileStem(info.file) + ": CPU" + (gpuError.empty() ? std::string() : " - " + gpuError);
        return true;
    } catch (const std::exception& e) {
        if (err) *err = std::string("could not load ") + info.file + ": " + e.what();
        return false;
    }
}

DeviceCheck checkDevices(const ModelInfo& info) {
    DeviceCheck r;
    r.model = info.name + " (" + info.file + ")";
    DemucsSpec spec;
    const std::vector<float> seg = demucsTestSegment(info.segment);
    std::vector<float> ref, got;
    auto peak = [](const std::vector<float>& v) { float p = 0; for (float x : v) p = std::max(p, std::fabs(x)); return p; };
    try {
        auto cpu = makeSession(info.file, nullptr);
        const auto t0 = std::chrono::steady_clock::now();
        if (!runSession(*cpu, spec, info, seg.data(), seg.data() + info.segment, ref, &r.cpuError)) return r;
        r.cpuSeconds = secondsSince(t0);
        r.outputPeakCpu = peak(ref);
    } catch (const std::exception& e) {
        r.cpuError = e.what();
        return r;
    }
    for (const GpuConfig& cfg : gpuCandidates()) {
        GpuAttempt a;
        a.label = cfg.label();
        try {
            auto gpu = makeSession(info.file, &cfg);
            std::string e;
            // The first run includes one-off set-up (kernel selection), so
            // time the second.
            if (runSession(*gpu, spec, info, seg.data(), seg.data() + info.segment, got, &e)) {
                const auto t0 = std::chrono::steady_clock::now();
                if (runSession(*gpu, spec, info, seg.data(), seg.data() + info.segment, got, &e)) {
                    a.seconds = secondsSince(t0);
                    a.ran = true;
                    a.error = relativeError(got, ref);
                    a.peak = peak(got);
                    a.ok = a.error < kGpuTolerance;
                }
            }
            if (!a.ran) a.failure = e;
        } catch (const std::exception& e) {
            a.failure = e.what();
        }
        r.attempts.push_back(a);
    }
    return r;
}

bool DemucsNetwork::run(const float* left, const float* right, std::vector<float>& out, std::string* err) {
    if (!impl_->session) { if (err) *err = "network not loaded"; return false; }
    if (!runSession(*impl_->session, spec_, info_, left, right, out, err)) return false;
    // A network fed a unit-variance segment does not answer with values in the
    // hundreds; when it does, the result is noise and must not reach a file.
    for (float v : out)
        if (!std::isfinite(v) || std::fabs(v) > 1000.0f) {
            if (err) *err = info_.name + (onGpu_ ? " on the GPU" : "") + " produced invalid output; try device: CPU";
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
