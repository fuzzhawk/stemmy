// Hybrid Transformer Demucs, run through ONNX Runtime.
//
// The exported graphs (tools/export_models.py) contain everything but the
// spectral transforms; DemucsSpec reproduces the exact STFT framing Demucs
// trains with, so the network sees what it was trained on.
#pragma once

#include "Audio.h"
#include "Fft.h"

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace stm {

struct ModelInfo {
    std::string name;      // "htdemucs_ft"
    std::string file;      // absolute path of the .onnx
    std::vector<std::string> sources;
    std::vector<std::string> take;   // the sources this network is trusted for
    int segment = 343980;
    int frames = 336;
    int sampleRate = 44100;
};

// Reads models/manifest.json.
bool loadManifest(const std::string& modelsDir, std::vector<ModelInfo>& out, std::string* error);

enum class Device { Auto, Gpu, Cpu };

// Demucs' own STFT: nfft 4096, hop 1024, normalised, Nyquist bin dropped, two
// frames trimmed on each side after reflect padding.
class DemucsSpec {
public:
    DemucsSpec();
    // x: `length` samples. Writes 2048 x frames(length) complex values into
    // `real`/`imag` planes laid out [bin][frame].
    int frames(int length) const { return (length + kHop - 1) / kHop; }
    void forward(const float* x, int length, float* re, float* im) const;   // [2048][T]
    void inverse(const float* re, const float* im, int frames, int length, float* out) const;

    static constexpr int kNfft = 4096;
    static constexpr int kHop = 1024;
    static constexpr int kBins = 2048;

private:
    Fft fft_;
    std::vector<float> window_;
};

class DemucsNetwork {
public:
    DemucsNetwork();
    ~DemucsNetwork();
    // With `validateGpu`, a GPU session is only kept if it reproduces the CPU
    // result on a test segment (see note()); otherwise the CPU is used.
    bool load(const ModelInfo& info, Device device, std::string* error, bool validateGpu = true);
    const ModelInfo& info() const { return info_; }
    bool onGpu() const { return onGpu_; }
    // What happened while loading: which device, and why, in one line.
    const std::string& note() const { return note_; }
    // "CPU", "GPU (CUDA)" or "GPU (DirectML)".
    const std::string& deviceLabel() const { return deviceLabel_; }
    // in: stereo segment of exactly info().segment samples, planar [2][segment].
    // out: [sources][2][segment].
    bool run(const float* left, const float* right, std::vector<float>& out, std::string* error);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    ModelInfo info_;
    DemucsSpec spec_;
    bool onGpu_ = false;
    std::string note_;
    std::string deviceLabel_ = "CPU";
};

// A deterministic, music-like test segment (unit variance, as the networks
// see it after track normalisation), planar [2][segment].
std::vector<float> demucsTestSegment(int segment);
// sqrt(sum (a-b)^2 / sum b^2).
double relativeError(const std::vector<float>& a, const std::vector<float>& b);

// Runs one network on the test segment on the CPU and on the GPU at each graph
// optimisation level, for `stemmy-cli selftest`.
// One way of running the networks on the GPU. Which kinds exist depends on
// the ONNX Runtime loaded (see OrtRuntime.h); they are tried in order until
// one reproduces the CPU.
struct GpuConfig {
    bool cuda = false;            // CUDA, else DirectML
    int level = 0;                // graph optimisation: 0 all, 1 basic, 2 none
    bool lowMemory = false;       // CUDA: no big convolution workspaces
    bool noMetacommands = false;  // DirectML: skip vendor kernels
    bool noFusion = false;        // DirectML: no fused operators
    std::string label() const;
};
std::vector<GpuConfig> gpuCandidates();
// Drops remembered GPU check results, so the next load checks again.
void forgetGpuChecks();

struct GpuAttempt {
    std::string label;
    bool ran = false, ok = false;
    double error = -1, seconds = 0;
    float peak = 0;
    std::string failure;
};
struct DeviceCheck {
    std::string model;
    std::string cpuError;
    double cpuSeconds = 0;
    float outputPeakCpu = 0;
    std::vector<GpuAttempt> attempts;   // one per GPU configuration
};
DeviceCheck checkDevices(const ModelInfo& info);

struct Progress {
    std::function<void(float fraction, const std::string& stage)> report;
    const std::atomic<bool>* cancel = nullptr;
    bool cancelled() const { return cancel && cancel->load(); }
    void operator()(float f, const std::string& s) const { if (report) report(f, s); }
};

struct InferenceOptions {
    int shifts = 2;          // random time shifts averaged (test-time augmentation)
    float overlap = 0.5f;    // segment overlap, 0..0.9
    int seed = 1234;
};

// Runs one network over a whole track (stereo, model sample rate). Returns one
// Audio per source of the network, in network order.
bool applyNetwork(DemucsNetwork& net, const Audio& mix, const InferenceOptions& opt,
                  std::vector<Audio>& out, const Progress& progress,
                  float progressBase, float progressSpan, std::string* error);

} // namespace stm
