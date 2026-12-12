// Every user-facing knob, in one place, so the GUI, the CLI and project files
// all describe a separation the same way.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace stm {

inline const std::vector<std::string>& sixStems() {
    static const std::vector<std::string> s = { "vocals", "drums", "bass", "guitar", "piano", "other" };
    return s;
}

// Post-processing for one stem. All of it runs on the cached model output, so
// changing these never re-runs the networks.
struct StemParams {
    bool enabled = true;
    float gainDb = 0.0f;
    // Mask refinement: the model's estimate is turned into a soft mask over the
    // mixture, |S|^p / sum|S_k|^p. Higher exponents separate harder.
    float maskExponent = 2.0f;     // 0.5 .. 6
    float maskAmount = 0.5f;       // 0 = raw model output, 1 = fully re-masked mixture
    // Bleed suppression: bins where this stem owns less than `bleedThreshold`
    // of the energy are pulled down by `bleedReductionDb`.
    float bleedThreshold = 0.0f;   // 0 .. 1 (0 = off)
    float bleedReductionDb = 0.0f; // 0 .. -60
    float lowCutHz = 0.0f;         // 0 = off
    float highCutHz = 0.0f;        // 0 = off
    float gateDb = -120.0f;        // time-domain noise gate threshold
    float gateReleaseMs = 80.0f;
};

enum class ResidualMode { Discard, ToOther, OwnStem };

struct PostSettings {
    int maskIterations = 1;        // repeated soft-mask refinement passes
    ResidualMode residual = ResidualMode::ToOther;
    std::map<std::string, StemParams> stems;

    StemParams& stem(const std::string& name) { return stems[name]; }
    StemParams stemOr(const std::string& name) const {
        auto it = stems.find(name);
        return it == stems.end() ? StemParams{} : it->second;
    }
};

// A stretch of the song with its own post-processing. Created from the
// sections the analysis finds, or drawn by hand.
struct SectionOverride {
    std::string label;
    double start = 0.0, end = 0.0;   // seconds
    bool enabled = true;
    PostSettings post;
};

enum class Quality { Draft, High, Highest, Extreme };
enum class EnsembleMode { Specialists, AverageAll };

struct InferenceSettings {
    Quality quality = Quality::Highest;
    EnsembleMode ensemble = EnsembleMode::Specialists;
    int shiftsOverride = -1;       // -1 = from quality
    float overlapOverride = -1.0f;
    int device = 0;                // 0 auto, 1 gpu, 2 cpu
};

struct SeparationSettings {
    std::vector<std::string> stems = sixStems();
    InferenceSettings inference;
    PostSettings post;
    std::vector<SectionOverride> overrides;
    float overrideCrossfadeMs = 60.0f;
};

// Discovery and one-shot settings ---------------------------------------------

struct EventSettings {
    float sensitivity = 0.5f;      // 0..1, onset threshold
    float minGapMs = 40.0f;
    int clusters = 0;              // 0 = automatic
    int maxClusters = 12;
    float maxLengthMs = 1500.0f;
    float tailDb = -50.0f;         // trim the clip where it falls below this
    bool normalise = true;
    int clipsPerCluster = 0;       // 0 = all; otherwise the N cleanest
};

struct LayerSettings {
    int components = 8;
    int iterations = 120;
    float maskExponent = 1.0f;
};

// A painted region of the spectrogram that defines a sound to pull out.
struct QueryRegion {
    double t0 = 0, t1 = 0;     // seconds
    float f0 = 0, f1 = 0;      // Hz
};

const char* qualityName(Quality q);
void qualityDefaults(Quality q, int& shifts, float& overlap);
const char* residualName(ResidualMode m);

} // namespace stm
