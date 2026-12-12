// Up-front analysis: what is in the track, where, and how it is organised.
#pragma once

#include "Audio.h"
#include "Demucs.h"
#include "Events.h"
#include "Settings.h"

#include <string>
#include <vector>

namespace stm {

struct Section {
    double start = 0, end = 0;
    std::string label;       // "A", "B", "A'"...
    std::string key;
    float loudnessDb = -120;
};

// Where one stem (or layer) is audible.
struct Presence {
    std::string name;
    float hopSeconds = 0.5f;
    std::vector<float> db;                       // level per hop
    std::vector<std::pair<double, double>> active;   // merged active spans, seconds
    float coverage = 0;                          // fraction of the song active
};

// A log-frequency magnitude image for display and region painting.
struct SpectrumImage {
    int frames = 0, bins = 0;
    double hopSeconds = 0;
    float fmin = 30, fmax = 16000;
    std::vector<float> db;   // frames x bins
    float binToHz(float b) const;
    float hzToBin(float hz) const;
};

struct AnalysisResult {
    double duration = 0;
    int sampleRate = 44100;
    float bpm = 0;
    float bpmConfidence = 0;
    std::vector<double> beats;
    std::string key;
    float keyConfidence = 0;
    std::vector<Section> sections;
    std::vector<Presence> presence;   // instrument timeline
    EventMap events;
    SpectrumImage spectrum;
    std::vector<float> waveMin, waveMax;   // overview, 1 value per `overviewHop` samples
    int overviewHop = 256;
};

struct AnalysisOptions {
    bool tempo = true;
    bool key = true;
    bool sections = true;
    bool events = true;
    bool instrumentTimeline = true;   // needs models: a draft separation pass
    EventSettings eventSettings;
    std::string modelsDir;
    int device = 0;
};

bool analyse(const Audio& input, const AnalysisOptions& options, AnalysisResult& out,
             const Progress& progress, std::string* error);

// Building blocks, also used by the tests.
std::vector<float> analysisMono(const Audio& in, int sampleRate);
std::vector<float> onsetEnvelope(const std::vector<float>& mono, int sampleRate, int hop, double& fps);
float estimateTempo(const std::vector<float>& envelope, double fps, float& confidence);
std::vector<double> trackBeats(const std::vector<float>& envelope, double fps, float bpm);
std::string estimateKey(const std::vector<float>& mono, int sampleRate, double t0, double t1, float& confidence);
std::vector<Section> findSections(const std::vector<float>& mono, int sampleRate,
                                  const std::vector<double>& beats, double duration);
Presence measurePresence(const std::string& name, const Audio& stem, float hopSeconds);
SpectrumImage spectrumImage(const std::vector<float>& mono, int sampleRate);

std::string analysisToJson(const AnalysisResult& r);

} // namespace stm
