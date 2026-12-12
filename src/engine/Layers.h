// Layer discovery: non-negative matrix factorisation of the magnitude
// spectrogram into spectral templates and their activations over time, so
// sounds that no model was trained on - a pad, an arpeggio, a riser - can be
// found and pulled out. Also query-by-example from a painted region.
#pragma once

#include "Audio.h"
#include "Demucs.h"
#include "Settings.h"

#include <string>
#include <vector>

namespace stm {

struct Layer {
    std::string name;
    int group = 0;            // layers in the same group are exported together
    bool include = true;
    float centroidHz = 0;
    float flatness = 0;
    float activity = 0;       // fraction of frames where it is active
    float energyShare = 0;
    std::vector<float> spectrum;     // template, bins
    std::vector<float> activation;   // frames
};

struct LayerModel {
    int sampleRate = 44100;
    int nfft = 2048, hop = 512;
    int frames = 0, bins = 0;
    std::vector<Layer> layers;
    std::string source = "mix";
};

bool discoverLayers(const Audio& source, const LayerSettings& settings, LayerModel& out,
                    const Progress& progress);

// Renders one Audio per group (in ascending group order) by Wiener-style
// soft masking of the source with the groups' share of the model.
std::vector<std::pair<int, Audio>> renderLayerGroups(const Audio& source, const LayerModel& model,
                                                     float maskExponent);

// Extracts what sounds like the painted regions: templates learned inside the
// regions are held fixed while free components explain everything else.
// `target` receives the matching sound, `rest` the remainder.
bool extractByExample(const Audio& source, const std::vector<QueryRegion>& regions,
                      int targetComponents, int backgroundComponents, float strength,
                      Audio& target, Audio& rest, const Progress& progress, std::string* error);

} // namespace stm
