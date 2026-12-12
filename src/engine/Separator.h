// The whole separation: model ensemble, then post-processing.
#pragma once

#include "Audio.h"
#include "Demucs.h"
#include "Settings.h"

namespace stm {

struct RawStems {
    int sampleRate = 44100;
    std::vector<std::string> names;
    std::vector<Audio> audio;   // model output, stereo, before post-processing
    Audio mix;                  // the stereo mixture at the model rate
    std::string deviceNote;     // "GPU (DirectML)" etc.
    std::vector<std::string> loadNotes;   // per network: device, and why
    const Audio* find(const std::string& name) const;
};

struct ModelPlanEntry {
    const ModelInfo* model = nullptr;
    std::vector<std::string> use;   // which of its outputs feed the ensemble
};

// Which networks run, and which of their outputs are used, for the requested
// stems. Exposed so the UI can show it.
std::vector<ModelPlanEntry> planEnsemble(const std::vector<ModelInfo>& models,
                                         const std::vector<std::string>& stems,
                                         EnsembleMode mode, std::string* error);

bool runModels(const Audio& input, const std::vector<ModelInfo>& models,
               const SeparationSettings& settings, RawStems& out,
               const Progress& progress, std::string* error);

struct FinalStems {
    std::vector<std::string> names;
    std::vector<Audio> audio;
};

// Cheap relative to runModels; re-run whenever a post knob moves.
FinalStems postProcess(const RawStems& raw, const SeparationSettings& settings,
                       const Progress& progress = {});

} // namespace stm
