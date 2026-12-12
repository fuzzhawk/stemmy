#include "Separator.h"

#include <algorithm>
#include <cmath>
#include <set>

namespace stm {

const Audio* RawStems::find(const std::string& name) const {
    for (size_t i = 0; i < names.size(); ++i) if (names[i] == name) return &audio[i];
    return nullptr;
}

const char* qualityName(Quality q) {
    switch (q) {
    case Quality::Draft: return "draft";
    case Quality::High: return "high";
    case Quality::Highest: return "highest";
    case Quality::Extreme: return "extreme";
    }
    return "highest";
}

void qualityDefaults(Quality q, int& shifts, float& overlap) {
    switch (q) {
    case Quality::Draft: shifts = 0; overlap = 0.1f; break;
    case Quality::High: shifts = 1; overlap = 0.25f; break;
    case Quality::Highest: shifts = 2; overlap = 0.5f; break;
    case Quality::Extreme: shifts = 6; overlap = 0.75f; break;
    }
}

const char* residualName(ResidualMode m) {
    switch (m) {
    case ResidualMode::Discard: return "discard";
    case ResidualMode::ToOther: return "other";
    case ResidualMode::OwnStem: return "stem";
    }
    return "other";
}

static bool contains(const std::vector<std::string>& v, const std::string& s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

std::vector<ModelPlanEntry> planEnsemble(const std::vector<ModelInfo>& models,
                                         const std::vector<std::string>& stems,
                                         EnsembleMode mode, std::string* err) {
    std::vector<ModelPlanEntry> plan(models.size());
    for (size_t i = 0; i < models.size(); ++i) plan[i].model = &models[i];

    for (const std::string& stem : stems) {
        // Candidates: networks trusted for this stem.
        std::vector<size_t> cands;
        for (size_t i = 0; i < models.size(); ++i)
            if (contains(models[i].take, stem)) cands.push_back(i);
        if (stem == "other") {
            // "other" means "what the other requested stems do not cover", so
            // it only makes sense from a network that also separates all of
            // them; a 4-stem network's "other" still contains guitar and piano.
            std::vector<size_t> covering;
            for (size_t i : cands) {
                bool all = true;
                for (const auto& s : stems) if (!contains(models[i].sources, s)) all = false;
                if (all) covering.push_back(i);
            }
            if (!covering.empty()) cands = covering;
        }
        if (cands.empty()) {
            if (err) *err = "no installed model separates \"" + stem + "\"";
            return {};
        }
        if (mode == EnsembleMode::Specialists) {
            size_t best = SIZE_MAX;
            for (size_t i : cands) best = std::min(best, models[i].take.size());
            for (size_t i : cands)
                if (models[i].take.size() == best) plan[i].use.push_back(stem);
        } else {
            for (size_t i : cands) plan[i].use.push_back(stem);
        }
    }
    plan.erase(std::remove_if(plan.begin(), plan.end(), [](const ModelPlanEntry& e) { return e.use.empty(); }),
               plan.end());
    return plan;
}

bool runModels(const Audio& input, const std::vector<ModelInfo>& models,
               const SeparationSettings& settings, RawStems& out,
               const Progress& progress, std::string* err) {
    if (models.empty()) { if (err) *err = "no models installed"; return false; }
    const int sr = models.front().sampleRate;
    progress(0.0f, "preparing audio");
    Audio mix = toStereo(input.sampleRate == sr ? input : resample(input, sr));
    mix.sampleRate = sr;

    auto plan = planEnsemble(models, settings.stems, settings.inference.ensemble, err);
    if (plan.empty()) return false;

    InferenceOptions opt;
    qualityDefaults(settings.inference.quality, opt.shifts, opt.overlap);
    if (settings.inference.shiftsOverride >= 0) opt.shifts = settings.inference.shiftsOverride;
    if (settings.inference.overlapOverride >= 0) opt.overlap = settings.inference.overlapOverride;
    const Device device = settings.inference.device == 1 ? Device::Gpu
                        : settings.inference.device == 2 ? Device::Cpu : Device::Auto;

    out = RawStems{};
    out.sampleRate = sr;
    out.mix = mix;
    std::map<std::string, int> counts;
    std::map<std::string, Audio> sums;
    std::set<std::string> devices;

    const float span = 1.0f / plan.size();
    for (size_t p = 0; p < plan.size(); ++p) {
        DemucsNetwork net;
        progress(p * span, "loading " + plan[p].model->name);
        if (!net.load(*plan[p].model, device, err)) return false;
        devices.insert(net.onGpu() ? "GPU (DirectML)" : "CPU");
        out.loadNotes.push_back(net.note());
        std::vector<Audio> res;
        if (!applyNetwork(net, mix, opt, res, progress, p * span, span, err)) return false;
        for (const std::string& stem : plan[p].use) {
            const auto& srcs = plan[p].model->sources;
            const size_t idx = std::find(srcs.begin(), srcs.end(), stem) - srcs.begin();
            if (idx >= res.size()) continue;
            auto it = sums.find(stem);
            if (it == sums.end()) sums.emplace(stem, std::move(res[idx]));
            else it->second.mixIn(res[idx]);
            counts[stem]++;
        }
    }
    // Last line of defence: separated stems are never much louder than the
    // mixture they came from. If they are, the networks produced noise.
    const float mixPeak = std::max(1e-4f, mix.peak());
    for (const auto& [stem, a] : sums) {
        const float p = a.peak() / std::max(1, counts[stem]);
        if (!std::isfinite(p) || p > 8.0f * mixPeak + 0.5f) {
            if (err) *err = "the \"" + stem + "\" output is invalid (peak " + std::to_string(p) + " vs mix " + std::to_string(mixPeak)
                          + ") - a model or GPU driver problem; run stemmy-cli selftest";
            return false;
        }
    }
    for (const std::string& stem : settings.stems) {
        auto it = sums.find(stem);
        if (it == sums.end()) continue;
        Audio a = std::move(it->second);
        const float g = 1.0f / counts[stem];
        for (auto& ch : a.channels) for (float& v : ch) v *= g;
        out.names.push_back(stem);
        out.audio.push_back(std::move(a));
    }
    for (const auto& d : devices) out.deviceNote += (out.deviceNote.empty() ? "" : " + ") + d;
    progress(1.0f, "models done");
    return true;
}

} // namespace stm
