#include "Separator.h"

#include <algorithm>
#include <cmath>

namespace stm {

namespace {

constexpr int kNfft = 4096;
constexpr int kHop = 1024;

float smoothstep(float e0, float e1, float x) {
    if (e1 <= e0) return x >= e1 ? 1.0f : 0.0f;
    const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Fourth-order Butterworth magnitude responses, applied as zero-phase gains.
float highpassGain(float f, float fc) {
    if (fc <= 0.0f) return 1.0f;
    const float r = f / fc;
    const float r8 = r * r * r * r * r * r * r * r;
    return std::sqrt(r8 / (1.0f + r8));
}
float lowpassGain(float f, float fc) {
    if (fc <= 0.0f) return 1.0f;
    const float r = f / fc;
    const float r8 = r * r * r * r * r * r * r * r;
    return std::sqrt(1.0f / (1.0f + r8));
}

void applyGate(std::vector<float>& l, std::vector<float>& r, int sr, float thresholdDb, float releaseMs) {
    if (thresholdDb <= -119.0f) return;
    const float thr = std::pow(10.0f, thresholdDb / 20.0f);
    const float att = std::exp(-1.0f / (0.001f * sr));
    const float rel = std::exp(-1.0f / (std::max(1.0f, releaseMs) * 0.001f * sr));
    const float envA = std::exp(-1.0f / (0.005f * sr));
    float env = 0.0f, gain = 0.0f;
    const int hold = static_cast<int>(0.03f * sr);
    int holdLeft = 0;
    for (size_t i = 0; i < l.size(); ++i) {
        const float x = std::max(std::fabs(l[i]), std::fabs(r[i]));
        env = x > env ? x : envA * env + (1 - envA) * x;
        float target;
        if (env >= thr) { target = 1.0f; holdLeft = hold; }
        else if (holdLeft > 0) { target = 1.0f; --holdLeft; }
        else target = 0.0f;
        gain = target > gain ? att * gain + (1 - att) * target : rel * gain + (1 - rel) * target;
        l[i] *= gain;
        r[i] *= gain;
    }
}

// One full post-processing pass with a single settings block.
FinalStems processOnce(const RawStems& raw, const SeparationSettings& s, const PostSettings& post) {
    Stft stft(kNfft, kHop);
    const int S = static_cast<int>(raw.names.size());
    const size_t N = raw.mix.frames();
    const int sr = raw.sampleRate;

    FinalStems out;
    out.names = raw.names;
    out.audio.assign(S, Audio::silent(2, N, sr));
    const bool residualStem = post.residual == ResidualMode::OwnStem;
    Audio residual = Audio::silent(2, N, sr);

    std::vector<StemParams> params(S);
    for (int j = 0; j < S; ++j) params[j] = post.stemOr(raw.names[j]);
    const int otherIndex = static_cast<int>(std::find(raw.names.begin(), raw.names.end(), "other") - raw.names.begin());

    // Per-stem constant tables.
    const int F = stft.bins();
    std::vector<std::vector<float>> band(S, std::vector<float>(F));
    std::vector<float> gain(S), floorGain(S);
    for (int j = 0; j < S; ++j) {
        const StemParams& p = params[j];
        for (int f = 0; f < F; ++f) {
            const float hz = float(f) * sr / kNfft;
            band[j][f] = highpassGain(hz, p.lowCutHz) * lowpassGain(hz, p.highCutHz);
        }
        gain[j] = std::pow(10.0f, p.gainDb / 20.0f);
        floorGain[j] = std::pow(10.0f, std::min(0.0f, p.bleedReductionDb) / 20.0f);
    }
    const int iters = std::max(1, post.maskIterations);
    const int T = stft.framesFor(N);

    // Frame by frame: whole-track spectrograms of six stems would not fit in
    // memory for a long song, and every operation here is local to a bin.
    for (int c = 0; c < 2; ++c) {
        std::vector<Stft::Accumulator> acc;
        for (int j = 0; j < S; ++j) acc.push_back(stft.makeAccumulator(N));
        Stft::Accumulator racc = stft.makeAccumulator(N);
        std::vector<cf> X(F), Rf(F);
        std::vector<std::vector<cf>> Sj(S, std::vector<cf>(F)), M(S, std::vector<cf>(F)), Y(S, std::vector<cf>(F));
        std::vector<std::vector<float>> mask(S, std::vector<float>(F));
        std::vector<float> powj(S);
        for (int t = 0; t < T; ++t) {
            stft.analyseFrame(raw.mix.channels[c].data(), N, t, X.data());
            for (int j = 0; j < S; ++j) stft.analyseFrame(raw.audio[j].channels[c].data(), N, t, Sj[j].data());
            for (int f = 0; f < F; ++f) {
                for (int it = 0; it < iters; ++it) {
                    float total = 1e-12f;
                    for (int j = 0; j < S; ++j) {
                        const float m = std::abs(it == 0 ? Sj[j][f] : M[j][f]);
                        powj[j] = std::pow(m, params[j].maskExponent);
                        total += powj[j];
                    }
                    for (int j = 0; j < S; ++j) {
                        mask[j][f] = powj[j] / total;
                        M[j][f] = X[f] * mask[j][f];
                    }
                }
                cf r = X[f];
                for (int j = 0; j < S; ++j) {
                    const StemParams& p = params[j];
                    cf y = Sj[j][f] * (1.0f - p.maskAmount) + M[j][f] * p.maskAmount;
                    r -= y;
                    if (p.bleedThreshold > 0.0f) {
                        const float k = smoothstep(p.bleedThreshold * 0.5f, p.bleedThreshold, mask[j][f]);
                        y *= floorGain[j] + (1.0f - floorGain[j]) * k;
                    }
                    Y[j][f] = y * band[j][f];
                }
                Rf[f] = r;
            }
            for (int j = 0; j < S; ++j) stft.synthesiseFrame(Y[j].data(), t, acc[j]);
            if (post.residual != ResidualMode::Discard) stft.synthesiseFrame(Rf.data(), t, racc);
        }
        for (int j = 0; j < S; ++j) {
            std::vector<float> wave = stft.finish(acc[j]);
            for (size_t i = 0; i < N; ++i) out.audio[j].channels[c][i] = wave[i] * gain[j];
        }
        if (post.residual != ResidualMode::Discard) residual.channels[c] = stft.finish(racc);
    }

    if (post.residual == ResidualMode::ToOther && otherIndex < S) {
        const float g = std::pow(10.0f, params[otherIndex].gainDb / 20.0f);
        out.audio[otherIndex].mixIn(residual, g);
    }
    for (int j = 0; j < S; ++j)
        applyGate(out.audio[j].channels[0], out.audio[j].channels[1], sr, params[j].gateDb, params[j].gateReleaseMs);
    if (residualStem) {
        out.names.push_back("residual");
        out.audio.push_back(std::move(residual));
    }
    return out;
}

} // namespace

FinalStems postProcess(const RawStems& raw, const SeparationSettings& s, const Progress& progress) {
    progress(0.0f, "post-processing");
    FinalStems base = processOnce(raw, s, s.post);
    std::vector<const SectionOverride*> active;
    for (const auto& o : s.overrides) if (o.enabled && o.end > o.start) active.push_back(&o);
    const size_t N = raw.mix.frames();
    const int sr = raw.sampleRate;
    const float fade = std::max(1.0f, s.overrideCrossfadeMs * 0.001f * sr);
    for (size_t k = 0; k < active.size(); ++k) {
        if (progress.cancelled()) break;
        progress(float(k + 1) / (active.size() + 1), "section: " + active[k]->label);
        // Each override processes the whole track with its own settings - the
        // masks depend on context, so cutting first would change the result at
        // the edges - and is then cross-faded in over its time range.
        FinalStems alt = processOnce(raw, s, active[k]->post);
        const double a = active[k]->start * sr, b = active[k]->end * sr;
        std::vector<float> w(N);
        for (size_t i = 0; i < N; ++i) {
            const double x = double(i);
            const float in = smoothstep(float(a - fade / 2), float(a + fade / 2), float(x));
            const float outw = 1.0f - smoothstep(float(b - fade / 2), float(b + fade / 2), float(x));
            w[i] = std::min(in, outw);
        }
        for (size_t j = 0; j < base.names.size(); ++j) {
            size_t aj = std::find(alt.names.begin(), alt.names.end(), base.names[j]) - alt.names.begin();
            if (aj >= alt.names.size()) continue;
            for (int c = 0; c < 2; ++c) {
                auto& dst = base.audio[j].channels[c];
                const auto& src = alt.audio[aj].channels[c];
                for (size_t i = 0; i < N; ++i) if (w[i] > 0) dst[i] += (src[i] - dst[i]) * w[i];
            }
        }
    }
    // Drop disabled stems last, so their energy still took part in the masks.
    FinalStems out;
    for (size_t j = 0; j < base.names.size(); ++j) {
        if (base.names[j] != "residual" && !s.post.stemOr(base.names[j]).enabled) continue;
        out.names.push_back(base.names[j]);
        out.audio.push_back(std::move(base.audio[j]));
    }
    progress(1.0f, "done");
    return out;
}

} // namespace stm
