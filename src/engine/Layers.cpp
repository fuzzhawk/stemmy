#include "Layers.h"
#include "Fft.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <functional>
#include <thread>

namespace stm {

namespace {

constexpr int kNfft = 4096;
constexpr int kHop = 1024;

// Pools FFT bins into roughly log-spaced bands: NMF on 2049 bins over a whole
// song is needlessly slow, and the masks are interpolated back afterwards.
struct BandMap {
    std::vector<int> bandOf;          // per FFT bin
    std::vector<float> centre;        // band centre, in FFT bins
    int bands = 0;
};

BandMap makeBands(int bins, int target = 320) {
    BandMap m;
    m.bandOf.resize(bins);
    std::vector<int> start;
    double prev = -1;
    for (int b = 0; b < target; ++b) {
        const double f = std::floor(std::pow(double(bins), double(b) / target)) - 1 + b * 0.0;
        const int s = std::max(0, static_cast<int>(std::max(f, prev + 1)));
        if (s >= bins) break;
        start.push_back(s);
        prev = s;
    }
    // Ensure low bins are individual and the tail covers the rest.
    m.bands = static_cast<int>(start.size());
    m.centre.resize(m.bands);
    for (int b = 0; b < m.bands; ++b) {
        const int a = start[b], e = b + 1 < m.bands ? start[b + 1] : bins;
        for (int f = a; f < e; ++f) m.bandOf[f] = b;
        m.centre[b] = 0.5f * (a + e - 1);
    }
    return m;
}

void parallelFor(int n, const std::function<void(int, int)>& fn) {
    const int threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    if (n < 64 || threads == 1) { fn(0, n); return; }
    std::vector<std::thread> pool;
    const int chunk = (n + threads - 1) / threads;
    for (int t = 0; t < threads; ++t) {
        const int a = t * chunk, b = std::min(n, a + chunk);
        if (a < b) pool.emplace_back(fn, a, b);
    }
    for (auto& th : pool) th.join();
}

// KL-divergence NMF, V (F x T) ~ W (F x K) H (K x T). Columns of W below
// `fixedCols` are held constant.
void nmf(const std::vector<float>& V, int F, int T, int K, std::vector<float>& W, std::vector<float>& H,
         int fixedCols, int iters, const Progress& progress, float pBase, float pSpan) {
    std::vector<float> R(static_cast<size_t>(F) * T);
    auto updateRatio = [&]() {
        parallelFor(T, [&](int a, int b) {
            for (int t = a; t < b; ++t)
                for (int f = 0; f < F; ++f) {
                    double s = 1e-9;
                    for (int k = 0; k < K; ++k) s += W[static_cast<size_t>(f) * K + k] * H[static_cast<size_t>(k) * T + t];
                    R[static_cast<size_t>(f) * T + t] = static_cast<float>(V[static_cast<size_t>(f) * T + t] / s);
                }
        });
    };
    std::vector<double> wsum(K);
    for (int it = 0; it < iters; ++it) {
        if (progress.cancelled()) return;
        // H update.
        updateRatio();
        for (int k = 0; k < K; ++k) { wsum[k] = 1e-9; for (int f = 0; f < F; ++f) wsum[k] += W[static_cast<size_t>(f) * K + k]; }
        parallelFor(T, [&](int a, int b) {
            for (int t = a; t < b; ++t)
                for (int k = 0; k < K; ++k) {
                    double num = 0;
                    for (int f = 0; f < F; ++f) num += W[static_cast<size_t>(f) * K + k] * R[static_cast<size_t>(f) * T + t];
                    H[static_cast<size_t>(k) * T + t] *= static_cast<float>(num / wsum[k]);
                }
        });
        // W update.
        if (fixedCols < K) {
            updateRatio();
            std::vector<double> hsum(K, 1e-9);
            for (int k = 0; k < K; ++k) for (int t = 0; t < T; ++t) hsum[k] += H[static_cast<size_t>(k) * T + t];
            parallelFor(F, [&](int a, int b) {
                for (int f = a; f < b; ++f)
                    for (int k = fixedCols; k < K; ++k) {
                        double num = 0;
                        for (int t = 0; t < T; ++t) num += R[static_cast<size_t>(f) * T + t] * H[static_cast<size_t>(k) * T + t];
                        W[static_cast<size_t>(f) * K + k] *= static_cast<float>(num / hsum[k]);
                    }
            });
            // Keep templates unit-sum so activations carry the level.
            for (int k = fixedCols; k < K; ++k) {
                double s = 1e-12;
                for (int f = 0; f < F; ++f) s += W[static_cast<size_t>(f) * K + k];
                for (int f = 0; f < F; ++f) W[static_cast<size_t>(f) * K + k] /= static_cast<float>(s);
                for (int t = 0; t < T; ++t) H[static_cast<size_t>(k) * T + t] *= static_cast<float>(s);
            }
        }
        progress(pBase + pSpan * float(it + 1) / iters, "factorising");
    }
}

std::vector<float> pooledMagnitude(const std::vector<float>& mono, const BandMap& bm, int& T) {
    Stft stft(kNfft, kHop);
    T = stft.framesFor(mono.size());
    std::vector<float> V(static_cast<size_t>(bm.bands) * T, 0.0f);
    std::vector<cf> fr(stft.bins());
    for (int t = 0; t < T; ++t) {
        stft.analyseFrame(mono.data(), mono.size(), t, fr.data());
        for (int f = 0; f < stft.bins(); ++f) V[static_cast<size_t>(bm.bandOf[f]) * T + t] += std::abs(fr[f]);
    }
    return V;
}

void randomInit(std::vector<float>& m, size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(0.1f, 1.0f);
    m.resize(n);
    for (float& v : m) v = u(rng);
}

// Applies a per-band, per-frame mask (bands x T) to every channel of `source`.
Audio applyBandMask(const Audio& source, const BandMap& bm, const std::vector<float>& mask, int T) {
    Stft stft(kNfft, kHop);
    const size_t N = source.frames();
    Audio out = Audio::silent(source.channelCount(), N, source.sampleRate);
    const int F = stft.bins();
    // Linear interpolation between band centres.
    std::vector<int> lo(F), hi(F);
    std::vector<float> frac(F);
    for (int f = 0; f < F; ++f) {
        const int b = bm.bandOf[f];
        int b2 = (f >= bm.centre[b]) ? std::min(bm.bands - 1, b + 1) : std::max(0, b - 1);
        const float c1 = bm.centre[b], c2 = bm.centre[b2];
        lo[f] = b; hi[f] = b2;
        frac[f] = (b2 == b || c2 == c1) ? 0.0f : std::clamp((f - c1) / (c2 - c1), 0.0f, 1.0f);
    }
    std::vector<cf> fr(F);
    for (int c = 0; c < source.channelCount(); ++c) {
        auto acc = stft.makeAccumulator(N);
        for (int t = 0; t < T; ++t) {
            stft.analyseFrame(source.channels[c].data(), N, t, fr.data());
            for (int f = 0; f < F; ++f) {
                const float m = mask[static_cast<size_t>(lo[f]) * T + t] * (1 - frac[f]) + mask[static_cast<size_t>(hi[f]) * T + t] * frac[f];
                fr[f] *= m;
            }
            stft.synthesiseFrame(fr.data(), t, acc);
        }
        out.channels[c] = stft.finish(acc);
    }
    return out;
}

} // namespace

bool discoverLayers(const Audio& source, const LayerSettings& s, LayerModel& out, const Progress& progress) {
    progress(0.0f, "spectrogram");
    const BandMap bm = makeBands(kNfft / 2 + 1);
    int T = 0;
    const std::vector<float> V = pooledMagnitude(source.mono(), bm, T);
    const int F = bm.bands, K = std::clamp(s.components, 1, 64);
    std::mt19937 rng(42);
    std::vector<float> W, H;
    randomInit(W, static_cast<size_t>(F) * K, rng);
    randomInit(H, static_cast<size_t>(K) * T, rng);
    nmf(V, F, T, K, W, H, 0, std::max(10, s.iterations), progress, 0.05f, 0.9f);
    if (progress.cancelled()) return false;

    out = LayerModel{};
    out.sampleRate = source.sampleRate;
    out.nfft = kNfft;
    out.hop = kHop;
    out.frames = T;
    out.bins = F;
    double total = 0;
    std::vector<double> energy(K, 0.0);
    for (int k = 0; k < K; ++k) {
        double ws = 0;
        for (int f = 0; f < F; ++f) ws += W[static_cast<size_t>(f) * K + k];
        double hs = 0;
        for (int t = 0; t < T; ++t) hs += H[static_cast<size_t>(k) * T + t];
        energy[k] = ws * hs;
        total += energy[k];
    }
    for (int k = 0; k < K; ++k) {
        Layer L;
        L.spectrum.resize(F);
        double cen = 0, sum = 1e-12, geo = 0;
        for (int f = 0; f < F; ++f) {
            const float w = W[static_cast<size_t>(f) * K + k];
            L.spectrum[f] = w;
            const double hz = bm.centre[f] * source.sampleRate / kNfft;
            cen += w * hz; sum += w; geo += std::log(w + 1e-12);
        }
        L.centroidHz = static_cast<float>(cen / sum);
        L.flatness = static_cast<float>(std::exp(geo / F) / (sum / F));
        L.activation.assign(H.begin() + static_cast<size_t>(k) * T, H.begin() + static_cast<size_t>(k + 1) * T);
        const float hmax = *std::max_element(L.activation.begin(), L.activation.end());
        int on = 0;
        for (float v : L.activation) if (v > hmax * 0.1f) ++on;
        L.activity = float(on) / std::max(1, T);
        L.energyShare = static_cast<float>(energy[k] / (total + 1e-12));
        // Peakiness of the template separates tonal from noisy layers.
        const char* range = L.centroidHz < 250 ? "low" : L.centroidHz < 2000 ? "mid" : "high";
        const char* kind = L.flatness < 0.05f ? "tonal" : L.flatness < 0.25f ? "textured" : "noisy";
        const char* motion = L.activity < 0.15f ? " hits" : L.activity > 0.6f ? " bed" : "";
        L.name = std::string(range) + " " + kind + motion;
        L.group = k;
        out.layers.push_back(std::move(L));
    }
    // Loudest first; groups follow.
    std::sort(out.layers.begin(), out.layers.end(), [](const Layer& a, const Layer& b) { return a.energyShare > b.energyShare; });
    for (size_t i = 0; i < out.layers.size(); ++i) out.layers[i].group = static_cast<int>(i);
    progress(1.0f, "layers found");
    return true;
}

std::vector<std::pair<int, Audio>> renderLayerGroups(const Audio& source, const LayerModel& model, float p) {
    const BandMap bm = makeBands(kNfft / 2 + 1);
    const int F = model.bins, T = model.frames;
    std::vector<int> groups;
    for (const auto& L : model.layers) if (L.include && std::find(groups.begin(), groups.end(), L.group) == groups.end()) groups.push_back(L.group);
    std::sort(groups.begin(), groups.end());
    // Per-layer reconstruction raised to p, then normalised across all layers.
    std::vector<float> total(static_cast<size_t>(F) * T, 1e-9f);
    auto layerAt = [&](const Layer& L, int f, int t) { return std::pow(L.spectrum[f] * L.activation[t], p); };
    for (const auto& L : model.layers)
        for (int f = 0; f < F; ++f) for (int t = 0; t < T; ++t) total[static_cast<size_t>(f) * T + t] += layerAt(L, f, t);
    std::vector<std::pair<int, Audio>> out;
    for (int g : groups) {
        std::vector<float> mask(static_cast<size_t>(F) * T, 0.0f);
        for (const auto& L : model.layers) {
            if (L.group != g || !L.include) continue;
            for (int f = 0; f < F; ++f) for (int t = 0; t < T; ++t) mask[static_cast<size_t>(f) * T + t] += layerAt(L, f, t);
        }
        for (size_t i = 0; i < mask.size(); ++i) mask[i] /= total[i];
        out.emplace_back(g, applyBandMask(source, bm, mask, T));
    }
    return out;
}

bool extractByExample(const Audio& source, const std::vector<QueryRegion>& regions,
                      int targetK, int backK, float strength,
                      Audio& target, Audio& rest, const Progress& progress, std::string* err) {
    if (regions.empty()) { if (err) *err = "paint at least one region first"; return false; }
    progress(0.0f, "spectrogram");
    const BandMap bm = makeBands(kNfft / 2 + 1);
    int T = 0;
    const std::vector<float> V = pooledMagnitude(source.mono(), bm, T);
    const int F = bm.bands;
    const int sr = source.sampleRate;
    // The example: frames inside any region, with bands outside that region's
    // frequency range attenuated so the templates describe only the painted sound.
    std::vector<int> cols;
    std::vector<float> ex;
    for (const auto& r : regions) {
        const int t0 = std::max(0, static_cast<int>(r.t0 * sr / kHop)), t1 = std::min(T, static_cast<int>(r.t1 * sr / kHop) + 1);
        for (int t = t0; t < t1; ++t) cols.push_back(t);
    }
    if (cols.empty()) { if (err) *err = "the painted regions are outside the track"; return false; }
    const int TE = static_cast<int>(cols.size());
    ex.assign(static_cast<size_t>(F) * TE, 0.0f);
    {
        int c = 0;
        for (const auto& r : regions) {
            const int t0 = std::max(0, static_cast<int>(r.t0 * sr / kHop)), t1 = std::min(T, static_cast<int>(r.t1 * sr / kHop) + 1);
            const float lo = std::min(r.f0, r.f1), hi = std::max(r.f0, r.f1);
            for (int t = t0; t < t1; ++t, ++c)
                for (int f = 0; f < F; ++f) {
                    const float hz = bm.centre[f] * sr / kNfft;
                    const float g = (hz >= lo && hz <= hi) ? 1.0f : 0.01f;
                    ex[static_cast<size_t>(f) * TE + c] = V[static_cast<size_t>(f) * T + t] * g;
                }
        }
    }
    std::mt19937 rng(7);
    const int KT = std::clamp(targetK, 1, 16), KB = std::clamp(backK, 1, 32), K = KT + KB;
    std::vector<float> WT, HT;
    randomInit(WT, static_cast<size_t>(F) * KT, rng);
    randomInit(HT, static_cast<size_t>(KT) * TE, rng);
    nmf(ex, F, TE, KT, WT, HT, 0, 80, progress, 0.05f, 0.25f);
    if (progress.cancelled()) return false;
    std::vector<float> W(static_cast<size_t>(F) * K), H;
    randomInit(W, W.size(), rng);
    for (int f = 0; f < F; ++f) {
        for (int k = 0; k < KT; ++k) W[static_cast<size_t>(f) * K + k] = WT[static_cast<size_t>(f) * KT + k];
    }
    randomInit(H, static_cast<size_t>(K) * T, rng);
    nmf(V, F, T, K, W, H, KT, 100, progress, 0.3f, 0.6f);
    if (progress.cancelled()) return false;
    progress(0.92f, "rendering");
    std::vector<float> mask(static_cast<size_t>(F) * T), inv(mask.size());
    const float p = std::max(0.25f, strength);
    for (int f = 0; f < F; ++f)
        for (int t = 0; t < T; ++t) {
            double a = 0, b = 0;
            for (int k = 0; k < KT; ++k) a += W[static_cast<size_t>(f) * K + k] * H[static_cast<size_t>(k) * T + t];
            for (int k = KT; k < K; ++k) b += W[static_cast<size_t>(f) * K + k] * H[static_cast<size_t>(k) * T + t];
            const double pa = std::pow(a, p), pb = std::pow(b, p);
            const float m = static_cast<float>(pa / (pa + pb + 1e-12));
            mask[static_cast<size_t>(f) * T + t] = m;
            inv[static_cast<size_t>(f) * T + t] = 1.0f - m;
        }
    target = applyBandMask(source, bm, mask, T);
    rest = applyBandMask(source, bm, inv, T);
    progress(1.0f, "done");
    return true;
}

} // namespace stm
