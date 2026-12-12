#include "Analysis.h"
#include "Json.h"
#include "Separator.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace stm {

namespace {
constexpr double kPi = 3.14159265358979323846;

float hzToMel(float hz) { return 2595.0f * std::log10(1.0f + hz / 700.0f); }
float melToHz(float m) { return 700.0f * (std::pow(10.0f, m / 2595.0f) - 1.0f); }

// Triangular mel filterbank over an rfft of size nfft.
std::vector<std::vector<std::pair<int, float>>> melBank(int bands, int nfft, int sr, float fmin, float fmax) {
    std::vector<std::vector<std::pair<int, float>>> bank(bands);
    const float m0 = hzToMel(fmin), m1 = hzToMel(fmax);
    std::vector<float> edges(bands + 2);
    for (int i = 0; i < bands + 2; ++i) edges[i] = melToHz(m0 + (m1 - m0) * i / (bands + 1));
    const int bins = nfft / 2 + 1;
    for (int b = 0; b < bands; ++b) {
        for (int f = 0; f < bins; ++f) {
            const float hz = float(f) * sr / nfft;
            float w = 0;
            if (hz > edges[b] && hz <= edges[b + 1]) w = (hz - edges[b]) / (edges[b + 1] - edges[b]);
            else if (hz > edges[b + 1] && hz < edges[b + 2]) w = (edges[b + 2] - hz) / (edges[b + 2] - edges[b + 1]);
            if (w > 0) bank[b].push_back({ f, w });
        }
        if (bank[b].empty()) bank[b].push_back({ std::min(bins - 1, int(edges[b + 1] * nfft / sr)), 1.0f });
    }
    return bank;
}

} // namespace

std::vector<float> analysisMono(const Audio& in, int sr) {
    Audio m;
    m.sampleRate = in.sampleRate;
    m.channels.push_back(in.mono());
    if (in.sampleRate != sr) m = resample(m, sr);
    return m.channels[0];
}

// ---------------------------------------------------------------------------
// Onsets and tempo

std::vector<float> onsetEnvelope(const std::vector<float>& mono, int sr, int hop, double& fps) {
    const int nfft = 2048;
    Stft stft(nfft, hop);
    int frames = 0;
    std::vector<float> mag = stft.magnitude(mono.data(), mono.size(), frames);
    const int bins = stft.bins();
    auto bank = melBank(64, nfft, sr, 30.0f, std::min(11000.0f, sr / 2.0f - 1));
    std::vector<float> prev(64, 0.0f), env(frames, 0.0f);
    for (int t = 0; t < frames; ++t) {
        float flux = 0;
        for (int b = 0; b < 64; ++b) {
            float e = 0;
            for (auto [f, w] : bank[b]) e += mag[static_cast<size_t>(t) * bins + f] * w;
            const float l = std::log1p(100.0f * e);
            if (t > 0) flux += std::max(0.0f, l - prev[b]);
            prev[b] = l;
        }
        env[t] = flux;
    }
    // Remove the slow trend so loud sections do not dominate.
    const int w = std::max(1, static_cast<int>(0.5 * sr / hop));
    std::vector<float> out(frames);
    double run = 0;
    std::vector<double> cs(frames + 1, 0.0);
    for (int t = 0; t < frames; ++t) cs[t + 1] = cs[t] + env[t];
    for (int t = 0; t < frames; ++t) {
        const int a = std::max(0, t - w), b = std::min(frames, t + w + 1);
        run = (cs[b] - cs[a]) / (b - a);
        out[t] = std::max(0.0f, env[t] - static_cast<float>(run));
    }
    float mx = *std::max_element(out.begin(), out.end());
    if (mx > 0) for (float& v : out) v /= mx;
    fps = double(sr) / hop;
    return out;
}

float estimateTempo(const std::vector<float>& env, double fps, float& confidence) {
    const int minLag = static_cast<int>(fps * 60.0 / 220.0), maxLag = static_cast<int>(fps * 60.0 / 50.0);
    const int n = static_cast<int>(env.size());
    if (n < maxLag * 2) { confidence = 0; return 0; }
    std::vector<double> ac(maxLag + 2, 0.0);
    for (int lag = minLag; lag <= maxLag + 1; ++lag) {
        double s = 0;
        for (int t = lag; t < n; ++t) s += double(env[t]) * env[t - lag];
        ac[lag] = s / (n - lag);
    }
    double best = -1, sum = 0;
    int bestLag = minLag;
    for (int lag = minLag; lag <= maxLag; ++lag) {
        const double bpm = 60.0 * fps / lag;
        const double prior = std::exp(-0.5 * std::pow(std::log2(bpm / 120.0) / 0.9, 2));
        // Reward lags whose double also correlates (metrical support).
        double score = ac[lag] + (2 * lag <= maxLag ? 0.5 * ac[2 * lag] : 0.0);
        score *= prior;
        sum += score;
        if (score > best) { best = score; bestLag = lag; }
    }
    // Parabolic refinement.
    double lagF = bestLag;
    if (bestLag > minLag && bestLag < maxLag) {
        const double a = ac[bestLag - 1], b = ac[bestLag], c = ac[bestLag + 1];
        const double d = a - 2 * b + c;
        if (std::fabs(d) > 1e-12) lagF = bestLag + 0.5 * (a - c) / d;
    }
    confidence = static_cast<float>(sum > 0 ? std::min(1.0, best / (sum / (maxLag - minLag + 1)) / 6.0) : 0.0);
    return static_cast<float>(60.0 * fps / lagF);
}

std::vector<double> trackBeats(const std::vector<float>& env, double fps, float bpm) {
    // Dynamic-programming beat tracker (Ellis 2007).
    const int n = static_cast<int>(env.size());
    if (n == 0 || bpm <= 0) return {};
    const double period = 60.0 * fps / bpm;
    const double tightness = 100.0;
    std::vector<double> score(n), localScore(n);
    std::vector<int> back(n, -1);
    for (int t = 0; t < n; ++t) localScore[t] = env[t];
    for (int t = 0; t < n; ++t) {
        double best = -1e30; int arg = -1;
        const int lo = t - static_cast<int>(2 * period), hi = t - static_cast<int>(period / 2);
        for (int p = std::max(0, lo); p <= hi; ++p) {
            const double pen = -tightness * std::pow(std::log((t - p) / period), 2);
            const double s = score[p] + pen;
            if (s > best) { best = s; arg = p; }
        }
        score[t] = localScore[t] + (arg >= 0 ? best : 0.0);
        back[t] = arg;
    }
    // Start from the best-scoring frame in the last period.
    int t = n - 1;
    double best = -1e30;
    for (int k = std::max(0, n - static_cast<int>(period)); k < n; ++k)
        if (score[k] > best) { best = score[k]; t = k; }
    std::vector<double> beats;
    while (t >= 0) { beats.push_back(t / fps); t = back[t]; }
    std::reverse(beats.begin(), beats.end());
    return beats;
}

// ---------------------------------------------------------------------------
// Key

static void chromaOf(const float* mag, int bins, int nfft, int sr, double* chroma) {
    for (int f = 1; f < bins; ++f) {
        const double hz = double(f) * sr / nfft;
        if (hz < 55 || hz > 4200) continue;
        const double midi = 69 + 12 * std::log2(hz / 440.0);
        const int pc = ((static_cast<int>(std::lround(midi)) % 12) + 12) % 12;
        chroma[pc] += std::log1p(10.0 * mag[f]);
    }
}

std::string estimateKey(const std::vector<float>& mono, int sr, double t0, double t1, float& confidence) {
    static const double major[12] = { 6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88 };
    static const double minor[12] = { 6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17 };
    static const char* names[12] = { "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B" };
    const int nfft = 8192, hop = 4096;
    const size_t a = static_cast<size_t>(std::max(0.0, t0) * sr);
    const size_t b = std::min(mono.size(), static_cast<size_t>(t1 * sr));
    if (b <= a + nfft) { confidence = 0; return "?"; }
    Stft stft(nfft, hop);
    std::vector<cf> fr(stft.bins());
    std::vector<float> mag(stft.bins());
    double chroma[12] = {};
    const int frames = stft.framesFor(b - a);
    for (int t = 0; t < frames; ++t) {
        stft.analyseFrame(mono.data() + a, b - a, t, fr.data());
        for (int f = 0; f < stft.bins(); ++f) mag[f] = std::abs(fr[f]);
        chromaOf(mag.data(), stft.bins(), nfft, sr, chroma);
    }
    auto corr = [](const double* x, const double* p, int shift) {
        double mx = 0, mp = 0;
        for (int i = 0; i < 12; ++i) { mx += x[i]; mp += p[i]; }
        mx /= 12; mp /= 12;
        double num = 0, dx = 0, dp = 0;
        for (int i = 0; i < 12; ++i) {
            const double xv = x[(i + shift) % 12] - mx, pv = p[i] - mp;
            num += xv * pv; dx += xv * xv; dp += pv * pv;
        }
        return num / std::sqrt(dx * dp + 1e-12);
    };
    double best = -2, second = -2;
    std::string key;
    for (int k = 0; k < 12; ++k) {
        for (int m = 0; m < 2; ++m) {
            const double c = corr(chroma, m ? minor : major, k);
            if (c > best) { second = best; best = c; key = std::string(names[k]) + (m ? " minor" : " major"); }
            else if (c > second) second = c;
        }
    }
    confidence = static_cast<float>(std::clamp((best - second) * 5.0 + best * 0.5, 0.0, 1.0));
    return key;
}

// ---------------------------------------------------------------------------
// Sections: novelty on a beat-synchronous self-similarity matrix.

std::vector<Section> findSections(const std::vector<float>& mono, int sr,
                                  const std::vector<double>& beatsIn, double duration) {
    std::vector<double> beats = beatsIn;
    if (beats.size() < 16) {
        beats.clear();
        for (double t = 0; t < duration; t += 0.5) beats.push_back(t);
    }
    const int nfft = 4096, hop = 2048;
    Stft stft(nfft, hop);
    int frames = 0;
    std::vector<float> mag = stft.magnitude(mono.data(), mono.size(), frames);
    const int bins = stft.bins();
    auto bank = melBank(20, nfft, sr, 40.0f, std::min(10000.0f, sr / 2.0f - 1));
    const int D = 12 + 20 + 1;
    const int B = static_cast<int>(beats.size()) - 1;
    std::vector<std::vector<double>> feat(B, std::vector<double>(D, 0.0));
    for (int i = 0; i < B; ++i) {
        const int f0 = static_cast<int>(beats[i] * sr / hop), f1 = std::max(f0 + 1, static_cast<int>(beats[i + 1] * sr / hop));
        int count = 0;
        double energy = 0;
        for (int t = f0; t < std::min(f1, frames); ++t, ++count) {
            const float* m = mag.data() + static_cast<size_t>(t) * bins;
            chromaOf(m, bins, nfft, sr, feat[i].data());
            for (int b = 0; b < 20; ++b) {
                double e = 0;
                for (auto [f, w] : bank[b]) e += m[f] * w;
                feat[i][12 + b] += std::log1p(e);
                energy += e;
            }
        }
        if (count > 0) for (double& v : feat[i]) v /= count;
        feat[i][32] = std::log1p(energy / std::max(1, count));
    }
    // Standardise each dimension, then unit-normalise each vector.
    for (int d = 0; d < D; ++d) {
        double mu = 0, sd = 0;
        for (int i = 0; i < B; ++i) mu += feat[i][d];
        mu /= std::max(1, B);
        for (int i = 0; i < B; ++i) sd += (feat[i][d] - mu) * (feat[i][d] - mu);
        sd = std::sqrt(sd / std::max(1, B)) + 1e-9;
        for (int i = 0; i < B; ++i) feat[i][d] = (feat[i][d] - mu) / sd;
    }
    for (auto& f : feat) {
        double n = 0;
        for (double v : f) n += v * v;
        n = std::sqrt(n) + 1e-9;
        for (double& v : f) v /= n;
    }
    auto sim = [&](int i, int j) {
        double s = 0;
        for (int d = 0; d < D; ++d) s += feat[i][d] * feat[j][d];
        return s;
    };
    // Foote novelty with a Gaussian-tapered checkerboard kernel.
    const int K = 16;
    std::vector<double> nov(B, 0.0);
    for (int i = 0; i < B; ++i) {
        double s = 0;
        for (int a = -K; a < K; ++a) for (int b = -K; b < K; ++b) {
            const int x = i + a, y = i + b;
            if (x < 0 || y < 0 || x >= B || y >= B) continue;
            const double g = std::exp(-((a + 0.5) * (a + 0.5) + (b + 0.5) * (b + 0.5)) / (2.0 * (K * 0.5) * (K * 0.5)));
            const double sign = ((a < 0) == (b < 0)) ? 1.0 : -1.0;
            s += sign * g * sim(x, y);
        }
        nov[i] = s;
    }
    // Peak picking: local maxima above an adaptive threshold, at least 8 beats apart.
    std::vector<int> bounds = { 0 };
    const int minGap = 8;
    for (int i = minGap; i < B - minGap / 2; ++i) {
        bool peak = true;
        for (int k = std::max(0, i - minGap); k <= std::min(B - 1, i + minGap); ++k)
            if (nov[k] > nov[i]) { peak = false; break; }
        double mu = 0; int c = 0;
        for (int k = std::max(0, i - 32); k < std::min(B, i + 32); ++k) { mu += nov[k]; ++c; }
        mu /= std::max(1, c);
        if (peak && nov[i] > mu * 1.15 && nov[i] > 0 && i - bounds.back() >= minGap) bounds.push_back(i);
    }
    bounds.push_back(B);

    // Label: segments with similar mean features share a letter.
    std::vector<std::vector<double>> segMean;
    for (size_t s = 0; s + 1 < bounds.size(); ++s) {
        std::vector<double> m(D, 0.0);
        for (int i = bounds[s]; i < bounds[s + 1]; ++i) for (int d = 0; d < D; ++d) m[d] += feat[i][d];
        double n = 0;
        for (double v : m) n += v * v;
        n = std::sqrt(n) + 1e-9;
        for (double& v : m) v /= n;
        segMean.push_back(m);
    }
    std::vector<int> label(segMean.size(), -1);
    int next = 0;
    std::vector<Section> out;
    for (size_t s = 0; s < segMean.size(); ++s) {
        for (size_t p = 0; p < s && label[s] < 0; ++p) {
            double c = 0;
            for (int d = 0; d < D; ++d) c += segMean[s][d] * segMean[p][d];
            if (c > 0.8) label[s] = label[p];
        }
        if (label[s] < 0) label[s] = next++;
        Section sec;
        sec.start = s == 0 ? 0.0 : beats[bounds[s]];
        sec.end = s + 1 == segMean.size() ? duration : beats[bounds[s + 1]];
        sec.label = std::string(1, static_cast<char>('A' + label[s] % 26));
        int seen = 0;
        for (size_t p = 0; p < s; ++p) if (label[p] == label[s]) ++seen;
        if (seen > 0) sec.label += std::to_string(seen + 1);
        float conf;
        sec.key = estimateKey(mono, sr, sec.start, sec.end, conf);
        double e = 0; size_t n = 0;
        for (size_t i = static_cast<size_t>(sec.start * sr); i < std::min(mono.size(), static_cast<size_t>(sec.end * sr)); ++i, ++n)
            e += double(mono[i]) * mono[i];
        sec.loudnessDb = n ? static_cast<float>(10 * std::log10(e / n + 1e-12)) : -120.0f;
        out.push_back(sec);
    }
    return out;
}

// ---------------------------------------------------------------------------

Presence measurePresence(const std::string& name, const Audio& stem, float hop) {
    Presence p;
    p.name = name;
    p.hopSeconds = hop;
    const size_t step = static_cast<size_t>(hop * stem.sampleRate);
    const size_t n = stem.frames();
    float mx = -120;
    for (size_t a = 0; a < n; a += step) {
        double e = 0;
        const size_t b = std::min(n, a + step);
        for (const auto& ch : stem.channels) for (size_t i = a; i < b; ++i) e += double(ch[i]) * ch[i];
        const float db = static_cast<float>(10 * std::log10(e / std::max<size_t>(1, (b - a) * stem.channelCount()) + 1e-12));
        p.db.push_back(db);
        mx = std::max(mx, db);
    }
    const float thr = std::max(-55.0f, mx - 30.0f);
    double start = -1, activeTime = 0;
    for (size_t i = 0; i <= p.db.size(); ++i) {
        const bool on = i < p.db.size() && p.db[i] > thr;
        const double t = i * hop;
        if (on && start < 0) start = t;
        if (!on && start >= 0) {
            if (!p.active.empty() && start - p.active.back().second < 2.0) p.active.back().second = t;
            else p.active.push_back({ start, t });
            start = -1;
        }
    }
    p.active.erase(std::remove_if(p.active.begin(), p.active.end(),
                                  [](const auto& s) { return s.second - s.first < 1.0; }), p.active.end());
    for (const auto& s : p.active) activeTime += s.second - s.first;
    p.coverage = static_cast<float>(activeTime / std::max(1e-9, stem.seconds()));
    return p;
}

float SpectrumImage::binToHz(float b) const { return fmin * std::pow(fmax / fmin, b / std::max(1, bins - 1)); }
float SpectrumImage::hzToBin(float hz) const {
    return std::log(std::max(fmin, hz) / fmin) / std::log(fmax / fmin) * (bins - 1);
}

SpectrumImage spectrumImage(const std::vector<float>& mono, int sr) {
    SpectrumImage img;
    const int nfft = 4096, hop = 512;
    img.bins = 320;
    img.fmax = std::min(16000.0f, sr / 2.0f - 1);
    img.hopSeconds = double(hop) / sr;
    Stft stft(nfft, hop);
    img.frames = stft.framesFor(mono.size());
    img.db.assign(static_cast<size_t>(img.frames) * img.bins, -120.0f);
    std::vector<cf> fr(stft.bins());
    // Each display row integrates the FFT bins between its edges, or
    // interpolates when it is narrower than one bin.
    std::vector<float> lo(img.bins), hi(img.bins);
    for (int b = 0; b < img.bins; ++b) {
        lo[b] = img.binToHz(b - 0.5f) * nfft / sr;
        hi[b] = img.binToHz(b + 0.5f) * nfft / sr;
    }
    for (int t = 0; t < img.frames; ++t) {
        stft.analyseFrame(mono.data(), mono.size(), t, fr.data());
        float* row = img.db.data() + static_cast<size_t>(t) * img.bins;
        for (int b = 0; b < img.bins; ++b) {
            const int f0 = std::max(0, static_cast<int>(std::floor(lo[b]))), f1 = std::min(stft.bins() - 1, static_cast<int>(std::ceil(hi[b])));
            float m = 0;
            for (int f = f0; f <= f1; ++f) m = std::max(m, std::abs(fr[f]));
            row[b] = 20.0f * std::log10(m / (nfft / 4.0f) + 1e-9f);
        }
    }
    return img;
}

// ---------------------------------------------------------------------------

bool analyse(const Audio& input, const AnalysisOptions& opt, AnalysisResult& out,
             const Progress& progress, std::string* err) {
    out = AnalysisResult{};
    out.duration = input.seconds();
    out.sampleRate = input.sampleRate;
    progress(0.0f, "overview");
    const std::vector<float> full = input.mono();
    for (size_t a = 0; a < full.size(); a += out.overviewHop) {
        float mn = 0, mx = 0;
        for (size_t i = a; i < std::min(full.size(), a + out.overviewHop); ++i) { mn = std::min(mn, full[i]); mx = std::max(mx, full[i]); }
        out.waveMin.push_back(mn);
        out.waveMax.push_back(mx);
    }
    out.spectrum = spectrumImage(full, input.sampleRate);

    const int asr = 22050;
    const std::vector<float> mono = analysisMono(input, asr);
    if (opt.tempo || opt.sections) {
        progress(0.1f, "tempo and beats");
        double fps = 0;
        auto env = onsetEnvelope(mono, asr, 256, fps);
        out.bpm = estimateTempo(env, fps, out.bpmConfidence);
        out.beats = trackBeats(env, fps, out.bpm);
    }
    if (progress.cancelled()) { if (err) *err = "cancelled"; return false; }
    if (opt.key) {
        progress(0.2f, "key");
        out.key = estimateKey(mono, asr, 0, out.duration, out.keyConfidence);
    }
    if (opt.sections) {
        progress(0.25f, "sections");
        out.sections = findSections(mono, asr, out.beats, out.duration);
    }
    if (opt.events) {
        progress(0.35f, "sound events");
        detectEvents(input, opt.eventSettings, out.events);
    }
    if (progress.cancelled()) { if (err) *err = "cancelled"; return false; }
    if (opt.instrumentTimeline) {
        std::vector<ModelInfo> models;
        std::string merr;
        if (!loadManifest(opt.modelsDir, models, &merr)) {
            if (err) *err = "instrument timeline skipped: " + merr;
        } else {
            SeparationSettings s;
            s.inference.quality = Quality::Draft;
            s.inference.ensemble = EnsembleMode::Specialists;
            s.inference.device = opt.device;
            // The quickest single network that covers all six stems.
            std::vector<ModelInfo> six;
            for (const auto& m : models) {
                bool all = true;
                for (const auto& st : sixStems()) if (std::find(m.sources.begin(), m.sources.end(), st) == m.sources.end()) all = false;
                if (all) { six.push_back(m); six.back().take = m.sources; break; }
            }
            if (six.empty()) six = models;
            RawStems raw;
            Progress sub = progress;
            sub.report = [&](float f, const std::string& s2) { progress(0.45f + 0.5f * f, "instrument timeline: " + s2); };
            if (runModels(input, six, s, raw, sub, &merr)) {
                for (size_t i = 0; i < raw.names.size(); ++i)
                    out.presence.push_back(measurePresence(raw.names[i], raw.audio[i], 0.5f));
            } else if (err) {
                *err = "instrument timeline failed: " + merr;
                if (progress.cancelled()) return false;
            }
        }
    }
    progress(1.0f, "analysis done");
    return true;
}

std::string analysisToJson(const AnalysisResult& r) {
    JsonWriter w;
    w.beginObject();
    w.field("duration", r.duration).field("bpm", double(r.bpm)).field("bpmConfidence", double(r.bpmConfidence));
    w.field("key", r.key).field("keyConfidence", double(r.keyConfidence));
    w.key("beats").beginArray();
    for (double b : r.beats) w.value(b);
    w.endArray();
    w.key("sections").beginArray();
    for (const auto& s : r.sections)
        w.beginObject().field("label", s.label).field("start", s.start).field("end", s.end)
         .field("key", s.key).field("loudnessDb", double(s.loudnessDb)).endObject();
    w.endArray();
    w.key("instruments").beginArray();
    for (const auto& p : r.presence) {
        w.beginObject().field("name", p.name).field("coverage", double(p.coverage));
        w.key("active").beginArray();
        for (const auto& a : p.active) w.beginArray().value(a.first).value(a.second).endArray();
        w.endArray().endObject();
    }
    w.endArray();
    w.key("events").beginObject().field("source", r.events.source).field("count", int(r.events.events.size()));
    w.key("clusters").beginArray();
    for (const auto& c : r.events.clusters)
        w.beginObject().field("id", c.id).field("name", c.name).field("count", c.count)
         .field("centroidHz", double(c.centroidHz)).field("pitchHz", double(c.pitchHz))
         .field("meanDb", double(c.meanDb)).field("midiNote", c.midiNote).endObject();
    w.endArray().endObject();
    w.endObject();
    return w.str();
}

} // namespace stm
