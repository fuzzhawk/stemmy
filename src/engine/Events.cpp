#include "Events.h"
#include "Fft.h"
#include "Json.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace stm {

namespace {

constexpr int kBands = 24;

float pitchOf(const std::vector<float>& x, size_t a, size_t n, int sr, float& clarity) {
    // Normalised autocorrelation (via FFT) over 40 Hz .. 2 kHz.
    clarity = 0;
    n = std::min<size_t>(n, 2048);
    if (n < 1024 || a + n > x.size()) return 0;
    static thread_local Fft fft(4096);
    std::vector<cf> buf(4096, cf{});
    double e0 = 0;
    for (size_t i = 0; i < n; ++i) { buf[i] = cf(x[a + i], 0); e0 += double(x[a + i]) * x[a + i]; }
    if (e0 < 1e-9) return 0;
    fft.forward(buf.data());
    for (auto& v : buf) v = cf(std::norm(v), 0);
    fft.inverse(buf.data());
    const double r0 = buf[0].real();
    const int minLag = std::max(2, sr / 2000), maxLag = std::min<int>(sr / 40, static_cast<int>(n / 2));
    double best = 0; int lag = 0;
    for (int l = minLag; l < maxLag; ++l) {
        // Unbiased by the overlap length, normalised by zero lag.
        const double r = buf[l].real() / r0 * double(n) / double(n - l);
        if (r > best && buf[l].real() >= buf[l - 1].real() && buf[l].real() >= buf[l + 1].real()) { best = r; lag = l; }
    }
    // Prefer the shortest lag that is nearly as good, to avoid octave errors.
    for (int l = minLag; l < lag; ++l) {
        const double r = buf[l].real() / r0 * double(n) / double(n - l);
        if (r > 0.9 * best && buf[l].real() >= buf[l - 1].real() && buf[l].real() >= buf[l + 1].real()) { lag = l; break; }
    }
    clarity = static_cast<float>(std::min(1.0, best));
    return best > 0.6 && lag > 0 ? float(sr) / lag : 0.0f;
}

std::string noteName(float hz) {
    static const char* n[12] = { "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B" };
    const int midi = static_cast<int>(std::lround(69 + 12 * std::log2(hz / 440.0)));
    return std::string(n[((midi % 12) + 12) % 12]) + std::to_string(midi / 12 - 1);
}

double dist2(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += double(a[i] - b[i]) * (a[i] - b[i]);
    return s;
}

std::vector<int> kmeans(const std::vector<std::vector<float>>& x, int k, int seed, double& inertia) {
    const int n = static_cast<int>(x.size());
    std::mt19937 rng(seed);
    std::vector<std::vector<float>> c;
    c.push_back(x[rng() % n]);
    std::vector<double> d(n);
    while (static_cast<int>(c.size()) < k) {   // k-means++
        double total = 0;
        for (int i = 0; i < n; ++i) {
            double m = 1e30;
            for (const auto& cc : c) m = std::min(m, dist2(x[i], cc));
            d[i] = m; total += m;
        }
        double r = std::uniform_real_distribution<double>(0, total)(rng);
        int pick = 0;
        for (; pick < n - 1; ++pick) { r -= d[pick]; if (r <= 0) break; }
        c.push_back(x[pick]);
    }
    std::vector<int> label(n, 0);
    for (int it = 0; it < 50; ++it) {
        bool changed = false;
        for (int i = 0; i < n; ++i) {
            int best = 0; double bd = 1e30;
            for (int j = 0; j < k; ++j) { const double dd = dist2(x[i], c[j]); if (dd < bd) { bd = dd; best = j; } }
            if (label[i] != best) { label[i] = best; changed = true; }
        }
        for (int j = 0; j < k; ++j) {
            std::vector<float> m(x[0].size(), 0.0f); int cnt = 0;
            for (int i = 0; i < n; ++i) if (label[i] == j) { for (size_t q = 0; q < m.size(); ++q) m[q] += x[i][q]; ++cnt; }
            if (cnt) { for (float& v : m) v /= cnt; c[j] = m; }
        }
        if (!changed && it > 0) break;
    }
    inertia = 0;
    for (int i = 0; i < n; ++i) inertia += dist2(x[i], c[label[i]]);
    return label;
}

double silhouette(const std::vector<std::vector<float>>& x, const std::vector<int>& label, int k) {
    const int n = static_cast<int>(x.size());
    double total = 0;
    for (int i = 0; i < n; ++i) {
        std::vector<double> sum(k, 0.0); std::vector<int> cnt(k, 0);
        for (int j = 0; j < n; ++j) if (j != i) { sum[label[j]] += std::sqrt(dist2(x[i], x[j])); cnt[label[j]]++; }
        const double a = cnt[label[i]] ? sum[label[i]] / cnt[label[i]] : 0;
        double b = 1e30;
        for (int c = 0; c < k; ++c) if (c != label[i] && cnt[c]) b = std::min(b, sum[c] / cnt[c]);
        if (b >= 1e29) continue;
        total += (b - a) / std::max(a, b);
    }
    return total / n;
}

} // namespace

void detectEvents(const Audio& source, const EventSettings& s, EventMap& out) {
    out.events.clear();
    out.clusters.clear();
    const int sr = source.sampleRate;
    const std::vector<float> x = source.mono();
    const int nfft = 1024, hop = 256;
    Stft stft(nfft, hop);
    int frames = 0;
    std::vector<float> mag = stft.magnitude(x.data(), x.size(), frames);
    const int bins = stft.bins();
    // Log-spaced bands for both the novelty function and the features.
    std::vector<int> edge(kBands + 1);
    for (int b = 0; b <= kBands; ++b)
        edge[b] = std::clamp(static_cast<int>(std::lround(30.0 * std::pow(16000.0 / 30.0, double(b) / kBands) * nfft / sr)), 1, bins - 1);
    for (int b = 1; b <= kBands; ++b) edge[b] = std::max(edge[b], edge[b - 1] + 1);
    auto bandEnergy = [&](int t, int b) {
        double e = 0;
        const float* m = mag.data() + static_cast<size_t>(t) * bins;
        for (int f = edge[b]; f < std::min(bins, edge[b + 1]); ++f) e += double(m[f]) * m[f];
        return e;
    };
    std::vector<float> flux(frames, 0.0f), loud(frames, 0.0f);
    std::vector<float> prev(kBands, 0.0f);
    for (int t = 0; t < frames; ++t) {
        float fl = 0, total = 0;
        for (int b = 0; b < kBands; ++b) {
            const double e = bandEnergy(t, b);
            const float l = static_cast<float>(std::log1p(1000.0 * e));
            if (t > 0) fl += std::max(0.0f, l - prev[b]);
            prev[b] = l;
            total += static_cast<float>(e);
        }
        flux[t] = fl;
        loud[t] = 10.0f * std::log10(total + 1e-12f);
    }
    // Adaptive threshold: local median plus a margin set by the sensitivity.
    const int W = 16;
    const float delta = 0.3f + (1.0f - std::clamp(s.sensitivity, 0.0f, 1.0f)) * 3.0f;
    const int minGap = std::max(1, static_cast<int>(s.minGapMs * 0.001f * sr / hop));
    float fmax = *std::max_element(flux.begin(), flux.end());
    if (fmax <= 0) return;
    std::vector<float> win;
    std::vector<int> onsets;
    float loudMax = *std::max_element(loud.begin(), loud.end());
    for (int t = 1; t + 1 < frames; ++t) {
        if (flux[t] < flux[t - 1] || flux[t] < flux[t + 1]) continue;
        win.clear();
        for (int k = std::max(0, t - W); k < std::min(frames, t + W); ++k) win.push_back(flux[k]);
        std::nth_element(win.begin(), win.begin() + win.size() / 2, win.end());
        const float med = win[win.size() / 2];
        if (flux[t] < med + delta * fmax * 0.1f) continue;
        if (loud[std::min(frames - 1, t + 2)] < loudMax - 60) continue;
        if (!onsets.empty() && t - onsets.back() < minGap) {
            if (flux[t] > flux[onsets.back()]) onsets.back() = t;
            continue;
        }
        onsets.push_back(t);
    }

    const size_t maxLen = static_cast<size_t>(s.maxLengthMs * 0.001 * sr);
    for (size_t i = 0; i < onsets.size(); ++i) {
        SoundEvent e;
        // Back up to the local minimum of the envelope just before the peak.
        int t0 = onsets[i];
        for (int k = 0; k < 4 && t0 > 0 && loud[t0 - 1] < loud[t0]; ++k) --t0;
        e.time = double(t0) * hop / sr;
        const double next = i + 1 < onsets.size() ? double(onsets[i + 1]) * hop / sr : source.seconds();
        e.duration = std::min(next - e.time, double(maxLen) / sr);
        // Features over the first 120 ms.
        const int fa = t0, fb = std::min(frames, t0 + std::max(2, static_cast<int>(0.12 * sr / hop)));
        std::vector<double> bands(kBands, 0.0);
        double cen = 0, tot = 0, geo = 0, ari = 0; int gn = 0;
        for (int t = fa; t < fb; ++t) {
            const float* m = mag.data() + static_cast<size_t>(t) * bins;
            for (int b = 0; b < kBands; ++b) bands[b] += bandEnergy(t, b);
            for (int f = 1; f < bins; ++f) {
                const double p = double(m[f]) * m[f];
                cen += p * f * sr / nfft; tot += p;
                geo += std::log(p + 1e-12); ari += p; ++gn;
            }
        }
        e.centroidHz = static_cast<float>(tot > 0 ? cen / tot : 0);
        e.flatness = static_cast<float>(gn ? std::exp(geo / gn) / (ari / gn + 1e-12) : 0);
        double peak = 0;
        const size_t a = static_cast<size_t>(e.time * sr), n = static_cast<size_t>(e.duration * sr);
        for (size_t k = a; k < std::min(x.size(), a + n); ++k) peak = std::max(peak, double(std::fabs(x[k])));
        e.peakDb = static_cast<float>(20 * std::log10(peak + 1e-9));
        float clarity = 0;
        e.pitchHz = pitchOf(x, a + static_cast<size_t>(0.02 * sr), std::min(x.size() - std::min(x.size(), a + static_cast<size_t>(0.02 * sr)), n), sr, clarity);
        // Decay: frames until 20 dB below the event's peak frame.
        float pk = -200; int pkT = t0;
        for (int t = t0; t < std::min(frames, t0 + 8); ++t) if (loud[t] > pk) { pk = loud[t]; pkT = t; }
        int dt = pkT;
        const int lim = std::min(frames, t0 + static_cast<int>(e.duration * sr / hop) + 1);
        while (dt < lim && loud[dt] > pk - 20) ++dt;
        const float decay = float(dt - pkT) * hop / sr;
        // Isolation: how little of the previous sound is still ringing.
        const float before = t0 > 2 ? loud[t0 - 2] : -120.0f;
        e.quality = std::clamp((pk - before) / 30.0f, 0.0f, 1.0f) * std::clamp(float(e.duration) / 0.15f, 0.2f, 1.0f);

        double bt = 0;
        for (double v : bands) bt += v;
        for (int b = 0; b < kBands; ++b) e.features.push_back(static_cast<float>(std::log10(bands[b] / (bt + 1e-12) + 1e-6)));
        e.features.push_back(std::log2(e.centroidHz + 20.0f) * 2.0f);
        e.features.push_back(e.flatness * 8.0f);
        e.features.push_back(std::log2(decay + 0.01f) * 1.5f);
        e.features.push_back(clarity * 3.0f);
        out.events.push_back(std::move(e));
    }
    clusterEvents(out, s);
}

void clusterEvents(EventMap& map, const EventSettings& s) {
    map.clusters.clear();
    auto& ev = map.events;
    if (ev.empty()) return;
    const size_t D = ev[0].features.size();
    std::vector<std::vector<float>> x(ev.size());
    std::vector<double> mu(D, 0.0), sd(D, 0.0);
    for (const auto& e : ev) for (size_t d = 0; d < D; ++d) mu[d] += e.features[d];
    for (double& m : mu) m /= ev.size();
    for (const auto& e : ev) for (size_t d = 0; d < D; ++d) sd[d] += (e.features[d] - mu[d]) * (e.features[d] - mu[d]);
    for (double& v : sd) v = std::sqrt(v / ev.size()) + 1e-6;
    for (size_t i = 0; i < ev.size(); ++i) {
        x[i].resize(D);
        for (size_t d = 0; d < D; ++d) x[i][d] = static_cast<float>((ev[i].features[d] - mu[d]) / sd[d]);
    }
    int k = s.clusters;
    std::vector<int> label;
    double inertia = 0;
    if (ev.size() < 3) { k = 1; label.assign(ev.size(), 0); }
    else if (k <= 0) {
        // Automatic: the k with the best silhouette, on a subsample.
        std::vector<std::vector<float>> sub;
        const size_t step = std::max<size_t>(1, x.size() / 600);
        for (size_t i = 0; i < x.size(); i += step) sub.push_back(x[i]);
        double best = -2; int bestK = 2;
        const int kmax = std::min<int>(s.maxClusters, static_cast<int>(sub.size()) - 1);
        for (int kk = 2; kk <= kmax; ++kk) {
            auto l = kmeans(sub, kk, 7, inertia);
            const double sc = silhouette(sub, l, kk) - 0.01 * kk;   // mild bias to fewer
            if (sc > best) { best = sc; bestK = kk; }
        }
        k = bestK;
        label = kmeans(x, k, 7, inertia);
    } else {
        k = std::min<int>(k, static_cast<int>(ev.size()));
        label = kmeans(x, k, 7, inertia);
    }
    // Order clusters by brightness so numbering is stable and meaningful.
    std::vector<EventCluster> cl(k);
    std::vector<double> cen(k, 0.0), pitchSum(k, 0.0), db(k, 0.0), dur(k, 0.0), flat(k, 0.0);
    std::vector<int> pitched(k, 0);
    for (size_t i = 0; i < ev.size(); ++i) {
        const int c = label[i];
        cl[c].count++;
        cen[c] += ev[i].centroidHz; db[c] += ev[i].peakDb; dur[c] += ev[i].duration; flat[c] += ev[i].flatness;
        if (ev[i].pitchHz > 0) { pitchSum[c] += std::log2(ev[i].pitchHz); pitched[c]++; }
    }
    std::vector<int> order(k);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return cen[a] / std::max(1, cl[a].count) < cen[b] / std::max(1, cl[b].count);
    });
    std::vector<int> remap(k);
    for (int i = 0; i < k; ++i) remap[order[i]] = i;
    std::vector<EventCluster> sorted(k);
    for (int c = 0; c < k; ++c) {
        EventCluster e = cl[c];
        const int n = std::max(1, e.count);
        e.id = remap[c];
        e.centroidHz = static_cast<float>(cen[c] / n);
        e.meanDb = static_cast<float>(db[c] / n);
        e.meanDuration = static_cast<float>(dur[c] / n);
        const float fl = static_cast<float>(flat[c] / n);
        const bool tonal = pitched[c] * 2 > e.count;
        if (tonal) e.pitchHz = static_cast<float>(std::pow(2.0, pitchSum[c] / pitched[c]));
        // Names are guesses from timbre, meant as a starting point to rename.
        std::string kind;
        if (tonal) kind = "tonal " + noteName(e.pitchHz);
        else if (e.centroidHz < 400) kind = "kick-like";
        else if (e.centroidHz < 1500 && fl < 0.3f) kind = "tom-like";
        else if (e.centroidHz < 3500) kind = fl > 0.15f ? "snare-like" : "perc-mid";
        else if (e.meanDuration < 0.25f) kind = "hat-like";
        else kind = "cymbal-like";
        e.name = kind;
        // GM drum map for drum-like clusters, pitch for tonal ones.
        if (tonal) e.midiNote = std::clamp(static_cast<int>(std::lround(69 + 12 * std::log2(e.pitchHz / 440.0))), 0, 127);
        else if (kind == "kick-like") e.midiNote = 36;
        else if (kind == "tom-like") e.midiNote = 45;
        else if (kind == "snare-like") e.midiNote = 38;
        else if (kind == "perc-mid") e.midiNote = 39;
        else if (kind == "hat-like") e.midiNote = 42;
        else e.midiNote = 49;
        sorted[e.id] = e;
    }
    // Disambiguate duplicate names.
    for (int i = 0; i < k; ++i) {
        int dup = 0;
        for (int j = 0; j < i; ++j) if (sorted[j].name.rfind(sorted[i].name, 0) == 0) ++dup;
        if (dup) sorted[i].name += " " + std::to_string(dup + 1);
    }
    for (size_t i = 0; i < ev.size(); ++i) ev[i].cluster = remap[label[i]];
    // Representative: closest to the centroid among the cleaner half.
    for (int c = 0; c < k; ++c) {
        std::vector<float> m(D, 0.0f);
        int n = 0;
        for (size_t i = 0; i < ev.size(); ++i) if (ev[i].cluster == c) { for (size_t d = 0; d < D; ++d) m[d] += x[i][d]; ++n; }
        for (float& v : m) v /= std::max(1, n);
        double best = 1e30;
        for (size_t i = 0; i < ev.size(); ++i) {
            if (ev[i].cluster != c) continue;
            const double score = dist2(x[i], m) * (1.5 - ev[i].quality);
            if (score < best) { best = score; sorted[c].representative = static_cast<int>(i); }
        }
    }
    map.clusters = std::move(sorted);
}

Audio extractClip(const Audio& src, const SoundEvent& e, const EventSettings& s) {
    const int sr = src.sampleRate;
    const size_t pre = static_cast<size_t>(0.003 * sr);
    const size_t a0 = static_cast<size_t>(e.time * sr);
    const size_t a = a0 > pre ? a0 - pre : 0;
    size_t n = static_cast<size_t>(std::min<double>(e.duration, s.maxLengthMs * 0.001) * sr) + (a0 - a);
    Audio clip = src.slice(a, n);
    // Trim the tail where it falls below the threshold relative to the peak.
    const float pk = clip.peak();
    if (pk <= 0) return clip;
    const float thr = pk * std::pow(10.0f, s.tailDb / 20.0f);
    size_t end = n;
    while (end > 0) {
        float v = 0;
        for (const auto& ch : clip.channels) v = std::max(v, std::fabs(ch[end - 1]));
        if (v > thr) break;
        --end;
    }
    end = std::min(n, end + static_cast<size_t>(0.01 * sr));
    for (auto& ch : clip.channels) ch.resize(std::max<size_t>(end, 16));
    n = clip.frames();
    const size_t fin = std::min(n, static_cast<size_t>(0.001 * sr)), fout = std::min(n, static_cast<size_t>(0.008 * sr));
    for (auto& ch : clip.channels) {
        for (size_t i = 0; i < fin; ++i) ch[i] *= float(i) / fin;
        for (size_t i = 0; i < fout; ++i) ch[n - 1 - i] *= float(i) / fout;
    }
    if (s.normalise) {
        const float g = 0.891f / clip.peak();
        for (auto& ch : clip.channels) for (float& v : ch) v *= g;
    }
    return clip;
}

static std::string safeName(std::string s) {
    for (char& c : s) if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_')) c = '_';
    return s;
}

int exportOneShots(const Audio& src, const EventMap& map, const EventSettings& s,
                   const std::string& folder, SampleFormat fmt, std::string* err) {
    if (!makeDirectories(folder)) { if (err) *err = "could not create " + folder; return 0; }
    int written = 0;
    JsonWriter w;
    w.beginObject().field("source", map.source).key("clusters").beginArray();
    for (const auto& c : map.clusters) {
        if (!c.include) continue;
        const std::string dir = joinPath(folder, safeName(c.name));
        makeDirectories(dir);
        std::vector<int> idx;
        for (size_t i = 0; i < map.events.size(); ++i) if (map.events[i].cluster == c.id) idx.push_back(static_cast<int>(i));
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return map.events[a].quality > map.events[b].quality; });
        if (s.clipsPerCluster > 0 && static_cast<int>(idx.size()) > s.clipsPerCluster) idx.resize(s.clipsPerCluster);
        w.beginObject().field("name", c.name).field("midiNote", c.midiNote).key("clips").beginArray();
        if (c.representative >= 0) {
            if (writeWav(joinPath(dir, "best.wav"), extractClip(src, map.events[c.representative], s), fmt, err)) ++written;
        }
        int n = 0;
        for (int i : idx) {
            char name[64];
            std::snprintf(name, sizeof name, "%s_%03d.wav", safeName(c.name).c_str(), ++n);
            if (!writeWav(joinPath(dir, name), extractClip(src, map.events[i], s), fmt, err)) continue;
            ++written;
            w.beginObject().field("file", safeName(c.name) + "/" + name).field("time", map.events[i].time)
             .field("peakDb", double(map.events[i].peakDb)).endObject();
        }
        w.endArray().endObject();
    }
    w.endArray().endObject();
    writeTextFile(joinPath(folder, "oneshots.json"), w.str());
    return written;
}

} // namespace stm
