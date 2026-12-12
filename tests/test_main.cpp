// Engine tests on synthetic signals: no model files needed.
#include "engine/Analysis.h"
#include "engine/Events.h"
#include "engine/Fft.h"
#include "engine/Json.h"
#include "engine/Layers.h"
#include "engine/Midi.h"
#include "engine/Project.h"
#include "engine/Separator.h"

#include <cmath>
#include <cstdio>
#include <random>

using namespace stm;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static const double kPi = 3.14159265358979323846;

// A drum loop: kick on beats, hat on off-beats, at `bpm`, plus a sine pad.
static Audio drumLoop(float bpm, double seconds, int sr = 44100, bool pad = true) {
    Audio a = Audio::silent(2, static_cast<size_t>(seconds * sr), sr);
    std::mt19937 rng(1);
    std::normal_distribution<float> noise(0.0f, 1.0f);
    const double beat = 60.0 / bpm;
    for (double t = 0; t < seconds; t += beat) {
        const size_t k0 = static_cast<size_t>(t * sr);
        for (size_t i = 0; i < static_cast<size_t>(0.25 * sr) && k0 + i < a.frames(); ++i) {
            const double tt = double(i) / sr;
            const float v = static_cast<float>(0.8 * std::sin(2 * kPi * (50 + 80 * std::exp(-tt * 30)) * tt) * std::exp(-tt * 12));
            a.channels[0][k0 + i] += v; a.channels[1][k0 + i] += v;
        }
        const size_t h0 = static_cast<size_t>((t + beat / 2) * sr);
        for (size_t i = 0; i < static_cast<size_t>(0.05 * sr) && h0 + i < a.frames(); ++i) {
            const float v = 0.3f * noise(rng) * std::exp(-float(i) / sr * 80.0f);
            // crude high-pass: difference
            a.channels[0][h0 + i] += v; a.channels[1][h0 + i] += v;
        }
    }
    if (pad)
        for (size_t i = 0; i < a.frames(); ++i) {
            const float v = 0.05f * static_cast<float>(std::sin(2 * kPi * 261.63 * i / sr) + std::sin(2 * kPi * 329.63 * i / sr) + std::sin(2 * kPi * 392.0 * i / sr));
            a.channels[0][i] += v; a.channels[1][i] += v;
        }
    return a;
}

static void testStftRoundTrip() {
    Stft s(1024, 256);
    std::vector<float> x(10000);
    for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(std::sin(i * 0.01) + 0.3 * std::cos(i * 0.37));
    auto spec = s.forward(x.data(), x.size());
    auto y = s.inverse(spec, x.size());
    double err = 0;
    for (size_t i = 0; i < x.size(); ++i) err = std::max(err, double(std::fabs(x[i] - y[i])));
    CHECK(err < 1e-4);
    // Streaming path matches.
    auto acc = s.makeAccumulator(x.size());
    std::vector<cf> fr(s.bins());
    for (int t = 0; t < s.framesFor(x.size()); ++t) { s.analyseFrame(x.data(), x.size(), t, fr.data()); s.synthesiseFrame(fr.data(), t, acc); }
    auto z = s.finish(acc);
    err = 0;
    for (size_t i = 0; i < x.size(); ++i) err = std::max(err, double(std::fabs(x[i] - z[i])));
    CHECK(err < 1e-4);
}

static void testDemucsSpecRoundTrip() {
    DemucsSpec spec;
    const int L = 44100;
    std::vector<float> x(L), y(L);
    for (int i = 0; i < L; ++i) x[i] = static_cast<float>(std::sin(i * 0.05) * 0.5);
    const int T = spec.frames(L);
    std::vector<float> re(2048 * T), im(2048 * T);
    spec.forward(x.data(), L, re.data(), im.data());
    spec.inverse(re.data(), im.data(), T, L, y.data());
    double err = 0;
    for (int i = 2048; i < L - 2048; ++i) err = std::max(err, double(std::fabs(x[i] - y[i])));
    CHECK(err < 1e-3);
}

static void testWavRoundTrip() {
    Audio a = drumLoop(120, 1.0, 22050, false);
    const std::string path = "stemmy_test.wav";
    CHECK(writeWav(path, a, SampleFormat::Float32));
    Audio b;
    CHECK(loadAudio(path, b));
    CHECK(b.frames() == a.frames() && b.sampleRate == 22050);
    CHECK(std::fabs(b.channels[1][1000] - a.channels[1][1000]) < 1e-6);
    CHECK(writeWav(path, a, SampleFormat::Pcm24));
    CHECK(loadAudio(path, b));
    CHECK(std::fabs(b.channels[0][1000] - a.channels[0][1000]) < 1e-5);
}

static void testResample() {
    Audio a = Audio::silent(1, 48000, 48000);
    for (size_t i = 0; i < a.frames(); ++i) a.channels[0][i] = static_cast<float>(std::sin(2 * kPi * 1000 * i / 48000.0));
    Audio b = resample(a, 44100);
    CHECK(b.frames() == 44100);
    // 1 kHz stays 1 kHz: count zero crossings.
    int zc = 0;
    for (size_t i = 1; i < b.frames(); ++i) if ((b.channels[0][i - 1] < 0) != (b.channels[0][i] < 0)) ++zc;
    CHECK(std::abs(zc - 2000) <= 2);
}

static void testTempoAndBeats() {
    Audio a = drumLoop(128, 20.0);
    auto mono = analysisMono(a, 22050);
    double fps = 0;
    auto env = onsetEnvelope(mono, 22050, 256, fps);
    float conf;
    const float bpm = estimateTempo(env, fps, conf);
    std::printf("  tempo %.2f (conf %.2f)\n", bpm, conf);
    CHECK(std::fabs(bpm - 128.0f) < 1.5f);
    auto beats = trackBeats(env, fps, bpm);
    CHECK(beats.size() > 35 && beats.size() < 48);
}

static void testKey() {
    // A minor triad + melody in A minor.
    const int sr = 22050;
    std::vector<float> x(sr * 8, 0.0f);
    const double notes[] = { 220.0, 261.63, 329.63, 440.0, 493.88, 523.25, 587.33, 659.25 };
    for (size_t i = 0; i < x.size(); ++i) {
        const double t = double(i) / sr;
        x[i] = static_cast<float>(0.2 * (std::sin(2 * kPi * 220 * t) + std::sin(2 * kPi * 261.63 * t) + std::sin(2 * kPi * 329.63 * t))
             + 0.1 * std::sin(2 * kPi * notes[static_cast<int>(t * 2) % 8] * t));
    }
    float conf;
    const std::string key = estimateKey(x, sr, 0, 8, conf);
    std::printf("  key %s (conf %.2f)\n", key.c_str(), conf);
    CHECK(key == "A minor" || key == "C major");
}

static void testEvents() {
    Audio a = drumLoop(120, 8.0, 44100, false);
    EventSettings s;
    EventMap map;
    detectEvents(a, s, map);
    std::printf("  %zu events, %zu clusters\n", map.events.size(), map.clusters.size());
    for (const auto& c : map.clusters) std::printf("    %s x%d\n", c.name.c_str(), c.count);
    // 16 kicks + 16 hats.
    CHECK(map.events.size() >= 30 && map.events.size() <= 34);
    CHECK(map.clusters.size() >= 2);
    bool hasKick = false, hasHat = false;
    for (const auto& c : map.clusters) {
        if (c.name.rfind("kick", 0) == 0) hasKick = true;
        if (c.name.rfind("hat", 0) == 0 || c.name.rfind("cymbal", 0) == 0 || c.name.rfind("snare", 0) == 0) hasHat = true;
    }
    CHECK(hasKick && hasHat);
    s.clusters = 2;
    clusterEvents(map, s);
    CHECK(map.clusters.size() == 2);
    // Kicks and hats land in different clusters.
    CHECK(map.events[0].cluster != map.events[1].cluster);
    Audio clip = extractClip(a, map.events[0], s);
    CHECK(clip.frames() > 1000 && clip.peak() > 0.85f && clip.peak() < 0.9f);
    std::string err;
    CHECK(exportOneShots(a, map, s, "stemmy_test_oneshots", SampleFormat::Pcm24, &err) > 30);
    MidiOptions mo;
    mo.bpm = 120;
    CHECK(writeEventMidi("stemmy_test.mid", map, mo, &err));
}

static void testLayers() {
    // Two sustained tones on alternating halves: NMF should find them apart.
    const int sr = 44100;
    Audio a = Audio::silent(1, sr * 6, sr);
    for (size_t i = 0; i < a.frames(); ++i) {
        const double t = double(i) / sr;
        const bool first = static_cast<int>(t) % 2 == 0;
        a.channels[0][i] = static_cast<float>(first ? 0.3 * std::sin(2 * kPi * 220 * t) : 0.3 * std::sin(2 * kPi * 1760 * t));
    }
    LayerSettings s;
    s.components = 2;
    s.iterations = 60;
    LayerModel m;
    CHECK(discoverLayers(a, s, m, {}));
    CHECK(m.layers.size() == 2);
    auto groups = renderLayerGroups(a, m, 1.0f);
    CHECK(groups.size() == 2);
    // Each rendered layer is mostly one tone: energy concentrated in alternate seconds.
    for (auto& g : groups) {
        double e0 = 0, e1 = 0;
        for (size_t i = 0; i < a.frames(); ++i) {
            const double v = double(g.second.channels[0][i]) * g.second.channels[0][i];
            (static_cast<int>(double(i) / sr) % 2 == 0 ? e0 : e1) += v;
        }
        CHECK(std::max(e0, e1) > 20 * std::min(e0, e1));
    }
    // Query by example: paint the 1760 Hz tone in second 1..2.
    Audio target, rest;
    std::string err;
    CHECK(extractByExample(a, { { 1.1, 1.9, 1500, 2000 } }, 1, 2, 1.5f, target, rest, {}, &err));
    double inT = 0, inR = 0;
    for (size_t i = static_cast<size_t>(3.2 * sr); i < static_cast<size_t>(3.8 * sr); ++i) {
        inT += double(target.channels[0][i]) * target.channels[0][i];
        inR += double(rest.channels[0][i]) * rest.channels[0][i];
    }
    std::printf("  query: target/rest energy in the other 1760 Hz second: %.1f\n", inT / (inR + 1e-12));
    CHECK(inT > 10 * inR);
}

static void testPostProcess() {
    // Fake "model output": two stems that sum to the mix.
    const int sr = 44100;
    RawStems raw;
    raw.sampleRate = sr;
    raw.mix = Audio::silent(2, sr * 2, sr);
    Audio s1 = raw.mix, s2 = raw.mix;
    for (size_t i = 0; i < raw.mix.frames(); ++i)
        for (int c = 0; c < 2; ++c) {
            s1.channels[c][i] = static_cast<float>(0.3 * std::sin(2 * kPi * 100 * i / sr));
            s2.channels[c][i] = static_cast<float>(0.3 * std::sin(2 * kPi * 3000 * i / sr));
            raw.mix.channels[c][i] = s1.channels[c][i] + s2.channels[c][i];
        }
    raw.names = { "bass", "other" };
    raw.audio = { s1, s2 };
    SeparationSettings s;
    s.stems = raw.names;
    FinalStems out = postProcess(raw, s);
    CHECK(out.names.size() == 2);
    double err = 0;
    for (size_t i = 4096; i < raw.mix.frames() - 4096; ++i) err = std::max(err, double(std::fabs(out.audio[0].channels[0][i] - s1.channels[0][i])));
    CHECK(err < 0.01);
    // A low-pass on "other" at 500 Hz removes it.
    s.post.stem("other").highCutHz = 500;
    out = postProcess(raw, s);
    double e = 0;
    for (size_t i = 4096; i + 4096 < raw.mix.frames(); ++i) e = std::max(e, double(std::fabs(out.audio[1].channels[0][i])));
    std::printf("  filtered peak %g\n", e);
    CHECK(e < 0.01);
    // Section override: gain -inf on bass for the second half only.
    s.post.stem("other").highCutHz = 0;
    SectionOverride o;
    o.start = 1.0; o.end = 2.0; o.post = s.post;
    o.post.stem("bass").gainDb = -100;
    s.overrides = { o };
    out = postProcess(raw, s);
    double first = 0, second = 0;
    for (size_t i = 4096; i < static_cast<size_t>(0.9 * sr); ++i) first = std::max(first, double(std::fabs(out.audio[0].channels[0][i])));
    for (size_t i = static_cast<size_t>(1.1 * sr); i + 4096 < raw.mix.frames(); ++i) second = std::max(second, double(std::fabs(out.audio[0].channels[0][i])));
    std::printf("  override: before %g, after %g\n", first, second);
    CHECK(first > 0.25 && second < 0.01);
    // Residual as its own stem.
    s.overrides.clear();
    s.post.residual = ResidualMode::OwnStem;
    out = postProcess(raw, s);
    CHECK(out.names.size() == 3 && out.names[2] == "residual");
}

static void testEnsemblePlan() {
    std::vector<ModelInfo> m(5);
    const std::vector<std::string> four = { "drums", "bass", "other", "vocals" };
    const char* spec[4] = { "drums", "bass", "other", "vocals" };
    for (int i = 0; i < 4; ++i) { m[i].name = "ft"; m[i].sources = four; m[i].take = { spec[i] }; }
    m[4].name = "6s";
    m[4].sources = { "drums", "bass", "other", "vocals", "guitar", "piano" };
    m[4].take = m[4].sources;
    std::string err;
    auto plan = planEnsemble(m, sixStems(), EnsembleMode::Specialists, &err);
    // drums, bass, vocals from the specialists; guitar, piano and other from 6s.
    CHECK(plan.size() == 4);
    for (const auto& p : plan) {
        if (p.model->name == "6s") CHECK(p.use.size() == 3);
        else CHECK(p.use.size() == 1 && p.use[0] != "other");
    }
    auto four4 = planEnsemble(m, four, EnsembleMode::Specialists, &err);
    CHECK(four4.size() == 4);   // all from ft
    auto avg = planEnsemble(m, sixStems(), EnsembleMode::AverageAll, &err);
    CHECK(avg.size() == 4);   // "other" still only from the 6-source network
}

static void testJsonAndPresets() {
    SeparationSettings s;
    EventSettings e;
    LayerSettings l;
    s.post.stem("vocals").highCutHz = 15000;
    s.inference.quality = Quality::Extreme;
    SectionOverride o;
    o.label = "B";
    o.post.stem("drums").gainDb = -3;
    s.overrides.push_back(o);
    e.clusters = 5;
    const std::string json = settingsToJson(s, e, l);
    SeparationSettings s2;
    EventSettings e2;
    LayerSettings l2;
    std::string err;
    CHECK(settingsFromJson(json, s2, e2, l2, &err));
    CHECK(s2.post.stemOr("vocals").highCutHz == 15000);
    CHECK(s2.inference.quality == Quality::Extreme);
    CHECK(s2.overrides.size() == 1 && s2.overrides[0].post.stemOr("drums").gainDb == -3);
    CHECK(e2.clusters == 5);
}

static void testSections() {
    // Verse (drums) then chorus (drums + pad) then verse.
    Audio a = drumLoop(120, 24.0, 22050, false);
    Audio b = drumLoop(120, 24.0, 22050, true);
    Audio song = Audio::silent(2, a.frames() * 3, 22050);
    for (int c = 0; c < 2; ++c)
        for (size_t i = 0; i < a.frames(); ++i) {
            song.channels[c][i] = a.channels[c][i];
            song.channels[c][i + a.frames()] = b.channels[c][i] + 0.2f * static_cast<float>(std::sin(i * 0.11));
            song.channels[c][i + 2 * a.frames()] = a.channels[c][i];
        }
    AnalysisOptions o;
    o.instrumentTimeline = false;
    AnalysisResult r;
    std::string err;
    CHECK(analyse(song, o, r, {}, &err));
    for (const auto& s : r.sections) std::printf("  section %s %.1f-%.1f\n", s.label.c_str(), s.start, s.end);
    bool boundaryNear24 = false, boundaryNear48 = false;
    for (const auto& s : r.sections) {
        if (std::fabs(s.start - 24) < 2.5) boundaryNear24 = true;
        if (std::fabs(s.start - 48) < 2.5) boundaryNear48 = true;
    }
    CHECK(boundaryNear24 && boundaryNear48);
    // The two verses share a letter.
    if (r.sections.size() >= 3) CHECK(r.sections.front().label[0] == r.sections.back().label[0]);
    CHECK(!analysisToJson(r).empty());
}

int main() {
    struct { const char* name; void (*fn)(); } tests[] = {
        { "stft round trip", testStftRoundTrip },
        { "demucs spec round trip", testDemucsSpecRoundTrip },
        { "wav round trip", testWavRoundTrip },
        { "resample", testResample },
        { "tempo and beats", testTempoAndBeats },
        { "key", testKey },
        { "events and one-shots", testEvents },
        { "layers and query", testLayers },
        { "post-processing", testPostProcess },
        { "ensemble plan", testEnsemblePlan },
        { "presets", testJsonAndPresets },
        { "sections", testSections },
    };
    for (auto& t : tests) {
        std::printf("%s\n", t.name);
        const int before = failures;
        t.fn();
        std::printf("  %s\n", failures == before ? "ok" : "FAILED");
    }
    std::printf(failures ? "%d failure(s)\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
