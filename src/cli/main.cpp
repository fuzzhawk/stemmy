// stemmy-cli: everything the GUI does, scriptable and batchable.
#include "engine/Analysis.h"
#include "engine/Audio.h"
#include "engine/Events.h"
#include "engine/Layers.h"
#include "engine/Midi.h"
#include "engine/Project.h"
#include "engine/OrtRuntime.h"
#include "engine/Separator.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace stm;

namespace {

const char* kUsage = R"(stemmy-cli - offline stem separation lab

usage:
  stemmy-cli analyze  <input> [--json report.json] [--no-timeline]
  stemmy-cli separate <input|folder> -o <dir> [separation options]
  stemmy-cli oneshots <input> -o <dir> [--from <stem>] [event options] [--midi]
  stemmy-cli discover <input> -o <dir> [--from <stem>] [--layers N]
  stemmy-cli extract  <input> -o <dir> --region t0:t1:f0:f1 [--region ...] [--strength p]
  stemmy-cli midi     <input> -o <file.mid> [--from <stem>] [--quantise 0.25]
  stemmy-cli selftest [--models <dir>]     check every network on CPU and GPU

separation options:
  --stems a,b,c        vocals,drums,bass,guitar,piano,other (default: all six)
  --quality q          draft | high | highest (default) | extreme
  --shifts N           test-time shifts (overrides quality)
  --overlap f          segment overlap 0..0.9 (overrides quality)
  --ensemble m         specialists (default) | average
  --residual m         other (default) | stem | discard
  --mask-iterations N  soft-mask refinement passes
  --mask-amount f      0 = raw model output .. 1 = fully re-masked (all stems)
  --mask-exponent f    mask sharpness (all stems)
  --set stem.key=val   any per-stem parameter, e.g. --set vocals.highCutHz=16000
  --sections           apply per-section overrides from the preset to analysed sections
  --preset file.json   settings saved from the GUI
  --save-preset f.json write the effective settings
  --float              write 32-bit float WAV (default 24-bit)
  --cpu | --gpu        force the device (default: GPU when available)
  --models <dir>       model folder (default: models/ beside the executable)

event options:
  --sensitivity f  --clusters N (0 = auto)  --max-length-ms f  --clips-per-cluster N
)";

struct Args {
    std::string command, input, output, from, json, presetIn, presetOut, models;
    std::vector<std::string> regions, sets;
    std::map<std::string, std::string> opts;
    bool flag(const std::string& k) const { return opts.count(k) > 0; }
    std::string get(const std::string& k, const std::string& d = "") const {
        auto it = opts.find(k);
        return it == opts.end() ? d : it->second;
    }
};

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep)) if (!item.empty()) out.push_back(item);
    return out;
}

Progress consoleProgress() {
    Progress p;
    p.report = [last = std::string(), lastPct = -1](float f, const std::string& stage) mutable {
        const int pct = static_cast<int>(f * 100);
        if (pct == lastPct && stage == last) return;
        lastPct = pct; last = stage;
        std::fprintf(stderr, "\r  %3d%%  %-48s", pct, stage.c_str());
        if (f >= 1.0f) std::fprintf(stderr, "\n");
        std::fflush(stderr);
    };
    return p;
}

bool setParam(StemParams& s, const std::string& key, float v) {
    if (key == "gainDb") s.gainDb = v;
    else if (key == "maskExponent") s.maskExponent = v;
    else if (key == "maskAmount") s.maskAmount = v;
    else if (key == "bleedThreshold") s.bleedThreshold = v;
    else if (key == "bleedReductionDb") s.bleedReductionDb = v;
    else if (key == "lowCutHz") s.lowCutHz = v;
    else if (key == "highCutHz") s.highCutHz = v;
    else if (key == "gateDb") s.gateDb = v;
    else if (key == "gateReleaseMs") s.gateReleaseMs = v;
    else if (key == "enabled") s.enabled = v != 0;
    else return false;
    return true;
}

int fail(const std::string& m) { std::fprintf(stderr, "error: %s\n", m.c_str()); return 1; }

struct Context {
    Args a;
    SeparationSettings sep;
    EventSettings ev;
    LayerSettings lay;
    std::vector<ModelInfo> models;
    SampleFormat format = SampleFormat::Pcm24;
};

bool loadModels(Context& c, std::string& err) {
    if (!c.models.empty()) return true;
    return loadManifest(c.a.models, c.models, &err);
}

// Separates and post-processes; returns the final stems.
bool separate(Context& c, const Audio& in, FinalStems& out, RawStems* rawOut, std::string& err) {
    if (!loadModels(c, err)) return false;
    RawStems raw;
    if (!runModels(in, c.models, c.sep, raw, consoleProgress(), &err)) return false;
    std::fprintf(stderr, "  ran on %s\n", raw.deviceNote.c_str());
    for (const auto& n : raw.loadNotes) std::fprintf(stderr, "    %s\n", n.c_str());
    if (c.a.flag("sections") && !c.sep.overrides.empty()) {
        // Preset overrides are templates keyed by section label; map them onto
        // this song's analysed sections.
        AnalysisOptions ao;
        ao.instrumentTimeline = false;
        ao.events = false;
        AnalysisResult ar;
        analyse(in, ao, ar, {}, &err);
        std::vector<SectionOverride> mapped;
        for (const auto& sec : ar.sections)
            for (const auto& o : c.sep.overrides)
                if (!o.label.empty() && sec.label.rfind(o.label, 0) == 0) {
                    SectionOverride m = o;
                    m.start = sec.start; m.end = sec.end; m.label = sec.label;
                    mapped.push_back(m);
                }
        c.sep.overrides = mapped;
        std::fprintf(stderr, "  %zu section overrides applied\n", mapped.size());
    }
    out = postProcess(raw, c.sep, consoleProgress());
    if (rawOut) *rawOut = std::move(raw);
    return true;
}

bool writeStems(Context& c, const FinalStems& st, int originalRate, const std::string& dir, const std::string& base) {
    makeDirectories(dir);
    for (size_t i = 0; i < st.names.size(); ++i) {
        Audio a = st.audio[i];
        if (originalRate != a.sampleRate) a = resample(a, originalRate);
        const std::string path = joinPath(dir, base + "_" + st.names[i] + ".wav");
        std::string err;
        if (!writeWav(path, a, c.format, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return false; }
        std::printf("%s\n", path.c_str());
    }
    return true;
}

Audio pickSource(Context& c, const Audio& in, std::string& err, bool& ok) {
    ok = true;
    if (c.a.from.empty() || c.a.from == "mix") return in;
    c.sep.stems = sixStems();
    FinalStems st;
    if (!separate(c, in, st, nullptr, err)) { ok = false; return {}; }
    for (size_t i = 0; i < st.names.size(); ++i) if (st.names[i] == c.a.from) return st.audio[i];
    err = "no stem named " + c.a.from;
    ok = false;
    return {};
}

} // namespace

int selfTest(const std::string& modelsDir) {
    std::vector<ModelInfo> models;
    std::string err;
    if (!loadManifest(modelsDir, models, &err)) return fail(err);
    const OrtRuntimeInfo& rt = ensureOrtRuntime();
    if (!rt.loaded) return fail(rt.error);
    std::printf("ONNX Runtime: %s\n", rt.path.c_str());
    std::printf("  %s build (%s)\n", rt.cuda ? "CUDA" : rt.directml ? "DirectML" : "CPU-only", rt.note.c_str());
    if (!rt.nvidiaGpu.empty())
        std::printf("  NVIDIA GPU: %s, driver supports CUDA %d.%d\n", rt.nvidiaGpu.c_str(),
                    rt.cudaDriverVersion / 1000, (rt.cudaDriverVersion % 1000) / 10);
    std::printf("models in %s\n\n", modelsDir.c_str());
    // The app re-checks on its next start rather than trusting old results.
    forgetGpuChecks();
    int bad = 0, gpuNets = 0;
    for (const auto& m : models) {
        std::printf("%s\n", m.file.c_str());
        const DeviceCheck r = checkDevices(m);
        if (!r.cpuError.empty()) { std::printf("  CPU   failed: %s\n\n", r.cpuError.c_str()); ++bad; continue; }
        std::printf("  CPU   %.2f s per segment, output peak %.2f\n", r.cpuSeconds, r.outputPeakCpu);
        if (r.attempts.empty()) { std::printf("  GPU   none available in this runtime\n\n"); continue; }
        bool anyGood = false;
        int fastest = -1;
        for (size_t i = 0; i < r.attempts.size(); ++i)
            if (r.attempts[i].ok && (fastest < 0 || r.attempts[i].seconds < r.attempts[fastest].seconds)) fastest = static_cast<int>(i);
        for (size_t i = 0; i < r.attempts.size(); ++i) {
            const auto& a = r.attempts[i];
            if (a.ran)
                std::printf("  GPU   %-58s %.2f s, error %.2e  %s\n", a.label.c_str(), a.seconds, a.error,
                            !a.ok ? "WRONG" : static_cast<int>(i) == fastest ? "ok  <- used" : "ok");
            else
                std::printf("  GPU   %-58s failed: %s\n", a.label.c_str(), a.failure.c_str());
            anyGood |= a.ok;
        }
        if (fastest >= 0 && r.attempts[fastest].seconds > r.cpuSeconds) {
            std::printf("  (the GPU is slower than the CPU for this network, so the CPU is used)\n");
            anyGood = false;
        }
        if (anyGood) ++gpuNets; else ++bad;
        std::printf("\n");
    }
    if (bad) std::printf("%d network(s) cannot use the GPU here; stemmy will run them on the CPU.\n", bad);
    else if (gpuNets) std::printf("all networks run correctly on the GPU\n");
    else std::printf("all good (CPU only)\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "selftest") {
        std::string dir = joinPath(executableDirectory(), "models");
        for (int i = 2; i + 1 < argc; ++i) if (std::string(argv[i]) == "--models") dir = argv[i + 1];
        return selfTest(dir);
    }
    if (argc < 3) { std::fputs(kUsage, stdout); return argc < 2 ? 1 : 0; }
    Context c;
    Args& a = c.a;
    a.command = argv[1];
    a.input = argv[2];
    a.models = joinPath(executableDirectory(), "models");
    for (int i = 3; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (k == "-o") a.output = next();
        else if (k == "--from") a.from = next();
        else if (k == "--json") a.json = next();
        else if (k == "--preset") a.presetIn = next();
        else if (k == "--save-preset") a.presetOut = next();
        else if (k == "--models") a.models = next();
        else if (k == "--region") a.regions.push_back(next());
        else if (k == "--set") a.sets.push_back(next());
        else if (k.rfind("--", 0) == 0) {
            const bool takesValue = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0
                && k != "--float" && k != "--cpu" && k != "--gpu" && k != "--midi" && k != "--sections" && k != "--no-timeline";
            a.opts[k.substr(2)] = takesValue ? next() : "1";
        } else return fail("unexpected argument " + k);
    }
    std::string err;
    if (!a.presetIn.empty()) {
        std::string text;
        if (!readTextFile(a.presetIn, text) || !settingsFromJson(text, c.sep, c.ev, c.lay, &err))
            return fail("could not read preset: " + err);
    }
    auto& inf = c.sep.inference;
    if (a.flag("stems")) c.sep.stems = split(a.get("stems"), ',');
    if (a.flag("quality")) {
        const std::string q = a.get("quality");
        inf.quality = q == "draft" ? Quality::Draft : q == "high" ? Quality::High : q == "extreme" ? Quality::Extreme : Quality::Highest;
    }
    if (a.flag("shifts")) inf.shiftsOverride = std::atoi(a.get("shifts").c_str());
    if (a.flag("overlap")) inf.overlapOverride = static_cast<float>(std::atof(a.get("overlap").c_str()));
    if (a.flag("ensemble")) inf.ensemble = a.get("ensemble") == "average" ? EnsembleMode::AverageAll : EnsembleMode::Specialists;
    if (a.flag("cpu")) inf.device = 2;
    if (a.flag("gpu")) inf.device = 1;
    if (a.flag("float")) c.format = SampleFormat::Float32;
    if (a.flag("residual")) {
        const std::string r = a.get("residual");
        c.sep.post.residual = r == "discard" ? ResidualMode::Discard : r == "stem" ? ResidualMode::OwnStem : ResidualMode::ToOther;
    }
    if (a.flag("mask-iterations")) c.sep.post.maskIterations = std::atoi(a.get("mask-iterations").c_str());
    for (const auto& s : sixStems()) {
        StemParams& p = c.sep.post.stem(s);
        if (a.flag("mask-amount")) p.maskAmount = static_cast<float>(std::atof(a.get("mask-amount").c_str()));
        if (a.flag("mask-exponent")) p.maskExponent = static_cast<float>(std::atof(a.get("mask-exponent").c_str()));
    }
    for (const auto& s : a.sets) {
        const auto dot = s.find('.'), eq = s.find('=');
        if (dot == std::string::npos || eq == std::string::npos || eq < dot) return fail("--set expects stem.key=value");
        if (!setParam(c.sep.post.stem(s.substr(0, dot)), s.substr(dot + 1, eq - dot - 1),
                      static_cast<float>(std::atof(s.substr(eq + 1).c_str()))))
            return fail("unknown parameter in " + s);
    }
    if (a.flag("sensitivity")) c.ev.sensitivity = static_cast<float>(std::atof(a.get("sensitivity").c_str()));
    if (a.flag("clusters")) c.ev.clusters = std::atoi(a.get("clusters").c_str());
    if (a.flag("max-length-ms")) c.ev.maxLengthMs = static_cast<float>(std::atof(a.get("max-length-ms").c_str()));
    if (a.flag("clips-per-cluster")) c.ev.clipsPerCluster = std::atoi(a.get("clips-per-cluster").c_str());
    if (a.flag("layers")) c.lay.components = std::atoi(a.get("layers").c_str());
    if (!a.presetOut.empty()) writeTextFile(a.presetOut, settingsToJson(c.sep, c.ev, c.lay));

    // Batch: a folder input runs the separation over every audio file in it.
    std::vector<std::string> inputs = { a.input };
    if (!fileExists(a.input)) return fail("no such file: " + a.input);
    const auto listed = listAudioFiles(a.input);
    if (!listed.empty()) inputs = listed;

    int status = 0;
    for (const std::string& path : inputs) {
        std::fprintf(stderr, "%s\n", path.c_str());
        Audio in;
        if (!loadAudio(path, in, &err)) { std::fprintf(stderr, "  %s\n", err.c_str()); status = 1; continue; }
        const std::string base = fileStem(path);
        const std::string outDir = a.output.empty() ? joinPath(parentPath(path), base + "_stemmy") : a.output;

        if (a.command == "analyze" || a.command == "analyse") {
            AnalysisOptions ao;
            ao.modelsDir = a.models;
            ao.device = inf.device;
            ao.eventSettings = c.ev;
            ao.instrumentTimeline = !a.flag("no-timeline");
            AnalysisResult r;
            std::string note;
            if (!analyse(in, ao, r, consoleProgress(), &note)) return fail(note);
            if (!note.empty()) std::fprintf(stderr, "  note: %s\n", note.c_str());
            const std::string json = analysisToJson(r);
            if (!a.json.empty()) writeTextFile(a.json, json);
            std::printf("tempo    %.1f BPM (confidence %.2f)\n", r.bpm, r.bpmConfidence);
            std::printf("key      %s (confidence %.2f)\n", r.key.c_str(), r.keyConfidence);
            std::printf("sections");
            for (const auto& s : r.sections) std::printf("  %s %.1f-%.1fs [%s]", s.label.c_str(), s.start, s.end, s.key.c_str());
            std::printf("\ninstruments\n");
            for (const auto& p : r.presence) std::printf("  %-8s %3.0f%% of the song\n", p.name.c_str(), p.coverage * 100);
            std::printf("sound types (%zu events)\n", r.events.events.size());
            for (const auto& cl : r.events.clusters) std::printf("  %-16s x%-4d note %d\n", cl.name.c_str(), cl.count, cl.midiNote);
        } else if (a.command == "separate") {
            FinalStems st;
            if (!separate(c, in, st, nullptr, err)) { std::fprintf(stderr, "  %s\n", err.c_str()); status = 1; continue; }
            if (!writeStems(c, st, in.sampleRate, outDir, base)) status = 1;
        } else if (a.command == "oneshots" || a.command == "midi") {
            bool ok;
            Audio src = pickSource(c, in, err, ok);
            if (!ok) return fail(err);
            EventMap map;
            map.source = a.from.empty() ? "mix" : a.from;
            detectEvents(src, c.ev, map);
            std::fprintf(stderr, "  %zu events in %zu sound types\n", map.events.size(), map.clusters.size());
            for (const auto& cl : map.clusters) std::fprintf(stderr, "    %-16s x%d\n", cl.name.c_str(), cl.count);
            MidiOptions mo;
            {
                double fps = 0;
                auto env = onsetEnvelope(analysisMono(in, 22050), 22050, 256, fps);
                float conf;
                mo.bpm = estimateTempo(env, fps, conf);
                mo.beats = trackBeats(env, fps, mo.bpm);
            }
            if (a.flag("quantise")) mo.quantiseBeats = static_cast<float>(std::atof(a.get("quantise").c_str()));
            if (a.command == "midi") {
                const std::string out = a.output.empty() ? joinPath(parentPath(path), base + ".mid") : a.output;
                if (!writeEventMidi(out, map, mo, &err)) return fail(err);
                std::printf("%s\n", out.c_str());
            } else {
                const int n = exportOneShots(src, map, c.ev, outDir, c.format, &err);
                std::printf("%d clips in %s\n", n, outDir.c_str());
                if (a.flag("midi")) writeEventMidi(joinPath(outDir, base + "_events.mid"), map, mo, &err);
            }
        } else if (a.command == "discover") {
            bool ok;
            Audio src = pickSource(c, in, err, ok);
            if (!ok) return fail(err);
            LayerModel model;
            if (!discoverLayers(src, c.lay, model, consoleProgress())) return fail("cancelled");
            makeDirectories(outDir);
            auto groups = renderLayerGroups(src, model, c.lay.maskExponent);
            for (size_t i = 0; i < groups.size(); ++i) {
                const Layer& L = model.layers[groups[i].first];
                char name[256];
                std::snprintf(name, sizeof name, "%s_layer%02d_%s.wav", base.c_str(), groups[i].first + 1, L.name.c_str());
                std::string fn = name;
                for (char& ch : fn) if (ch == ' ') ch = '-';
                writeWav(joinPath(outDir, fn), groups[i].second, c.format, &err);
                std::printf("%-28s %5.1f%% energy, active %3.0f%%  -> %s\n", L.name.c_str(), L.energyShare * 100, L.activity * 100, fn.c_str());
            }
        } else if (a.command == "extract") {
            std::vector<QueryRegion> regions;
            for (const auto& r : a.regions) {
                auto p = split(r, ':');
                if (p.size() != 4) return fail("--region expects t0:t1:f0:f1 (seconds and Hz)");
                regions.push_back({ std::atof(p[0].c_str()), std::atof(p[1].c_str()),
                                    static_cast<float>(std::atof(p[2].c_str())), static_cast<float>(std::atof(p[3].c_str())) });
            }
            Audio target, rest;
            const float strength = a.flag("strength") ? static_cast<float>(std::atof(a.get("strength").c_str())) : 1.5f;
            if (!extractByExample(in, regions, 3, 12, strength, target, rest, consoleProgress(), &err)) return fail(err);
            makeDirectories(outDir);
            writeWav(joinPath(outDir, base + "_extracted.wav"), target, c.format, &err);
            writeWav(joinPath(outDir, base + "_remainder.wav"), rest, c.format, &err);
            std::printf("%s\n", outDir.c_str());
        } else {
            std::fputs(kUsage, stdout);
            return 1;
        }
    }
    return status;
}
