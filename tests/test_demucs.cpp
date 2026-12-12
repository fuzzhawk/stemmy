// Compares the C++ STFT framing + ONNX graph against the full PyTorch model,
// for every network in a manifest that has reference files beside it
// (tools/export_models.py --references, or --random-test).
//
//   test_demucs <dir> [cpu|gpu]
#include "engine/Demucs.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

static bool readF32(const std::string& p, std::vector<float>& v) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    v.resize(b.size() / 4);
    std::memcpy(v.data(), b.data(), v.size() * 4);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::puts("usage: test_demucs <dir with manifest.json> [cpu|gpu]"); return 2; }
    const bool gpu = argc > 2 && std::string(argv[2]) == "gpu";
    std::vector<stm::ModelInfo> models;
    std::string err;
    if (!stm::loadManifest(argv[1], models, &err)) { std::puts(err.c_str()); return 1; }
    int failures = 0, checked = 0;
    for (const auto& m : models) {
        std::vector<float> in, ref, out;
        if (!readF32(stm::joinPath(argv[1], m.name + ".in.f32"), in) ||
            !readF32(stm::joinPath(argv[1], m.name + ".out.f32"), ref)) {
            std::printf("%-18s no reference, skipped\n", m.name.c_str());
            continue;
        }
        stm::DemucsNetwork net;
        // No validation: this test is what tells us whether the device is right.
        if (!net.load(m, gpu ? stm::Device::Gpu : stm::Device::Cpu, &err, false)) {
            std::printf("%-18s could not load on %s: %s\n", m.name.c_str(), gpu ? "GPU" : "CPU", err.c_str());
            if (gpu) return 77;   // no GPU here: skipped, not failed
            ++failures;
            continue;
        }
        if (!net.run(in.data(), in.data() + m.segment, out, &err)) {
            std::printf("%-18s run failed: %s\n", m.name.c_str(), err.c_str());
            ++failures;
            continue;
        }
        const double rel = stm::relativeError(out, ref);
        const bool ok = rel < (gpu ? 2e-2 : 1e-3);
        std::printf("%-18s %s relative error %.3g  %s\n", m.name.c_str(), gpu ? "GPU" : "CPU", rel, ok ? "ok" : "FAILED");
        if (!ok) ++failures;
        ++checked;
    }
    if (checked == 0) { std::puts("nothing checked"); return 1; }
    return failures ? 1 : 0;
}
