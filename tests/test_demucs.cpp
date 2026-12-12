// Compares the C++ STFT framing + ONNX graph against the full PyTorch model
// on the reference written by tools/export_models.py --random-test.
#include "../src/engine/Demucs.h"
#include <cmath>
#include <cstring>
#include <iterator>
#include <cstdio>
#include <fstream>
#include <vector>

static std::vector<float> readF32(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<float> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), v.size() * 4);
    return v;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::puts("usage: test_demucs <dir with manifest.json>"); return 2; }
    std::vector<stm::ModelInfo> models;
    std::string err;
    if (!stm::loadManifest(argv[1], models, &err)) { std::puts(err.c_str()); return 1; }
    stm::DemucsNetwork net;
    if (!net.load(models[0], stm::Device::Cpu, &err)) { std::puts(err.c_str()); return 1; }
    const auto in = readF32(stm::joinPath(argv[1], models[0].name + ".in.f32"));
    const auto ref = readF32(stm::joinPath(argv[1], models[0].name + ".out.f32"));
    const int L = models[0].segment;
    std::vector<float> out;
    if (!net.run(in.data(), in.data() + L, out, &err)) { std::puts(err.c_str()); return 1; }
    if (out.size() != ref.size()) { std::printf("size %zu vs %zu\n", out.size(), ref.size()); return 1; }
    double num = 0, den = 0, maxErr = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double d = out[i] - ref[i];
        num += d * d; den += double(ref[i]) * ref[i];
        maxErr = std::max(maxErr, std::fabs(d));
    }
    const double rel = std::sqrt(num / (den + 1e-20));
    std::printf("relative error %.3g, max abs %.3g\n", rel, maxErr);
    return rel < 1e-3 ? 0 : 1;
}
