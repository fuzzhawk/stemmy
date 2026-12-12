// Which ONNX Runtime the process uses, chosen once at start-up.
//
// On Windows there are two builds of onnxruntime.dll that cannot share a
// process: the DirectML one beside the executable (any DirectX 12 GPU), and
// the CUDA one in cuda\ (NVIDIA only, shipped as an add-on because NVIDIA's
// libraries are large). The DLL is loaded by hand rather than linked, so the
// same executable runs on either.
#pragma once

#include <string>

namespace stm {

struct OrtRuntimeInfo {
    bool loaded = false;
    bool cuda = false;          // the CUDA build is in use
    bool directml = false;      // the DirectML build is in use
    std::string path;           // the onnxruntime.dll actually loaded
    std::string nvidiaGpu;      // the first NVIDIA device's name, when a driver answers
    int cudaDriverVersion = 0;  // e.g. 12080 for a driver supporting CUDA 12.8
    std::string note;           // why this runtime was chosen
    std::string error;
};

// Loads the runtime (idempotent) and initialises the C++ API. Every use of
// ONNX Runtime in the engine goes through this first.
const OrtRuntimeInfo& ensureOrtRuntime();

// Where GPU check verdicts are remembered between runs (a user-writable
// file), or empty when there is nowhere sensible.
std::string gpuCheckCachePath();

// The DirectML session hook, or null when the loaded runtime has none.
using DmlAppendFn = void* (*)(void* sessionOptions, int deviceId);
DmlAppendFn directMlAppend();

} // namespace stm
