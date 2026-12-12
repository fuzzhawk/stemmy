#include "OrtRuntime.h"
#include "Audio.h"

#include <onnxruntime_cxx_api.h>

#include <cstdlib>
#include <mutex>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace stm {

namespace {

OrtRuntimeInfo g_info;
DmlAppendFn g_dml = nullptr;
std::once_flag g_once;

#ifdef _WIN32
template <class Fn> Fn proc(HMODULE mod, const char* name) {
    return reinterpret_cast<Fn>(reinterpret_cast<void*>(GetProcAddress(mod, name)));
}

std::wstring widen(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

// Asks the NVIDIA driver directly (nvcuda.dll ships with it), so the CUDA
// runtime is only chosen on a machine where it can work.
std::string nvidiaDeviceName(int& driverVersion) {
    HMODULE cuda = LoadLibraryW(L"nvcuda.dll");
    if (!cuda) return {};
    using InitFn = int (*)(unsigned);
    using CountFn = int (*)(int*);
    using GetFn = int (*)(int*, int);
    using NameFn = int (*)(char*, int, int);
    using VersionFn = int (*)(int*);
    auto cuInit = proc<InitFn>(cuda, "cuInit");
    auto cuCount = proc<CountFn>(cuda, "cuDeviceGetCount");
    auto cuGet = proc<GetFn>(cuda, "cuDeviceGet");
    auto cuName = proc<NameFn>(cuda, "cuDeviceGetName");
    auto cuVersion = proc<VersionFn>(cuda, "cuDriverGetVersion");
    if (cuVersion) cuVersion(&driverVersion);
    std::string name;
    int count = 0, dev = 0;
    if (cuInit && cuCount && cuGet && cuName && cuInit(0) == 0 && cuCount(&count) == 0 && count > 0
        && cuGet(&dev, 0) == 0) {
        char buf[256] = {};
        if (cuName(buf, sizeof buf, dev) == 0) name = buf;
        if (name.empty()) name = "NVIDIA GPU";
    }
    // Left loaded: the CUDA runtime will want the driver again shortly.
    return name;
}

void load() {
    const std::string dir = executableDirectory();
    const std::string cudaDir = joinPath(dir, "cuda");
    const std::string cudaDll = joinPath(cudaDir, "onnxruntime.dll");
    const std::string dmlDll = joinPath(dir, "onnxruntime.dll");
    // STEMMY_ORT=cuda|directml overrides the choice (for testing).
    const char* force = std::getenv("STEMMY_ORT");
    const std::string forced = force ? force : "";

    g_info.nvidiaGpu = nvidiaDeviceName(g_info.cudaDriverVersion);
    bool useCuda = false;
    if (forced == "cuda") { useCuda = true; g_info.note = "CUDA runtime forced by STEMMY_ORT"; }
    else if (forced == "directml") g_info.note = "DirectML runtime forced by STEMMY_ORT";
    else if (!fileExists(cudaDll)) g_info.note = "no CUDA add-on installed";
    else if (g_info.nvidiaGpu.empty()) g_info.note = "CUDA add-on present but no NVIDIA driver/GPU answered";
    else if (g_info.cudaDriverVersion > 0 && g_info.cudaDriverVersion < 12000)
        g_info.note = "the NVIDIA driver is too old for the CUDA add-on (it needs CUDA 12 support; update the driver)";
    else { useCuda = true; g_info.note = "CUDA add-on and " + g_info.nvidiaGpu; }

    const std::string path = useCuda ? cudaDll : dmlDll;
    // The CUDA provider and NVIDIA's libraries sit beside the CUDA
    // onnxruntime.dll; let the loader find them there.
    if (useCuda) SetDllDirectoryW(widen(cudaDir).c_str());
    HMODULE mod = LoadLibraryExW(widen(path).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!mod && useCuda) {
        g_info.note += "; the CUDA runtime failed to load (error " + std::to_string(GetLastError()) + "), using DirectML";
        SetDllDirectoryW(nullptr);
        mod = LoadLibraryExW(widen(dmlDll).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        useCuda = false;
    }
    if (!mod) {
        g_info.error = "could not load " + (useCuda ? cudaDll : dmlDll) + " (error " + std::to_string(GetLastError()) + ")";
        return;
    }
    using BaseFn = const OrtApiBase* (ORT_API_CALL*)();
    auto base = proc<BaseFn>(mod, "OrtGetApiBase");
    const OrtApi* api = base ? base()->GetApi(ORT_API_VERSION) : nullptr;
    if (!api) { g_info.error = path + " is not a compatible ONNX Runtime"; return; }
    Ort::InitApi(api);
    g_dml = proc<DmlAppendFn>(mod, "OrtSessionOptionsAppendExecutionProvider_DML");
    g_info.loaded = true;
    g_info.cuda = useCuda;
    g_info.directml = g_dml != nullptr;
    g_info.path = useCuda ? cudaDll : dmlDll;
}
#else
void load() {
    Ort::InitApi(OrtGetApiBase()->GetApi(ORT_API_VERSION));
    g_info.loaded = true;
    g_info.path = "linked";
    g_info.note = "CPU runtime";
}
#endif

} // namespace

std::string gpuCheckCachePath() {
#ifdef _WIN32
    const wchar_t* base = _wgetenv(L"LOCALAPPDATA");
    if (!base || !*base) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, base, -1, nullptr, 0, nullptr, nullptr);
    std::string dir(n > 0 ? n - 1 : 0, '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, base, -1, dir.data(), n, nullptr, nullptr);
    return joinPath(joinPath(dir, "stemmy"), "gpu-check.json");
#else
    return {};
#endif
}

const OrtRuntimeInfo& ensureOrtRuntime() {
    std::call_once(g_once, load);
    return g_info;
}

DmlAppendFn directMlAppend() {
    ensureOrtRuntime();
    return g_dml;
}

} // namespace stm
