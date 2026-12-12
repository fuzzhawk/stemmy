# Building stemmy

## What CI does

`.github/workflows/build.yml`:

1. **models** - exports `htdemucs_6s` and the four `htdemucs_ft` networks
   to ONNX with `tools/export_models.py` (cached on the script's hash).
2. **windows** - builds with MSVC against the ONNX Runtime DirectML NuGet
   package, runs the tests, smoke-tests the CLI on the real models, and zips
   `stemmy.exe`, `stemmy-cli.exe`, the runtime DLLs and the models. It also
   assembles the CUDA add-on (`stemmy-cuda-addon-x64.zip`): the CUDA build of
   ONNX Runtime plus NVIDIA's CUDA 12 / cuDNN 9 DLLs from their PyPI wheels,
   in a `cuda` folder. Tagging `v*` (or running the workflow with a release
   tag) publishes both.
3. **linux** - builds the engine and runs its tests, including the parity
   test of the C++ STFT and ONNX graph against the full PyTorch model.

## Locally on Windows

Needs Visual Studio 2022 (C++ workload), CMake 3.20+, Python 3.11.

```bat
:: ONNX Runtime with DirectML, and DirectML itself
curl -L -o ort.zip https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.22.0/microsoft.ml.onnxruntime.directml.1.22.0.nupkg
tar -xf ort.zip -C deps\ort
curl -L -o dml.zip https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg
tar -xf dml.zip -C deps\dml

cmake -B build -A x64 -DONNXRUNTIME_ROOT=%CD%\deps\ort
cmake --build build --config Release

:: the models (downloads the Demucs weights once)
pip install torch -r tools\requirements.txt
python tools\export_models.py --out build\bin\models

copy deps\ort\runtimes\win-x64\native\*.dll build\bin
copy deps\dml\bin\x64-win\DirectML.dll build\bin
```

## How the runtime is chosen

The executables do not link `onnxruntime.dll`; `src/engine/OrtRuntime.cpp`
loads it at start-up. If `cuda\onnxruntime.dll` exists and the NVIDIA driver
reports a device, the CUDA build is loaded (with `cuda\` added to the DLL
search path for NVIDIA's libraries); otherwise the DirectML build beside the
exe. `STEMMY_ORT=cuda` or `STEMMY_ORT=directml` forces one. Only the headers
of the package passed as `ONNXRUNTIME_ROOT` are used at build time.

To try the CUDA path from a local build, unpack
`microsoft.ml.onnxruntime.gpu.windows` 1.22.0 and copy `onnxruntime.dll`,
`onnxruntime_providers_shared.dll` and `onnxruntime_providers_cuda.dll` into
`build\bin\cuda`, together with `cudart64_12`, `cublas64_12`,
`cublasLt64_12`, `cufft64_11` and the `cudnn*64_9` DLLs.

## Why the STFT is outside the ONNX graph

DirectML does not run ONNX's STFT operator, and exporting `torch.stft` is
fragile. `export_models.py` exports HTDemucs with the spectral transforms
removed; `DemucsSpec` in `src/engine/Demucs.cpp` reproduces Demucs' framing
exactly (reflect padding, normalised Hann STFT, Nyquist bin dropped, two
frames trimmed each side, the inverse's window envelope including the
zero-padded frames). `test_demucs` checks the whole chain against PyTorch.

## Layout

```
src/engine   separation, post-processing, analysis, events, layers, MIDI (portable C++)
src/cli      stemmy-cli
src/app      the GUI
src/gfx, src/ui, src/platform, src/core   renderer, UI, window, WASAPI (from acomposter)
tools        model export
tests        engine tests and the PyTorch parity test
```
