cmake_minimum_required(VERSION 3.20)

project(stemmy
    VERSION 0.1.0
    DESCRIPTION "stemmy - offline stem separation lab"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
foreach(cfg Debug Release RelWithDebInfo MinSizeRel)
    string(TOUPPER ${cfg} CFG)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CFG} ${CMAKE_BINARY_DIR}/bin)
endforeach()

option(STEMMY_BUILD_TESTS "Build the tests" ON)
option(STEMMY_BUILD_APP   "Build the Windows GUI (Windows only)" ${WIN32})

# ONNX Runtime: point ONNXRUNTIME_ROOT at an unpacked release or NuGet package
# (the directory holding include/ and lib/, or build/native + runtimes/).
# On Windows only the headers are used: onnxruntime.dll is loaded at run time
# (the DirectML build beside the exe, or the CUDA build from cuda\), so the
# same executables drive either GPU path. See src/engine/OrtRuntime.h.
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime package root")
option(STEMMY_DIRECTML "Build the GPU paths (DirectML / CUDA runtimes)" ${WIN32})

find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h
    PATHS ${ONNXRUNTIME_ROOT}/include ${ONNXRUNTIME_ROOT}/build/native/include
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
find_library(ORT_LIBRARY NAMES onnxruntime onnxruntime.lib
    PATHS ${ONNXRUNTIME_ROOT}/lib ${ONNXRUNTIME_ROOT}/runtimes/win-x64/native
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
if(WIN32)
    set(ORT_LIBRARY "")
endif()
if(NOT ORT_INCLUDE_DIR OR (NOT WIN32 AND NOT ORT_LIBRARY))
    message(FATAL_ERROR "ONNX Runtime not found; set ONNXRUNTIME_ROOT (see docs/BUILDING.md)")
endif()

add_library(stemmy_flags INTERFACE)
if(MSVC)
    target_compile_options(stemmy_flags INTERFACE /W4 /permissive- /utf-8 /EHsc /wd4100
        $<$<CONFIG:Release>:/O2 /fp:fast>)
else()
    target_compile_options(stemmy_flags INTERFACE -Wall -Wextra -Wno-unused-parameter -O2)
endif()

if(WIN32)
    target_compile_definitions(stemmy_flags INTERFACE UNICODE _UNICODE NOMINMAX
        WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00 WINVER=0x0A00 _CRT_SECURE_NO_WARNINGS)
endif()
if(MINGW)
    # Static runtime, so the shipped binaries need no MinGW DLLs.
    target_link_options(stemmy_flags INTERFACE -static-libgcc -static-libstdc++ -static)
endif()

add_library(stemmy_engine STATIC
    src/engine/Audio.cpp
    src/engine/Fft.cpp
    src/engine/Json.cpp
    src/engine/Demucs.cpp
    src/engine/Separator.cpp
    src/engine/PostProcess.cpp
    src/engine/Analysis.cpp
    src/engine/Events.cpp
    src/engine/Layers.cpp
    src/engine/Midi.cpp
    src/engine/Project.cpp
    src/engine/OrtRuntime.cpp
)
target_include_directories(stemmy_engine PUBLIC src ${ORT_INCLUDE_DIR})
target_link_libraries(stemmy_engine PUBLIC stemmy_flags ${ORT_LIBRARY})
# The ORT C++ wrapper is initialised by OrtRuntime once the DLL is chosen.
target_compile_definitions(stemmy_engine PUBLIC ORT_API_MANUAL_INIT)
if(MINGW)
    # onnxruntime_c_api.h spells the calling convention the MSVC way, which
    # only some mingw headers define.
    target_compile_options(stemmy_engine PUBLIC -include ${CMAKE_CURRENT_SOURCE_DIR}/cmake/mingw_ort_compat.h)
endif()
if(STEMMY_DIRECTML)
    target_compile_definitions(stemmy_engine PRIVATE STEMMY_DIRECTML=1)
endif()
if(WIN32)
    target_link_libraries(stemmy_engine PUBLIC mfplat mfreadwrite mfuuid ole32)
else()
    find_package(Threads REQUIRED)
    target_link_libraries(stemmy_engine PUBLIC Threads::Threads)
endif()

add_executable(stemmy-cli src/cli/main.cpp)
target_link_libraries(stemmy-cli PRIVATE stemmy_engine)

if(STEMMY_BUILD_APP)
    add_subdirectory(src/app)
endif()

if(STEMMY_BUILD_TESTS)
    enable_testing()
    add_executable(stemmy_tests tests/test_main.cpp)
    target_link_libraries(stemmy_tests PRIVATE stemmy_engine)
    add_test(NAME engine COMMAND stemmy_tests)
    add_executable(test_demucs tests/test_demucs.cpp)
    target_link_libraries(test_demucs PRIVATE stemmy_engine)
    # Directories holding a manifest and PyTorch reference outputs.
    set(STEMMY_TEST_MODELS "" CACHE STRING "Model directories for the parity test (;-separated)")
    foreach(dir IN LISTS STEMMY_TEST_MODELS)
        get_filename_component(tag ${dir} NAME)
        add_test(NAME parity_cpu_${tag} COMMAND test_demucs ${dir} cpu)
        if(STEMMY_DIRECTML)
            add_test(NAME parity_gpu_${tag} COMMAND test_demucs ${dir} gpu)
            set_tests_properties(parity_gpu_${tag} PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 3000)
        endif()
    endforeach()
endif()
