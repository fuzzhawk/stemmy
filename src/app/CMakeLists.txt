enable_language(RC)

# The Windows GUI. Its renderer, immediate-mode UI, window and WASAPI layers
# come from acomposter (src/gfx, src/ui, src/platform, src/core).
add_library(stemmy_ui STATIC
    ../gfx/DrawList.cpp
    ../gfx/FontAtlas.cpp
    ../gfx/Renderer.cpp
    ../ui/Ui.cpp
    ../ui/Theme.cpp
    ../core/Parameter.cpp
    ../platform/Window.cpp
    ../platform/FileDialog.cpp
    ../platform/WasapiDevice.cpp
    ../platform/AudioDevice.cpp
)
target_include_directories(stemmy_ui PUBLIC ..)
target_link_libraries(stemmy_ui PUBLIC stemmy_flags)
if(NOT MSVC)
    # The borrowed layers are written against MSVC's warning set.
    target_compile_options(stemmy_ui PRIVATE -Wno-unused-function -Wno-sign-compare)
endif()

add_executable(stemmy WIN32 main.cpp App.cpp Player.cpp stemmy.rc)
target_link_libraries(stemmy PRIVATE stemmy_engine stemmy_ui
    d3d11 dxgi d3dcompiler gdi32 user32 shell32 ole32 oleaut32 uuid avrt winmm comdlg32)
if(NOT MSVC)
    target_link_options(stemmy PRIVATE -municode)
endif()
if(MSVC)
    # The manifest is embedded by stemmy.rc; stop the linker adding its own.
    target_link_options(stemmy PRIVATE /MANIFEST:NO)
endif()
