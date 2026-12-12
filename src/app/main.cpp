// stemmy entry point.
#include "App.h"
#include "platform/FileDialog.h"

#include <windows.h>
#include <objbase.h>
#include <shellapi.h>

int WINAPI wWinMain(HINSTANCE, HINSTANCE, LPWSTR, int) {
    const HRESULT co = ::CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    std::string file;
    int argc = 0;
    if (LPWSTR* argv = ::CommandLineToArgvW(::GetCommandLineW(), &argc)) {
        if (argc > 1) {
            const int n = ::WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, nullptr, 0, nullptr, nullptr);
            file.resize(n > 0 ? n - 1 : 0);
            ::WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, file.data(), n, nullptr, nullptr);
        }
        ::LocalFree(argv);
    }
    int code = 0;
    {
        stm::app::App app;
        if (!app.initialise(file)) {
            acm::platform::messageDialog(nullptr, "stemmy could not start", app.errorText(), true);
            code = 1;
        } else {
            code = app.run();
        }
    }
    if (SUCCEEDED(co)) ::CoUninitialize();
    return code;
}
