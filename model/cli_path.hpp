#pragma once
#include <cstddef>
#include <filesystem>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#include <memory>
#include <stdexcept>
#ifdef _MSC_VER
#pragma comment(lib, "Shell32.lib")
#endif
#endif

namespace sia {
// Diagnostics need UTF-8 bytes in a std::string. Only the char8_t version
// of u8string() requires copying its byte representation into a new string.
inline std::string path_text(const std::filesystem::path &path) {
#ifdef __cpp_lib_char8_t
    const auto bytes = path.u8string();
    return {reinterpret_cast<const char *>(bytes.data()), bytes.size()};
#else
    return path.u8string();
#endif
}

// Windows can replace characters in main's narrow argv before we open a file.
// Preserve native paths without requiring a special entry point or -municode.
inline std::filesystem::path cli_path([[maybe_unused]] int argc, [[maybe_unused]] char **argv,
                                      std::size_t index) {
#ifdef _WIN32
    int count = 0;
    std::unique_ptr<wchar_t *[], decltype(&LocalFree)> wide(
        ::CommandLineToArgvW(::GetCommandLineW(), &count), &LocalFree);
    if (!wide || count != argc || index >= static_cast<std::size_t>(count))
        throw std::runtime_error("Cannot read Windows command-line path");
    return wide[index];
#else
    return argv[index];
#endif
}
} // namespace sia
