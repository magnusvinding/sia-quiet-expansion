#pragma once
#include <charconv>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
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

// Parse the entire decimal token. In particular a negative seed must not
// wrap to an unsigned value, and a mistyped count must not lose its suffix.
template <class Integer> inline Integer cli_integer(std::string_view text) {
    Integer value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument("Invalid integer argument: " + std::string(text));
    return value;
}

// Windows can replace characters in main's narrow argv before we open a file.
// Preserve native paths without requiring a special entry point or -municode.
inline std::filesystem::path cli_path(int argc, char **argv, std::size_t index) {
    if (argc < 0 || index >= static_cast<std::size_t>(argc) || !argv || !argv[index])
        throw std::invalid_argument("Missing command-line path");
#ifdef _WIN32
    int count = 0;
    std::unique_ptr<wchar_t *[], decltype(&LocalFree)> wide(
        ::CommandLineToArgvW(::GetCommandLineW(), &count), &LocalFree);
    if (!wide || count != argc)
        throw std::runtime_error("Cannot read Windows command-line path");
    return wide[index];
#else
    return argv[index];
#endif
}
} // namespace sia
