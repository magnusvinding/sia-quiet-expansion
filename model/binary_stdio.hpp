#pragma once
#include "binary_layout.hpp"

#include <iostream>
#include <stdexcept>
#ifdef _WIN32
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#endif

namespace sia {
// Python exchanges fixed-width records with these samplers. Text translation
// on Windows can treat a byte inside a number as a newline or end of file.
inline void prepare_binary_stdio() {
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 || _setmode(_fileno(stdout), _O_BINARY) == -1)
        throw std::runtime_error("Cannot switch sampler input and output to binary mode");
#endif
    std::ios::sync_with_stdio(false);
}

inline void check_binary_stdio() {
    std::cout.flush();
    if (std::cin.bad() || !std::cin.eof() || std::cin.gcount() != 0)
        throw std::runtime_error("Incomplete sampler input record");
    if (!std::cout)
        throw std::runtime_error("Cannot write sampler output");
}
} // namespace sia
