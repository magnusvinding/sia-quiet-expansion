#pragma once
#include "cli_path.hpp"
#include "binary_layout.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace sia {
// The simulation inputs are dense tables of native doubles. Validate the
// length before converting the signed stream offset into an element count.
inline std::vector<double> read_binary(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("Cannot open " + path_text(path));
    const std::streamoff bytes = in.tellg();
    if (bytes <= 0 || bytes > std::numeric_limits<std::streamsize>::max() ||
        static_cast<std::uintmax_t>(bytes) > std::numeric_limits<std::size_t>::max() ||
        bytes % static_cast<std::streamoff>(sizeof(double)) != 0)
        throw std::runtime_error("Invalid binary table size in " + path_text(path));
    std::vector<double> values(static_cast<std::size_t>(bytes) / sizeof(double));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("Incomplete read of " + path_text(path));
    return values;
}
} // namespace sia
