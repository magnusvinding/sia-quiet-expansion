#pragma once
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sia {
// The simulation inputs are dense tables of native doubles. Validate the
// length before converting the signed stream offset into an element count.
inline std::vector<double> read_binary(const std::string &path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("Cannot open " + path);
    const std::streamoff bytes = in.tellg();
    if (bytes <= 0 || bytes % sizeof(double) != 0)
        throw std::runtime_error("Invalid binary table size in " + path);
    std::vector<double> values(bytes / sizeof(double));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(values.data()), bytes))
        throw std::runtime_error("Incomplete read of " + path);
    return values;
}
} // namespace sia
