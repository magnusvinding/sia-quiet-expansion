#pragma once
#include "cli_path.hpp"
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace sia {
// Stage binary samples and tab-separated histories in an exclusive sibling file.
// Only a successful close and rename may replace the previous sample.
class SampleOutput {
    std::filesystem::path target, temporary;
    std::FILE *stream = nullptr;

    void require_open() const {
        if (!stream)
            throw std::logic_error("Output stream is closed");
    }

  public:
    explicit SampleOutput(const std::filesystem::path &path) : target(path) {
        const auto status = std::filesystem::symlink_status(target);
        if (std::filesystem::exists(status) && !std::filesystem::is_regular_file(status))
            throw std::runtime_error("Cannot write output " + path_text(target) + " (not a regular file)");
        std::random_device random;
        for (int attempt = 0; attempt < 16; ++attempt) {
            temporary = target;
            temporary += ".tmp-" + std::to_string(random());
#ifdef _WIN32
            stream = ::_wfopen(temporary.c_str(), L"wbx");
#else
            stream = std::fopen(temporary.c_str(), "wbx");
#endif
            if (stream)
                return;
            if (errno != EEXIST)
                break;
        }
        throw std::runtime_error("Cannot open output " + path_text(target));
    }
    SampleOutput(const SampleOutput &) = delete;
    SampleOutput &operator=(const SampleOutput &) = delete;
    ~SampleOutput() {
        if (stream)
            std::fclose(stream);
        if (!temporary.empty()) {
            std::error_code ignored;
            std::filesystem::remove(temporary, ignored);
        }
    }
    void write(std::int32_t value) {
        require_open();
        if (std::fwrite(&value, sizeof(value), 1, stream) != 1)
            throw std::runtime_error("Cannot write output " + path_text(target));
    }
    void write_doubles(const std::vector<double> &values) {
        require_open();
        if (values.empty())
            return;
        if (std::fwrite(values.data(), sizeof(double), values.size(), stream) != values.size())
            throw std::runtime_error("Cannot write output " + path_text(target));
    }
    void write_text(std::string_view value) {
        require_open();
        if (value.empty())
            return;
        if (std::fwrite(value.data(), 1, value.size(), stream) != value.size())
            throw std::runtime_error("Cannot write output " + path_text(target));
    }
    void write_history(const std::vector<int> &counts, const std::vector<int> &reached,
                       const std::vector<int> &candidates) {
        require_open();
        if (counts.size() != reached.size() || counts.size() != candidates.size())
            throw std::invalid_argument("History columns have different lengths");
        if (std::fputs("K\tJ\tN\n", stream) == EOF)
            throw std::runtime_error("Cannot write output " + path_text(target));
        for (std::size_t i = 0; i < counts.size(); ++i)
            if (std::fprintf(stream, "%d\t%d\t%d\n", counts[i], reached[i], candidates[i]) < 0)
                throw std::runtime_error("Cannot write output " + path_text(target));
    }
    void commit() {
        require_open();
        const int error = std::fclose(stream);
        stream = nullptr;
        if (error)
            throw std::runtime_error("Cannot write output " + path_text(target));
        std::filesystem::rename(temporary, target);
        temporary.clear();
    }
};
} // namespace sia
