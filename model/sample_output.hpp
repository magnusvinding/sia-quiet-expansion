#pragma once
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>

namespace sia {
// Stream the original signed 32-bit records to an exclusive sibling file.
// Only a successful close and rename may replace the previous sample.
class SampleOutput {
    std::filesystem::path target, temporary;
    std::FILE *stream = nullptr;

  public:
    explicit SampleOutput(const std::filesystem::path &path) : target(path) {
        const auto status = std::filesystem::symlink_status(target);
        if (std::filesystem::exists(status) && !std::filesystem::is_regular_file(status))
            throw std::runtime_error("Cannot open output " + target.string());
        std::random_device random;
        for (int attempt = 0; attempt < 16; ++attempt) {
            temporary = target;
            temporary += ".tmp-" + std::to_string(random());
            stream = std::fopen(temporary.string().c_str(), "wbx");
            if (stream)
                return;
            if (errno != EEXIST)
                break;
        }
        throw std::runtime_error("Cannot open output " + target.string());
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
        if (std::fwrite(&value, sizeof(value), 1, stream) != 1)
            throw std::runtime_error("Cannot write output " + target.string());
    }
    void commit() {
        const int error = std::fclose(stream);
        stream = nullptr;
        if (error)
            throw std::runtime_error("Cannot write output " + target.string());
        std::filesystem::rename(temporary, target);
        temporary.clear();
    }
};
} // namespace sia
