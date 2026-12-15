// Joint empty-sky and first-arrival sampling across emergence shapes.
#include "../../../model/spatial.hpp"
#include <string_view>

int main(int argc, char **argv) try {
    const std::string_view mode = (argc == 3 || argc == 4) ? argv[2] : "";
    if (mode != "fixed" && mode != "uniform") {
        std::cerr << "Usage: " << argv[0] << " SEED {fixed|uniform} [INPUT_DIR]\n";
        return 1;
    }
    const bool fixed = mode == "fixed";
    const uint64_t seed = sia::cli_integer<uint64_t>(argv[1]);
    return sia::run_spatial(seed, fixed, 14., 1.4, argc == 4 ? sia::cli_path(argc, argv, 3) : ".");
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 2;
}
