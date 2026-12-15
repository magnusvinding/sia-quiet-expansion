// Joint empty-sky and first-arrival sampling across emergence shapes.
#include "../../model/spatial.hpp"

int main(int argc, char **argv) try {
    if (argc != 2 && argc != 3) {
        std::cerr << "Usage: " << argv[0] << " SEED [INPUT_DIR]\n";
        return 1;
    }
    const uint64_t seed = sia::cli_integer<uint64_t>(argv[1]);
    return sia::run_spatial(seed, false, 12., 1.2, argc == 3 ? sia::cli_path(argc, argv, 2) : ".");
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 2;
}
