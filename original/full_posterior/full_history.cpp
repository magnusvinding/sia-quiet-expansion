// Joint empty-sky and first-arrival sampling across emergence shapes.
#include "../../model/spatial.hpp"

int main(int argc, char **argv) try {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " SEED\n";
        return 1;
    }
    const uint64_t seed = std::stoull(argv[1]);
    return run_spatial(seed, false, 12., 1.2);
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 2;
}
