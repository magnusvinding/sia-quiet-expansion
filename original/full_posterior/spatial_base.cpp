#include "../../model/grid.hpp"

int main(int argc, char **argv) try {
    return sia::run_grid(argc, argv, "spatial_inverse.bin");
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 2;
}
