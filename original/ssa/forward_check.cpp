// SIA and SSA cross-check. Generate every potential origin and test earlier fronts directly.
#include "../../model/binary_stdio.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

struct Event {
    double r, x, y, z;
};

double square(double x) { return x * x; }

int main(int argc, char** argv) try {
    if (argc != 3) return 1;
    sia::prepare_binary_stdio();
    std::ifstream source(argv[1], std::ios::binary);
    std::vector<double> radii(131073);
    if (!source.read(reinterpret_cast<char*>(radii.data()), radii.size() * sizeof(double))) return 2;
    std::mt19937_64 rng(std::strtoull(argv[2], nullptr, 10));
    std::uniform_real_distribution<double> unit(0., 1.);
    std::array<double, 2> params;
    std::vector<Event> candidates, origins;
    while (std::cin.read(reinterpret_cast<char*>(params.data()), sizeof(params))) {
        const double mu = params[0], v = params[1];
        // The first field is a Poisson mean, not a unit-interval coordinate.
        if (!(mu >= 0. && mu <= std::numeric_limits<int>::max() && v >= 0. && v <= 1.))
            throw std::invalid_argument("Invalid SSA forward-check abundance or speed");
        const int n = mu == 0. ? 0 : std::poisson_distribution<int>(mu)(rng);
        candidates.clear();
        origins.clear();
        bool reached = false;
        for (int i = 0; i < n; ++i) {
            // Invert the quadratic probability grid in forward_geometry.py.
            const double u = unit(rng);
            const double xq = u <= .5 ? std::sqrt(.5 * u) : 1. - std::sqrt(.5 * (1. - u));
            const double index = xq * (radii.size() - 1);
            int j = std::min(static_cast<int>(index), static_cast<int>(radii.size()) - 2);
            double r = radii[j] + (index - j) * (radii[j + 1] - radii[j]);
            double x, y, z, d2;
            do {
                x = 2 * unit(rng) - 1;
                y = 2 * unit(rng) - 1;
                z = 2 * unit(rng) - 1;
                d2 = x * x + y * y + z * z;
            } while (d2 > 1.);
            // With a common speed, a blocked candidate's earlier owner also reaches its cone.
            reached = reached || d2 <= v * v;
            candidates.push_back({r, r * x, r * y, r * z});
        }
        // Larger conformal lookback radius means an earlier candidate.
        std::sort(candidates.begin(), candidates.end(),
                  [](const Event& a, const Event& b) { return a.r > b.r; });
        for (const Event& c : candidates) {
            bool blocked = false;
            for (const Event& o : origins) {
                if (square(o.x - c.x) + square(o.y - c.y) + square(o.z - c.z)
                    <= square(v * (o.r - c.r))) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) origins.push_back(c);
        }
        std::array<std::int32_t, 2> out{static_cast<std::int32_t>(origins.size()), reached ? 1 : 0};
        std::cout.write(reinterpret_cast<const char*>(out.data()), sizeof(out));
    }
    sia::check_binary_stdio();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
}
