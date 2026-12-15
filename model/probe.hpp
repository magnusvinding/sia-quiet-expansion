#pragma once
#include "binary_table.hpp"
#include "cli_path.hpp"
// Unbiased coupled correction for the quiet-sky probability at arbitrary speed.
// A loud candidate is harmless if there is a quiet candidate in its past cone.
// A quiet candidate that was itself prevented from launching has an earlier
// ancestor. Cone containment makes this test exact for the all-empty event.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "sampling.hpp"
#include <filesystem>

namespace sia {
struct Point {
    double x, y, z, t;
};
struct Reveal {
    Point tip;
    double stop;
    Point point;
};
inline bool in_cone(const Point &p, const Point &tip, double v) {
    return p.t <= tip.t && sq(p.x - tip.x) + sq(p.y - tip.y) + sq(p.z - tip.z) <= sq(v * (tip.t - p.t));
}
inline Point sphere(Random &gen, const Point &center, double radius, double time) {
    double x, y, z;
    do {
        x = 2 * gen.uniform() - 1;
        y = 2 * gen.uniform() - 1;
        z = 2 * gen.uniform() - 1;
    } while (x * x + y * y + z * z >= 1.);
    return {center.x + radius * x, center.y + radius * y, center.z + radius * z, time};
}
struct Cone {
    std::vector<double> data, inv;
    int n, nz;
    double R, scale, dz, lo;
    const double *I, *logF;
    explicit Cone(const std::filesystem::path &inputs = ".")
        : data(read_binary(inputs / "cosmology.bin")), inv(read_binary(inputs / "inverse.bin")) {
        // The largest signed moment index below is 4*n + 3.
        constexpr int max_intervals = (std::numeric_limits<int>::max() - 3) / 4;
        if (data.size() < 10 ||
            !(data[0] >= 1 && data[0] <= max_intervals && data[0] == std::floor(data[0])) ||
            !(data[1] > 0 && std::isfinite(data[1])))
            throw std::runtime_error("Invalid header in cosmology.bin");
        if (inv.size() != 4 + 2 * (71 * 512 + 1))
            throw std::runtime_error("Invalid quantile table in inverse.bin");
        n = static_cast<int>(data[0]);
        R = data[1];
        scale = n / R;
        I = data.data() + 2;
        const std::size_t offset = 2 + 4 * (static_cast<std::size_t>(n) + 1);
        if (data.size() < offset + 5 || data.size() - offset - 3 > std::numeric_limits<int>::max() ||
            data[offset] != static_cast<double>(data.size() - offset - 3) ||
            !(data[offset + 2] > data[offset + 1]))
            throw std::runtime_error("Invalid exposure table in cosmology.bin");
        const double *q = data.data() + offset;
        nz = static_cast<int>(data.size() - offset - 3);
        lo = q[1];
        dz = (nz - 1) / (q[2] - q[1]);
        logF = q + 3;
    }
    double mean(double mu, double v) const {
        double l = (std::log10(std::max(mu * v * v * v, 1.e-16)) - lo) * dz;
        int j = std::clamp(int(l), 0, nz - 2);
        return mu * std::exp(logF[j] + (l - j) * (logF[j + 1] - logF[j]));
    }
    double global_time(double q) const {
        constexpr int B = 512, L = 71 * B + 1;
        int side = q > .5;
        if (side)
            q = 1 - q;
        const double *a = inv.data() + 4 + side * L;
        if (q >= .5)
            return 2 * a[L - 1];
        int e;
        double off = (2 * std::frexp(std::max(q, 0x1p-72), &e) - 1) * B;
        int k = int(off), i = (e + 71) * B + k;
        return 2 * (a[i] + (off - k) * (a[i + 1] - a[i]));
    }
    double exposure(double u) const {
        double f = u * scale;
        int j = std::clamp(int(f), 0, n - 1);
        return I[4 * j + 3] + (f - j) * (I[4 * j + 7] - I[4 * j + 3]);
    }
    double partial(int idx, double tip) const {
        const double *b = I + 4 * idx;
        double d = tip - idx / scale;
        return b[3] + d * (3 * b[2] + d * (3 * b[1] + d * b[0]));
    }
    // Conditional time of a Poisson point in a test event's backward cone.
    double local_time(double tip, double target) const {
        int low = 0, high = std::min(n, int(tip * scale) + 1);
        while (high - low > 1) {
            int mid = (low + high) / 2;
            if (partial(mid, tip) < target)
                low = mid;
            else
                high = mid;
        }
        double a = partial(low, tip), eh = std::min(high / scale, tip);
        double b = high / scale > tip ? exposure(tip) : partial(high, tip);
        return low / scale + std::clamp((target - a) / std::max(b - a, 1.e-300), 0., 1.) * (eh - low / scale);
    }
};

struct Sampler {
    const Cone &table;
    Random gen;
    std::vector<Reveal> known;
    Sampler(const Cone &t, uint64_t seed) : table(t), gen(seed) { known.reserve(150); }
    int correction(double mu, double speed, double r) {
        const double loud = mu * r, quiet = mu * (1 - r) * speed * speed * speed;
        if (loud <= 0. || quiet <= 0.)
            return 0;
        bool actual = true, indep = true;
        known.clear();
        for (double f = gen.exponential() / loud; f < 1.; f += gen.exponential() / loud) {
            double time = table.global_time(f), lambda = quiet * table.exposure(time);
            if (lambda > 65.)
                break;
            double draw = gen.exponential();
            bool ind_hit = draw <= lambda;
            indep = indep && ind_hit;
            if (actual) {
                Point tip = sphere(gen, {0., 0., 0., 0.}, table.R - time, time);
                bool hit = false;
                for (const auto &old : known)
                    if (in_cone(old.point, tip, speed)) {
                        hit = true;
                        break;
                    }
                if (!hit) {
                    // Generate an independent Poisson process inside the new
                    // cone. Keep only points in its previously unexamined part.
                    for (; draw <= lambda; draw += gen.exponential()) {
                        double qt = table.local_time(time, draw / quiet);
                        auto pt = sphere(gen, tip, speed * (time - qt), qt);
                        bool seen = false;
                        for (const auto &old : known) {
                            if (qt <= old.stop && in_cone(pt, old.tip, speed)) {
                                seen = true;
                                break;
                            }
                        }
                        if (!seen) {
                            known.push_back({tip, qt, pt});
                            hit = true;
                            break;
                        }
                    }
                }
                actual = hit;
            }
            if (!actual && !indep)
                break;
        }
        return int(actual) - int(indep);
    }
};

inline double gaussian_primitive(double z) {
    constexpr double pi = 3.14159265358979323846;
    return .5 * z * std::erfc(-z / std::sqrt(2.)) + std::exp(-.5 * z * z) / std::sqrt(2 * pi);
}

inline int run_probe(int argc, char **argv) try {
    if (argc != 5 && argc != 6) {
        std::cerr << "Usage: " << argv[0] << " BATCH PER_CELL LO_ARM HI_ARM [INPUT_DIR]\n";
        return 1;
    }
    int batch = std::stoi(argv[1]), per_cell = std::stoi(argv[2]);
    int loarm = std::stoi(argv[3]), hiarm = std::stoi(argv[4]);
    if (batch < 0 || per_cell < 1 || loarm < 0 || hiarm <= loarm || hiarm > 7)
        throw std::runtime_error("Invalid batch, sample size or arm range");
    Cone cone(argc == 6 ? cli_path(argc, argv, 5) : ".");
    for (int arm = loarm; arm < hiarm; ++arm) {
        for (int j = -1; j < 22; ++j) {
            uint64_t seed = 92143753 + (static_cast<uint64_t>(batch) + 1) * 104729 +
                            static_cast<uint64_t>(arm + 1) * 541007491 +
                            static_cast<uint64_t>(j + 2) * 190734863;
            Sampler run(cone, seed);
            std::array<double, 4> sums{};
            std::array<double, 4> squares{};
            int changes = 0;
            for (int i = 0; i < per_cell; ++i) {
                double v = arm == 0 ? .1 : arm == 1 ? .5 : arm == 2 ? .9 : (arm - 3 + run.gen.uniform()) / 4;
                double mu, jac;
                if (j < 0) {
                    mu = .1 * run.gen.uniform();
                    jac = .1;
                } else {
                    mu = std::pow(10., -1. + .5 * (j + run.gen.uniform()));
                    jac = .5 * std::log(10.) * mu;
                }
                double m = cone.mean(mu, v);
                double y = run.gen.uniform(), r = y / (1. + m * (1. - y));
                int diff = run.correction(mu, v, r);
                if (!diff)
                    continue;
                ++changes;
                double base = jac * diff * sq(1. + m * r) / (1. + m);
                double t = std::max(-1., std::log10(mu));
                double a = base * std::log(10.) * (10. - t);
                double b = base * std::log(10.) * (gaussian_primitive(7. - t) - gaussian_primitive(-3.));
                std::array<double, 4> vals = {a, r > .1 ? a : 0., b, r > .1 ? b : 0.};
                for (std::size_t c = 0; c < vals.size(); ++c) {
                    sums[c] += vals[c];
                    squares[c] += vals[c] * vals[c];
                }
            }
            std::cout << std::setprecision(15) << batch << " " << arm << " " << j << " " << per_cell << " "
                      << changes;
            for (double z : sums)
                std::cout << " " << z;
            for (double z : squares)
                std::cout << " " << z;
            std::cout << "\n";
        }
    }
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 2;
}
} // namespace sia
