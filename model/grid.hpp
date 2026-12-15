#pragma once
// Chronological launch simulations for Cook, Olson and the full posterior.
#include "binary_table.hpp"
#include "cli_path.hpp"
#include "sample_output.hpp"
#include "sampling.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace sia {
struct Lookup {
    static constexpr int bins = 512, length = 71 * bins + 1;
    double R, smax, Gmax;
    double v;
    int nf;
    std::vector<double> tab;
    explicit Lookup(double speed = .5, const std::filesystem::path &file = "inverse.bin") : v(speed) {
        tab = read_binary(file);
        constexpr std::size_t offset = 4 + 4 * length;
        if (tab.size() < offset + 2 || tab.size() - offset > std::numeric_limits<int>::max() ||
            tab[3] != static_cast<double>(tab.size() - offset) ||
            !(tab[0] > 0 && tab[1] > 0 && tab[2] > 0 && v > 0 && v <= 1))
            throw std::runtime_error("Invalid inverse lookup in " + path_text(file));
        R = tab[0];
        smax = tab[1] * (2 * v);
        Gmax = tab[2];
        nf = static_cast<int>(tab.size() - offset);
    }
    double quantile(double x, int distribution) const {
        int side = x > .5;
        if (side)
            x = 1 - x;
        const double *b = tab.data() + 4 + (distribution * 2 + side) * length;
        if (x >= .5)
            return b[length - 1] * (2 * v);
        int e;
        double mant = std::frexp(std::max(x, 0x1p-72), &e) * 2.;
        double offset = (mant - 1.) * bins;
        int k = (int)offset;
        int i = (e - 1 + 72) * bins + k;
        return (b[i] + (offset - k) * (b[i + 1] - b[i])) * (2 * v);
    }
    double local_cdf(double s) const {
        const double *b = tab.data() + 4 + 4 * length;
        double f = std::clamp(s / smax, 0., 1.) * (nf - 1);
        int i = std::min((int)f, nf - 2);
        return b[i] + (f - i) * (b[i + 1] - b[i]);
    }
};

struct Event {
    double x, y, z, s;
};
inline bool covers(const Event &a, const Event &b) {
    double d = b.s - a.s;
    return d >= 0 && sq(a.x - b.x) + sq(a.y - b.y) + sq(a.z - b.z) <= sq(d);
}
inline Event sample_cone(Random &rng, const Lookup &table, double s) {
    double x, y, z, r2;
    do {
        x = 2 * rng.uniform() - 1;
        y = 2 * rng.uniform() - 1;
        z = 2 * rng.uniform() - 1;
        r2 = x * x + y * y + z * z;
    } while (r2 >= 1.);
    double radius = table.R - s / table.v;
    return {x * radius, y * radius, z * radius, s};
}
struct Parameters {
    int id;
    double lg, mu, mean, cut, cell, Fsplit, ssplit, Gsplit, sstop;
};
inline std::vector<Parameters> read_grid(const std::filesystem::path &inputs = ".") {
    std::ifstream in(inputs / "grid.txt"), splits(inputs / "split.txt");
    if (!in || !splits)
        throw std::runtime_error("Cannot open grid.txt or split.txt");
    std::vector<Parameters> rows;
    Parameters p{};
    while (in >> std::ws && !in.eof()) {
        if (!(in >> p.id >> p.lg >> p.mu >> p.mean >> p.cut >> p.cell))
            throw std::runtime_error("Incomplete row in grid.txt");
        if (p.id < 0 || static_cast<std::size_t>(p.id) != rows.size())
            throw std::runtime_error("Row IDs in grid.txt must start at zero and follow row order");
        if (!(std::isfinite(p.mu) && p.mu > 0 && std::isfinite(p.cell) && p.cell > 0))
            throw std::runtime_error("Expected positive finite mu and cell size in grid.txt");
        if (!(std::isfinite(p.lg) && std::abs(std::log10(p.mu) - p.lg) < 1e-12 &&
              (rows.empty() || p.lg > rows.back().lg)))
            throw std::runtime_error("Inconsistent or out-of-order abundance in grid.txt");
        if (!(splits >> p.Fsplit >> p.ssplit >> p.Gsplit >> p.sstop))
            throw std::runtime_error("Missing or incomplete row in split.txt");
        rows.push_back(p);
    }
    if (rows.empty() || in.bad() || !in.eof())
        throw std::runtime_error("Invalid grid.txt");
    splits >> std::ws;
    if (splits.bad() || !splits.eof())
        throw std::runtime_error("Unexpected trailing data in split.txt");
    return rows;
}
inline constexpr std::size_t no_event = std::numeric_limits<std::size_t>::max();

struct Cell {
    std::size_t best = no_event;
    double cover = 1e100;
};
struct Node {
    double first = 1e100;
    std::size_t head = no_event;
};
struct Accepted {
    Event e;
    std::size_t next;
};
struct Domain {
    int n, depth;
    double radius, width;
    std::vector<Cell> cells;
    std::vector<Node> tree;
    std::vector<Accepted> events;
    Domain(double r, double spacing) : radius(r) {
        if (!(r > 0 && r <= std::numeric_limits<double>::max() / 2 && spacing > 0 && std::isfinite(spacing)))
            throw std::invalid_argument("Invalid grid radius or spacing");
        // Clamp before dividing so even a subnormal spacing cannot overflow.
        const double ratio = spacing >= r ? 2. : (spacing <= r / 32 ? 64. : 2 * r / spacing);
        depth = static_cast<int>(std::round(std::log2(ratio)));
        n = 1 << depth;
        width = 2 * r / n;
        cells.resize(static_cast<std::size_t>(n * n * n));
        tree.resize(((std::size_t{1} << (3 * (depth + 1))) - 1) / 7);
    }
    void clear() {
        std::fill(cells.begin(), cells.end(), Cell{});
        std::fill(tree.begin(), tree.end(), Node{});
        events.clear();
    }
    std::size_t cellid(int i, int j, int k) const { return static_cast<std::size_t>((k * n + j) * n + i); }
    int index(double x) const {
        if (!std::isfinite(x))
            throw std::invalid_argument("Non-finite grid coordinate");
        return static_cast<int>(std::clamp((x + radius) / width, 0., static_cast<double>(n - 1)));
    }
    bool search(std::size_t node, int level, double cx, double cy, double cz, double half,
                const Event &p) const {
        const Node &nd = tree[node];
        double delta = p.s - nd.first;
        if (delta < 0.)
            return false;
        double ax = p.x - cx, ay = p.y - cy, az = p.z - cz;
        if (sq(std::max(0., std::abs(ax) - half)) + sq(std::max(0., std::abs(ay) - half)) +
                sq(std::max(0., std::abs(az) - half)) >
            delta * delta)
            return false;
        if (!level) {
            for (auto j = nd.head; j != no_event; j = events[j].next)
                if (covers(events[j].e, p))
                    return true;
            return false;
        }
        const int near_octant = (ax > 0) + 2 * (ay > 0) + 4 * (az > 0);
        double h = .5 * half;
        constexpr int order[8] = {0, 1, 2, 4, 3, 5, 6, 7};
        for (int d : order) {
            int k = near_octant ^ d;
            if (search(node * 8 + 1 + static_cast<std::size_t>(k), level - 1, cx + ((k & 1) ? h : -h),
                       cy + ((k & 2) ? h : -h), cz + ((k & 4) ? h : -h), h, p))
                return true;
        }
        return false;
    }
    bool blocked(const Event &p) const {
        const Cell &c = cells[cellid(index(p.x), index(p.y), index(p.z))];
        if (p.s >= c.cover)
            return true;
        if (c.best != no_event && covers(events[c.best].e, p))
            return true;
        return search(0, depth, 0, 0, 0, radius, p);
    }
    void add(const Event &e) {
        int i = index(e.x), j = index(e.y), k = index(e.z);
        std::size_t node = 0;
        tree[node].first = std::min(tree[node].first, e.s);
        for (int b = depth - 1; b >= 0; --b) {
            int o = ((i >> b) & 1) + 2 * ((j >> b) & 1) + 4 * ((k >> b) & 1);
            node = node * 8 + 1 + static_cast<std::size_t>(o);
            tree[node].first = std::min(tree[node].first, e.s);
        }
        const auto idx = events.size();
        events.push_back({e, tree[node].head});
        tree[node].head = idx;
        for (int z = std::max(0, k - 1); z <= std::min(n - 1, k + 1); z++) {
            double dz = sq(std::abs((z + .5) * width - radius - e.z) + width * .5);
            for (int y = std::max(0, j - 1); y <= std::min(n - 1, j + 1); y++) {
                double dy = dz + sq(std::abs((y + .5) * width - radius - e.y) + width * .5);
                for (int x = std::max(0, i - 1); x <= std::min(n - 1, i + 1); x++) {
                    Cell &c = cells[cellid(x, y, z)];
                    double d2 = dy + sq(std::abs((x + .5) * width - radius - e.x) + width * .5);
                    if (sq(c.cover - e.s) > d2 && c.cover > e.s) {
                        c.cover = e.s + std::sqrt(d2);
                        c.best = idx;
                    }
                }
            }
        }
    }
};
// File format: K for a reached observer, -1-K otherwise. Check the only
// narrowing conversion and avoid overflowing at K == INT32_MAX.
inline std::int32_t encode_trial(std::size_t count, bool reached) {
    if (count > std::numeric_limits<std::int32_t>::max())
        throw std::overflow_error("Launch count exceeds the signed 32-bit sample format");
    const auto k = static_cast<std::int32_t>(count);
    return reached ? k : -1 - k;
}

inline std::int32_t brute_trial(const std::vector<Event> &ordered, const Lookup &t,
                                std::vector<Event> &accepted) {
    accepted.clear();
    bool J = false;
    for (const Event &e : ordered) {
        bool hit = false;
        for (auto &old : accepted)
            if (covers(old, e)) {
                hit = true;
                break;
            }
        if (!hit) {
            accepted.push_back(e);
            if (sq(e.x) + sq(e.y) + sq(e.z) <= sq(t.smax - e.s))
                J = true;
        }
    }
    return encode_trial(accepted.size(), J);
}
struct Simulation {
    const Lookup &t;
    Parameters p;
    Random rng;
    Domain domain;
    std::vector<Event> tmp, accepted;
    Simulation(const Lookup &src, Parameters par, uint64_t seed)
        : t(src), p(par), rng(seed), domain(t.R, p.cell) {}
    std::int32_t fixed(int n) {
        tmp.clear();
        for (int i = 0; i < n; i++)
            tmp.push_back(sample_cone(rng, t, t.quantile(rng.uniform(), 0)));
        std::sort(tmp.begin(), tmp.end(), [](auto &a, auto &b) { return a.s < b.s; });
        return brute_trial(tmp, t, accepted);
    }
    std::int32_t run() {
        if (p.mean < 150) {
            tmp.clear();
            for (double f = rng.exponential() / p.mu; f < 1.; f += rng.exponential() / p.mu)
                tmp.push_back(sample_cone(rng, t, t.quantile(f, 0)));
            return brute_trial(tmp, t, accepted);
        }
        domain.clear();
        tmp.clear();
        for (double f = rng.exponential() / p.mu; f < p.Fsplit; f += rng.exponential() / p.mu) {
            Event e = sample_cone(rng, t, t.quantile(f, 0));
            if (!domain.blocked(e))
                domain.add(e);
        }
        // Each remaining Cartesian cell may be skipped once its farthest corner
        // is inside one earlier expansion. The shrinking observation cone supplies
        // a second rigorous limit on the time interval that must be generated.
        double w = domain.width, r = t.R, half = w / 2;
        double step = 1. / (p.mu * t.Gmax * w * w * w);
        double rsplit = r - p.ssplit / t.v;
        int lo = domain.index(-rsplit), hi = domain.index(rsplit);
        for (int k = lo; k <= hi; k++) {
            double cz = (k + .5) * w - r, dz = sq(std::max(0., std::abs(cz) - half));
            for (int j = lo; j <= hi; j++) {
                double cy = (j + .5) * w - r, dy = dz + sq(std::max(0., std::abs(cy) - half));
                for (int i = lo; i <= hi; i++) {
                    double cx = (i + .5) * w - r;
                    double d2 = dy + sq(std::max(0., std::abs(cx) - half));
                    if (d2 >= rsplit * rsplit)
                        continue;
                    const Cell &c = domain.cells[domain.cellid(i, j, k)];
                    double stop = std::min({c.cover, p.sstop, (r - std::sqrt(d2)) * t.v});
                    if (stop <= p.ssplit)
                        continue;
                    double end = t.local_cdf(stop);
                    for (double g = p.Gsplit + step * rng.exponential(); g < end;
                         g += step * rng.exponential()) {
                        double s = t.quantile(g, 1);
                        Event e{cx + w * (rng.uniform() - .5), cy + w * (rng.uniform() - .5),
                                cz + w * (rng.uniform() - .5), s};
                        if (sq(e.x) + sq(e.y) + sq(e.z) > sq(r - s / t.v))
                            continue;
                        if (!domain.blocked(e))
                            tmp.push_back(e);
                    }
                }
            }
        }
        std::sort(tmp.begin(), tmp.end(), [](auto &a, auto &b) { return a.s < b.s; });
        for (const auto &e : tmp)
            if (!domain.blocked(e))
                domain.add(e);
        bool J = domain.blocked({0, 0, 0, t.smax});
        return encode_trial(domain.events.size(), J);
    }
};

// The fixed-speed production runs use the same simulator at v = 0.5.
inline int run_grid(int argc, char **argv, const std::string &file) {
    if ((argc != 6 && argc != 7) || (std::string(argv[1]) != "fixed" && std::string(argv[1]) != "grid")) {
        std::cerr << "Usage: simulate [grid|fixed] index trials seed output [INPUT_DIR]\n";
        return 1;
    }
    const std::filesystem::path inputs = argc == 7 ? cli_path(argc, argv, 6) : ".";
    const Lookup lookup(.5, inputs / file);
    const auto grid = read_grid(inputs);
    const int id = cli_integer<int>(argv[2]), tries = cli_integer<int>(argv[3]);
    const bool fixed = std::string(argv[1]) == "fixed";
    if (id < 0 || tries < 1 || (!fixed && static_cast<std::size_t>(id) >= grid.size()))
        throw std::runtime_error("Invalid grid index or trial count");
    const auto seed = cli_integer<std::uint64_t>(argv[4]);
    SampleOutput out(cli_path(argc, argv, 5));
    Simulation sim(lookup, grid[fixed ? 0 : static_cast<std::size_t>(id)], seed);
    for (int i = 0; i < tries; ++i)
        out.write(fixed ? sim.fixed(id) : sim.run());
    out.commit();
    return 0;
}
} // namespace sia
