// Computational companion to original/decision_dates/outside_histograms.cpp.
// Uniform v only, using the very same conditional draws for all dates.
#include "../../../model/sample_output.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include <omp.h>
using namespace std;
constexpr int D = 199, S = 3 * D, L = 64001;
struct Radius {
    double vals[D];
};
struct Limits {
    double lo, hi;
};
static vector<Radius> tables[3];
static vector<Limits> bounds[3];

struct Event {
    double x, y, z, rad, g, f;
    int row, next;
};
inline double radius(const Event &p, int s, int l) {
    auto &r = tables[s][p.row];
    return r.vals[l] + p.f * (tables[s][p.row + 1].vals[l] - r.vals[l]);
}
struct Flags {
    unsigned char covered[D];
};
struct Workspace {
    vector<double> times;
    vector<Event> ev;
    vector<int> heads;
    vector<Flags> masks;
    vector<int> states[3];
    Workspace(int n) : times(n), ev(n), masks(3 * n) {
        for (auto &a : states)
            a.resize(n);
    }
    int active;
    void consider(const Event &a, int j, double v2) {
        const Event &b = ev[j];
        if (b.rad <= a.rad)
            return;
        // At ratio t=R_late/R_early, coverage is g_a-2*dot*t+g_b*t^2 <= 0.
        const double dot = a.x * b.x + a.y * b.y + a.z * b.z - v2;
        if (dot <= 0)
            return;
        double disc = dot * dot - a.g * b.g;
        if (disc < 0)
            return;
        const double q = dot + sqrt(disc), lo = a.g / q, hi = q / b.g;
        if (lo > 1.)
            return;
        for (int s = 0; s < 3; ++s) {
            int &state = states[s][j];
            if (state == -2)
                continue;
            const auto m = bounds[s][a.row], p = bounds[s][b.row];
            if (lo * m.lo > p.hi || hi * m.hi < p.lo)
                continue;
            if (lo * m.hi < p.lo && hi * m.lo > p.hi) {
                state = -2;
                continue;
            }
            if (state == -1) {
                state = active++;
                memset(&masks[state], 0, sizeof(Flags));
            }
            auto *mask = masks[state].covered;
            const auto &ta = tables[s][a.row], &tb = tables[s][b.row];
            const auto &na = tables[s][a.row + 1], &nb = tables[s][b.row + 1];
#pragma omp simd
            for (int l = 0; l < D; ++l) {
                double r = ta.vals[l] + a.f * (na.vals[l] - ta.vals[l]);
                double u = tb.vals[l] + b.f * (nb.vals[l] - tb.vals[l]);
                mask[l] |= (lo * r <= u) & (u <= hi * r);
            }
        }
    }
    int brute(int s, int l, double v) {
        int n = ev.size(), k = 0;
        for (int j = 0; j < n; ++j) {
            const Event &b = ev[j];
            double rb = radius(b, s, l);
            bool covered = false;
            for (int i = 0; i < j; ++i) {
                const Event &a = ev[i];
                double ra = radius(a, s, l);
                double x = ra * a.x - rb * b.x, y = ra * a.y - rb * b.y, z = ra * a.z - rb * b.z;
                double reach = v * (ra - rb);
                if (x * x + y * y + z * z <= reach * reach) {
                    covered = true;
                    break;
                }
            }
            k += !covered;
        }
        return k;
    }
    void counts(double v, int *out) {
        int n = ev.size();
        double v2 = v * v;
        active = 0;
        for (auto &t : states)
            fill(t.begin(), t.end(), -1);
        // All predecessors can be considered, even if they were blocked: with
        // equal speeds reachability is transitive by the triangle inequality.
        if (n <= 150) {
            for (int i = 0; i + 1 < n; ++i)
                for (int j = i + 1; j < n; ++j)
                    consider(ev[i], j, v2);
        } else {
            // A predecessor of radial fraction r>v can cover only directions
            // at angular distance <= asin(v/r) - asin(v). Grid in direction cosines.
            int cells = ceil(2 * cbrt(n));
            heads.assign(cells * cells * cells, -1);
            auto cv = [&](double x) { return min(cells - 1, max(0, int((x + 1.) * (cells * .5)))); };
            double cv0 = sqrt(1 - v2);
            for (int i = n - 1; i >= 0; --i) {
                Event &e = ev[i];
                double w = v / e.rad;
                double r = sqrt(max(0., 2 * (1. - sqrt(max(0., 1 - w * w)) * cv0 - w * v))) + 1e-8;
                double x = e.x / e.rad, y = e.y / e.rad, z = e.z / e.rad;
                int x0 = cv(x - r), x1 = cv(x + r), y0 = cv(y - r), y1 = cv(y + r), z0 = cv(z - r),
                    z1 = cv(z + r);
                for (int p = x0; p <= x1; ++p)
                    for (int q = y0; q <= y1; ++q)
                        for (int t = z0; t <= z1; ++t) {
                            for (int j = heads[(p * cells + q) * cells + t]; j >= 0; j = ev[j].next)
                                consider(e, j, v2);
                        }
                int &id = heads[(cv(x) * cells + cv(y)) * cells + cv(z)];
                e.next = id;
                id = i;
            }
        }
        for (int s = 0; s < 3; ++s) {
            int base = n;
            int *k = out + s * D;
            fill(k, k + D, 0);
            for (int x : states[s]) {
                if (x == -2) {
                    --base;
                    continue;
                }
                if (x < 0)
                    continue;
                const auto *flags = masks[x].covered;
#pragma omp simd
                for (int l = 0; l < D; ++l)
                    k[l] -= flags[l];
            }
#pragma omp simd
            for (int l = 0; l < D; ++l)
                k[l] += base;
        }
    }
};
struct Task {
    int n, reps, batch;
    uint64_t seed;
};
// The binary records carry no count labels. Check the schedule before starting
// the simulation so a partial job list cannot replace the previous batch file.
static vector<pair<int, int>> read_schedule(const filesystem::path &path) {
    ifstream input(path);
    if (!input)
        throw runtime_error("Cannot open count schedule " + sia::path_text(path));
    vector<pair<int, int>> jobs;
    string line;
    int previous = 1;
    while (getline(input, line)) {
        istringstream row(line);
        int n, repeats;
        string extra;
        if (!(row >> n) || !isspace(row.peek()) || !(row >> repeats) || row >> extra ||
            n <= previous || repeats <= 0)
            throw runtime_error("Invalid count schedule in " + sia::path_text(path));
        previous = n;
        jobs.emplace_back(n, repeats);
    }
    // Match inputs/histograms.py even if the file ends partway through the final repeat count.
    constexpr size_t active = 49;
    if (input.bad() || jobs.size() != 55 || jobs.front().first != 2 || jobs.back() != make_pair(65536, 24) ||
        jobs[active - 1].first != 11882)
        throw runtime_error("Expected the full 55-job schedule in " + sia::path_text(path));
    // The analytic tail takes over at 9,600. PCHIP needs one further slope.
    jobs.resize(active);
    return jobs;
}

int main(int argc, char **argv) try {
    if (argc != 4)
        return 1;
    const int batchlimit = sia::cli_integer<int>(argv[3]);
    if (batchlimit < 1 || batchlimit > 12)
        throw invalid_argument("Expected a batch count between 1 and 12");
    const auto source = sia::cli_path(argc, argv, 1);
    const auto target = sia::cli_path(argc, argv, 2);
    const auto schedule = read_schedule(source);
    if (filesystem::exists(target) && filesystem::equivalent(source, target))
        throw invalid_argument("The schedule and output must be separate files");
    double start = omp_get_wtime();
    const string sh[] = {"hanson", "olson", "cook"};
    for (int s = 0; s < 3; ++s) {
        ifstream in("cache/" + sh[s] + ".bin", ios::binary);
        tables[s].resize(L);
        bounds[s].resize(L);
        if (!in.read((char *)tables[s].data(), L * sizeof(Radius)) || in.peek() != EOF)
            return 2;
        for (int i = 0; i < L; ++i) {
            double a = 1e20, b = 0;
            for (int l = 0; l < D; ++l) {
                double d = tables[s][i].vals[l] / tables[s][32000].vals[l];
                if (!isfinite(d) || d <= 0)
                    return 2;
                a = min(a, d);
                b = max(b, d);
            }
            bounds[s][i] = {a * .9999999999, b * 1.0000000001};
        }
        for (int i = 0; i < L - 1; ++i)
            bounds[s][i].lo = min(bounds[s][i].lo, bounds[s][i + 1].lo);
    }
    sia::SampleOutput out(target);
    uint64_t seeds[3] = {927731, 8104973, 29450291};
    double scales[3] = {1.5, 1.5, 2.};
    for (const auto &[n0, repeats] : schedule) {
        vector<Task> tasks;
        for (int b = 0; b < batchlimit; ++b)
            for (int s = 0; s < 3; ++s)
                tasks.push_back({n0, max(2, int(ceil(repeats * scales[s] / 12))), b, seeds[s]});
        vector<double> ans(tasks.size() * 2 * S);
#pragma omp parallel for schedule(dynamic, 1)
        for (int u = 0; u < int(tasks.size()); ++u) {
            auto [n, count, batch, seed] = tasks[u];
            mt19937_64 rng(seed + 0x9e3779b97f4a7c15ULL * (static_cast<uint64_t>(n) * 4099 + batch + 1));
            uniform_real_distribution<double> uniform(0, 1);
            exponential_distribution<double> exponential(1);
            gamma_distribution<double> g1(1.0 / 3), g2(n + 1);
            Workspace w(n);
            int k[S];
            vector<double> all(n + 1), low(n + 1);
            for (int j = 1; j <= n; ++j) {
                all[j] = (n - j) / double(j + 1);
                low[j] = (n + 1.) / (j + 1) * pow(.9, j + 1) - pow(.9, n + 1);
            }
            double *total = ans.data() + u * 2 * S;
            for (int rep = 0; rep < count; ++rep) {
                double a = g1(rng), b = g2(rng), vv = a / (a + b), v = cbrt(vv);
                double t = 0;
                for (int i = 0; i < n; ++i) {
                    t += exponential(rng);
                    w.times[i] = t;
                }
                t += exponential(rng);
                for (int i = 0; i < n; ++i) {
                    double zt = w.times[i] / t;
                    double q = clamp((log(zt / (1 - zt)) + 32) * 1000, 0., 63999.999999999);
                    double r = cbrt(vv + (1 - vv) * uniform(rng)), z = 2 * uniform(rng) - 1,
                           phi = 6.283185307179586476925 * uniform(rng), rho = r * sqrt(max(0., 1 - z * z));
                    w.ev[i] = {rho * cos(phi), rho * sin(phi), r * z,  r,
                               r * r - v * v,  q - int(q),     int(q), -1};
                }
                w.counts(v, k);
                if (rep == 0 && u < 2 && n <= 1500) {
                    for (int s = 0; s < 3; ++s)
                        for (int l : {0, 20, 45, 91, 120, 160, 198}) {
                            if (w.brute(s, l, v) != k[s * D + l]) {
                                cerr << "brute force mismatch " << n << endl;
                                abort();
                            }
                        }
                }
                for (int j = 0; j < S; ++j) {
                    total[j] += all[k[j]];
                    total[S + j] += low[k[j]];
                }
            }
        }
        out.write_doubles(ans);
        cerr << n0 << " " << omp_get_wtime() - start << "s" << endl;
    }
    out.commit();
    return 0;
} catch (const exception &error) {
    cerr << error.what() << '\n';
    return 1;
}
