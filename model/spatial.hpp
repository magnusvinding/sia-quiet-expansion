#pragma once
#include "binary_stdio.hpp"
#include "probe.hpp"

// Joint empty-sky and first-arrival sampling for an arbitrary emergence shape.
namespace sia {
struct Origin {
    Point point;
    double arrival;
};

inline double exposure_inverse(const Cone &cone, double value) {
    if (value <= 0.)
        return 0.;
    int lo = 0, hi = cone.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (cone.I[4 * mid + 3] < value)
            lo = mid;
        else
            hi = mid;
    }
    const double a = cone.I[4 * lo + 3], b = cone.I[4 * hi + 3];
    // A positive target in range gives a < value <= b, even on a plateau.
    // Reject invalid data rather than assigning a fictitious interval width.
    if (!(b > a))
        throw std::runtime_error("Invalid exposure interval in cosmology.bin");
    return (lo + std::clamp((value - a) / (b - a), 0., 1.)) / cone.scale;
}

// First arrival has hazard proportional to the backward-cone four-volume.
// At fixed arrival its source-time density is proportional to h*a*(T-b)^2.
inline Origin first_origin(const Cone &cone, double exposure) {
    const double arrival = exposure_inverse(cone, exposure);
    return {{0., 0., 0., 0.}, arrival};
}
inline double partial2(const Cone &cone, int i, double tip) {
    const double d = tip - i / cone.scale;
    const double *g = cone.I + 4 * i;
    return g[2] + d * (2 * g[1] + d * g[0]);
}
inline void draw_birth(const Cone &cone, double speed, double quantile, Origin &out) {
    const double tip = out.arrival;
    const int last = std::min(int(tip * cone.scale), cone.n - 1);
    const double frac = tip * cone.scale - last;
    const double top = cone.I[4 * last + 2] * (1 - frac) + frac * cone.I[4 * last + 6];
    const double target = quantile * top;
    int lo = 0, hi = last + 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (partial2(cone, mid, tip) < target)
            lo = mid;
        else
            hi = mid;
    }
    const double tlo = lo / cone.scale, thi = std::min(hi / cone.scale, tip);
    const double a = partial2(cone, lo, tip);
    const double b = hi > last ? top : partial2(cone, hi, tip);
    const double birth = tlo + (thi - tlo) * std::clamp((target - a) / std::max(b - a, 1.e-300), 0., 1.);
    out.point = {speed * (tip - birth), 0., 0., birth};
}

// Conditional on the observer's revealed empty backward cone plus, for an
// inside observer, its first source on the boundary. The paired independent
// process has the analytically known likelihood used below as a control.
struct ConditionalProbe {
    const Cone &cone;
    Random gen;
    std::vector<Reveal> known;
    explicit ConditionalProbe(const Cone &c, uint64_t seed) : cone(c), gen(seed) { known.reserve(64); }
    int correction(double loud, double quiet, double v, const Origin &origin, bool outside) {
        if (loud <= 0. || quiet <= 0.)
            return 0;
        const Point observer = {0., 0., 0., origin.arrival};
        bool actual = true, independent = true;
        known.clear();
        for (double f = gen.exponential() / loud; f < 1.; f += gen.exponential() / loud) {
            const double time = cone.global_time(f), lambda = quiet * cone.exposure(time);
            if (lambda > 65.)
                break;
            double draw = gen.exponential();
            independent = independent && draw <= lambda;
            if (actual) {
                Point tip = sphere(gen, {0., 0., 0., 0.}, cone.R - time, time);
                if (outside) {
                    // Conditional on no candidate of either type being able to
                    // reach the observer, the remainder occupy a spherical shell.
                    const double d = std::sqrt(sq(tip.x) + sq(tip.y) + sq(tip.z));
                    if (d > 0.) {
                        const double rf = d / (cone.R - time), v3 = v * v * v;
                        const double fcor = std::cbrt(v3 + (1 - v3) * rf * rf * rf) / rf;
                        tip.x *= fcor;
                        tip.y *= fcor;
                        tip.z *= fcor;
                    }
                }
                bool hit = !outside && in_cone(origin.point, tip, v);
                if (!hit)
                    for (const auto &old : known)
                        if (in_cone(old.point, tip, v)) {
                            hit = true;
                            break;
                        }
                if (!hit && !in_cone(tip, observer, v)) {
                    for (; draw <= lambda; draw += gen.exponential()) {
                        const double qt = cone.local_time(time, draw / quiet);
                        const Point p = sphere(gen, tip, v * (time - qt), qt);
                        if (in_cone(p, observer, v))
                            continue;
                        bool seen = false;
                        for (const auto &old : known)
                            if (qt <= old.stop && in_cone(p, old.tip, v)) {
                                seen = true;
                                break;
                            }
                        if (!seen) {
                            known.push_back({tip, qt, p});
                            hit = true;
                            break;
                        }
                    }
                }
                actual = hit;
            }
            if (!actual && !independent)
                break;
        }
        return int(actual) - int(independent);
    }
};

inline int run_spatial(uint64_t seed, bool fixed, double log_span, double linear_jacobian,
                       const std::filesystem::path &directory = ".") {
    prepare_binary_stdio();
    Cone cone(directory);
    Sampler plain(cone, seed);
    ConditionalProbe inner(cone, seed + 111391), outer(cone, seed + 529043);
    std::array<double, 7> inputs;
    while (std::cin.read(reinterpret_cast<char *>(inputs.data()), sizeof(inputs))) {
        // All seven Sobol coordinates are in the unit interval, even when a
        // mode uses only a subset. Explicit endpoints are valid for probes.
        for (const double u : inputs)
            if (!(u >= 0. && u <= 1.))
                throw std::invalid_argument("Spatial sampler needs finite coordinates in [0, 1]");
        const double y = log_span * inputs[0] - 2.;
        const double mu = y < -1. ? .1 * (y + 2) : std::pow(10., y);
        const double jac = y < -1. ? linear_jacobian : log_span * std::log(10.) * mu;
        const double v = fixed ? 0.5 : inputs[1], v3 = v * v * v, z = mu * v3;
        const double m = z == 0. ? mu : cone.mean(mu, v);
        const double r = inputs[2] / (1. + m * (1. - inputs[2])), q = 1. - r;
        const double w = jac * sq(1. + m * r) / (1. + m);
        const double quiet = q * z;
        const double ref = std::exp(-r * (quiet == 0. ? mu : cone.mean(mu, v * std::cbrt(q))));
        const double uniform = ref + plain.correction(mu, v, r);
        if (fixed) {
            const std::array<double, 3> data = {mu, w * uniform, r};
            std::cout.write(reinterpret_cast<const char *>(data.data()), sizeof(data));
            continue;
        }
        // At zero quiet exposure (mu, v or q is zero), every observer
        // with empty skies is outside. There is no first arrival to draw.
        Origin host{};
        double host_est = 0., outside = uniform;
        if (quiet > 0.) {
            const double claim = -std::expm1(-quiet);
            const double exposure = inputs[3] == 1. ? 1. : -std::log1p(-claim * inputs[3]) / quiet;
            host = first_origin(cone, exposure);
            draw_birth(cone, v, inputs[4], host);
            host_est = claim * (ref + inner.correction(r * mu, quiet, v, host, false));
            outside = 0.;
            if (z < 65) {
                Origin empty = {{0., 0., 0., 0.}, cone.R};
                const double shell = r * mu * (1. - v3);
                const double ref_shell = std::exp(-r * (1. - v3) * cone.mean(mu, v * std::cbrt(q)));
                outside = std::exp(-z) * (ref_shell + outer.correction(shell, quiet, v, empty, true));
            }
        }
        const std::array<double, 11> data = {
            mu,           v, inputs[5], w * uniform, w * outside, w * host_est, host.point.t, host.arrival,
            host.point.x, r, w * ref};
        std::cout.write(reinterpret_cast<const char *>(data.data()), sizeof(data));
    }
    check_binary_stdio();
    return 0;
}
} // namespace sia
