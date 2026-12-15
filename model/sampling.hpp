#pragma once
#include <cmath>
#include <cstdint>

namespace sia {
inline constexpr double pi = 3.14159265358979323846;

// Both samplers use the same SplitMix64 initialization and xoroshiro128+
// stream. The half-step offset keeps uniform variates in the open interval.
struct Random {
    uint64_t x, y;
    static uint64_t mix(uint64_t &z) {
        uint64_t w = (z += 0x9e3779b97f4a7c15ULL);
        w = (w ^ (w >> 30)) * 0xbf58476d1ce4e5b9ULL;
        w = (w ^ (w >> 27)) * 0x94d049bb133111ebULL;
        return w ^ (w >> 31);
    }
    explicit Random(uint64_t seed) : x(mix(seed)), y(mix(seed)) {}
    double uniform() {
        uint64_t a = x, b = y, out = a + b;
        b ^= a;
        x = ((a << 24) | (a >> 40)) ^ b ^ (b << 16);
        y = (b << 37) | (b >> 27);
        return (static_cast<double>(out >> 12) + 0.5) * 0x1p-52;
    }
    double exponential() { return -std::log(uniform()); }
};

inline double sq(double x) {
    return x * x;
}
} // namespace sia
