
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
static inline uint64_t rotl(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}
static inline uint64_t nxt(uint64_t s[2]) {
    uint64_t s0 = s[0], s1 = s[1], r = s0 + s1;
    s1 ^= s0;
    s[0] = rotl(s0, 55) ^ s1 ^ (s1 << 14);
    s[1] = rotl(s1, 36);
    return r;
}
static inline double U(uint64_t s[2]) {
    return (nxt(s) >> 11) * (1.0 / 9007199254740992.0);
}
static void seedrng(uint64_t s[2], uint64_t x) {
    for (int i = 0; i < 2; i++) {
        x += 0x9E3779B97F4A7C15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        s[i] = z ^ (z >> 31);
    }
}
typedef struct {
    double u, x, y, z;
} P;
static int cmp(const void *a, const void *b) {
    double d = ((const P *)a)->u - ((const P *)b)->u;
    return (d > 0) - (d < 0);
}
int cone_mc(int dim, int nreal, const int *N, uint64_t seed, int ncdf, const double *uinv, double u0,
            double v, int *Kout) {
    if ((dim != 2 && dim != 3) || nreal < 0 || ncdf < 2 || !uinv || !isfinite(u0) ||
        !(v >= 0 && v <= 1) || (nreal > 0 && (!N || !Kout)))
        return -1;
    for (int i = 0; i < ncdf; ++i)
        if (!isfinite(uinv[i]) || uinv[i] > u0 || (i > 0 && uinv[i] < uinv[i - 1]))
            return -1;
    uint64_t state[2];
    seedrng(state, seed);
    int maxN = 0;
    for (int r = 0; r < nreal; r++) {
        if (N[r] < 0)
            return -1;
        if (N[r] > maxN)
            maxN = N[r];
    }
    if ((size_t)maxN + 1 > SIZE_MAX / sizeof(P))
        return -1;
    P *p = malloc(sizeof(P) * ((size_t)maxN + 1));
    P *L = malloc(sizeof(P) * ((size_t)maxN + 1));
    if (!p || !L) {
        free(p);
        free(L);
        return -1;
    }
    double v2 = v * v;
    for (int r = 0; r < nreal; r++) {
        int n = N[r];
        for (int i = 0; i < n; i++) {
            double f = U(state) * (ncdf - 1);
            int k = (int)f;
            if (k >= ncdf - 1)
                k = ncdf - 2;
            double w = f - k;
            double u = uinv[k] * (1 - w) + uinv[k + 1] * w;
            double R = u0 - u;
            double x, y, z = 0;
            if (dim == 3) {
                do {
                    x = 2 * U(state) - 1;
                    y = 2 * U(state) - 1;
                    z = 2 * U(state) - 1;
                } while (x * x + y * y + z * z > 1.0);
            } else {
                do {
                    x = 2 * U(state) - 1;
                    y = 2 * U(state) - 1;
                } while (x * x + y * y > 1.0);
            }
            p[i].u = u;
            p[i].x = x * R;
            p[i].y = y * R;
            p[i].z = z * R;
        }
        qsort(p, n, sizeof(P), cmp);
        int K = 0;
        for (int i = 0; i < n; i++) {
            int blocked = 0;
            double ui = p[i].u, xi = p[i].x, yi = p[i].y, zi = p[i].z;
            for (int j = 0; j < K; j++) {
                double du = ui - L[j].u, dx = xi - L[j].x, dy = yi - L[j].y, dz = zi - L[j].z;
                if (dx * dx + dy * dy + dz * dz <= v2 * du * du) {
                    blocked = 1;
                    break;
                }
            }
            if (!blocked)
                L[K++] = p[i];
        }
        Kout[r] = K;
    }
    free(p);
    free(L);
    return 0;
}
