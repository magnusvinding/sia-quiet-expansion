#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
/* would-be launches sorted by time; one is an actual launch unless an earlier actual launch has already
 * reached its site */
int simulate(int n, const double *x, const double *y, const double *e, const float *u, double thr, double v,
             double half, double g, unsigned char *act) {
    if (!(g > 0) || !isfinite(g) || !(v > 0 && v <= 1) || n < 0 || !isfinite(thr) ||
        (n > 0 && (!x || !y || !e || !u || !act)))
        return -1;
    const double cells = ceil(2 * half / g);
    if (!(cells >= 1 && cells < INT_MAX))
        return -1;
    const int G = (int)cells;
    if ((size_t)G > SIZE_MAX / G / sizeof(int) || (size_t)n > SIZE_MAX / sizeof(int))
        return -1;
    int cnt = 0;
    int *head = malloc(sizeof(int) * G * G), *next = malloc(sizeof(int) * n);
    if (!head || (n > 0 && !next)) {
        free(head);
        free(next);
        return -1;
    }
    for (size_t i = 0; i < (size_t)G * G; i++)
        head[i] = -1;
    double earliest = 0.0, previous = 0.0;
    for (int i = 0; i < n; i++) {
        act[i] = 0;
        if (!isfinite(u[i])) {
            free(head);
            free(next);
            return -1;
        }
        if (u[i] >= thr)
            continue;
        if (!isfinite(x[i]) || !isfinite(y[i]) || !isfinite(e[i]) || (cnt && e[i] < previous)) {
            free(head);
            free(next);
            return -1;
        }
        int gx = (int)fmin(G - 1, fmax(0., (x[i] + half) / g));
        int gy = (int)fmin(G - 1, fmax(0., (y[i] + half) / g));
        if (!cnt)
            earliest = e[i];
        previous = e[i];
        const double radius = fmin(G, ceil(v * (e[i] - earliest) / g));
        const int ax = (int)fmax(0., gx - radius), bx = (int)fmin(G - 1, gx + radius);
        const int ay = (int)fmax(0., gy - radius), by = (int)fmin(G - 1, gy + radius);
        int blocked = 0;
        for (int a = ax; a <= bx && !blocked; a++) {
            for (int b = ay; b <= by && !blocked; b++) {
                for (int j = head[(size_t)a * G + b]; j >= 0; j = next[j]) {
                    double dx = x[i] - x[j], dy = y[i] - y[j];
                    if (e[j] + sqrt(dx * dx + dy * dy) / v <= e[i]) {
                        blocked = 1;
                        break;
                    }
                }
            }
        }
        if (!blocked) {
            act[i] = 1;
            next[i] = head[(size_t)gx * G + gy];
            head[(size_t)gx * G + gy] = i;
            cnt++;
        }
    }
    free(head);
    free(next);
    return cnt;
}
/* arrival time of the first and second territory at every pixel of a window, and the first one's index */
int raster(int nl, const double *x, const double *y, const double *e, double v, double emax, double x0,
            double y0, double pix, int n, float *t1, float *t2, int *own) {
    if (!t1 || !t2 || !own || (nl > 0 && (!x || !y || !e)) || nl < 0 || !(v > 0 && v <= 1) || !(pix > 0) || !isfinite(pix) || !isfinite(emax) ||
        !isfinite(x0) || !isfinite(y0) || n <= 0 || (size_t)n > SIZE_MAX / n / sizeof(*t1) ||
        (size_t)n > SIZE_MAX / n / sizeof(*own))
        return -1;
    for (size_t i = 0; i < (size_t)n * n; i++) {
        t1[i] = 1e30f;
        t2[i] = 1e30f;
        own[i] = -1;
    }
    for (int l = 0; l < nl; l++) {
        if (!isfinite(x[l]) || !isfinite(y[l]) || !isfinite(e[l]))
            return -1;
        double R = v * (emax - e[l]);
        if (R <= 0)
            continue;
        int c0 = (int)fmin(n, fmax(0., floor((x[l] - R - x0) / pix)));
        int c1 = (int)fmin(n - 1, fmax(-1., ceil((x[l] + R - x0) / pix)));
        int r0 = (int)fmin(n, fmax(0., floor((y0 - y[l] - R) / pix)));
        int r1 = (int)fmin(n - 1, fmax(-1., ceil((y0 - y[l] + R) / pix)));
        for (int r = r0; r <= r1; r++) {
            double yy = y0 - (r + 0.5) * pix - y[l];
            size_t o = (size_t)r * n;
            for (int c = c0; c <= c1; c++) {
                double xx = x0 + (c + 0.5) * pix - x[l];
                float a = (float)(e[l] + sqrt(xx * xx + yy * yy) / v);
                if (a < t1[o + c]) {
                    t2[o + c] = t1[o + c];
                    t1[o + c] = a;
                    own[o + c] = l;
                } else if (a < t2[o + c])
                    t2[o + c] = a;
            }
        }
    }
    return 0;
}
