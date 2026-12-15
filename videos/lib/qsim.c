#include <math.h>
#include <stdlib.h>
/* would-be launches sorted by time; one is an actual launch unless an earlier actual launch has already
 * reached its site */
int simulate(int n, const double *x, const double *y, const double *e, const float *u, double thr, double v,
             double half, double g, unsigned char *act) {
    int G = (int)ceil(2 * half / g), cnt = 0;
    int *head = malloc(sizeof(int) * G * G), *next = malloc(sizeof(int) * n);
    if (!head || (n > 0 && !next)) {
        free(head);
        free(next);
        return -1;
    }
    for (int i = 0; i < G * G; i++)
        head[i] = -1;
    for (int i = 0; i < n; i++) {
        act[i] = 0;
        if (u[i] >= thr)
            continue;
        int gx = (int)((x[i] + half) / g), gy = (int)((y[i] + half) / g), blocked = 0;
        if (gx < 0)
            gx = 0;
        if (gx >= G)
            gx = G - 1;
        if (gy < 0)
            gy = 0;
        if (gy >= G)
            gy = G - 1;
        for (int a = gx - 1; a <= gx + 1 && !blocked; a++) {
            if (a < 0 || a >= G)
                continue;
            for (int b = gy - 1; b <= gy + 1 && !blocked; b++) {
                if (b < 0 || b >= G)
                    continue;
                for (int j = head[a * G + b]; j >= 0; j = next[j]) {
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
            next[i] = head[gx * G + gy];
            head[gx * G + gy] = i;
            cnt++;
        }
    }
    free(head);
    free(next);
    return cnt;
}
/* arrival time of the first and second territory at every pixel of a window, and the first one's index */
void raster(int nl, const double *x, const double *y, const double *e, double v, double emax, double x0,
            double y0, double pix, int n, float *t1, float *t2, int *own) {
    for (long i = 0; i < (long)n * n; i++) {
        t1[i] = 1e30f;
        t2[i] = 1e30f;
        own[i] = -1;
    }
    for (int l = 0; l < nl; l++) {
        double R = v * (emax - e[l]);
        if (R <= 0)
            continue;
        int c0 = (int)floor((x[l] - R - x0) / pix), c1 = (int)ceil((x[l] + R - x0) / pix),
            r0 = (int)floor((y0 - y[l] - R) / pix), r1 = (int)ceil((y0 - y[l] + R) / pix);
        if (c0 < 0)
            c0 = 0;
        if (r0 < 0)
            r0 = 0;
        if (c1 > n - 1)
            c1 = n - 1;
        if (r1 > n - 1)
            r1 = n - 1;
        for (int r = r0; r <= r1; r++) {
            double yy = y0 - (r + 0.5) * pix - y[l];
            long o = (long)r * n;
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
}
