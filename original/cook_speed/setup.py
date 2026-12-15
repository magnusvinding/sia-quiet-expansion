"""Prepare grids and parameters for fresh Cook simulations."""

from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_simpson, simpson
from scipy.interpolate import PchipInterpolator
from scipy.special import roots_legendre

ROOT = Path(__file__).resolve().parent


def main():
    from rates import load_rate

    t, a, u, h, R, m, F, S, tau = load_rate()
    B = tau / 0.5**3
    G = cumulative_simpson(h, x=t, initial=0)
    G /= G[-1]
    speed_grid = np.unique(np.r_[0.00625, 0.0125, 0.01875, np.arange(1, 41) / 40])
    np.savetxt(ROOT / "speeds.txt", speed_grid, fmt="%.8f")
    # Dense quadrature for E[K] and the binomial mean conditional on candidate count.
    z, w = roots_legendre(512)
    tg = t[0] + (t[-1] - t[0]) * (z + 1) / 2
    wt = w * (t[-1] - t[0]) / 2 * PchipInterpolator(t, m)(tg) / S
    bb = PchipInterpolator(t, B)(tg)
    wt /= wt.sum()
    np.savez_compressed(ROOT / "geometry.npz", w=wt, B=bb, mu_per_A=S, t0=t[-1])

    # The speed-independent inverse quantile table comes from Cook-gradual-replication.zip.
    def job(v, y, nper, seed):
        mu = 10**y
        exposure = B * v**3
        surv = m * np.exp(-mu * exposure)
        K = mu * simpson(surv, x=t) / S
        median = np.searchsorted(np.cumsum(surv), np.sum(surv) / 2)
        cell = np.cbrt(4 * np.pi / 3 * R[median] ** 3 / max(1.0, K))
        split, stop = np.interp([2 / mu, 75 / mu], exposure, t)
        return [
            v,
            y,
            mu,
            K,
            cell,
            np.interp(split, t, F),
            v * np.interp(split, t, u),
            np.interp(split, t, G),
            v * np.interp(stop, t, u),
            nper,
            seed,
        ]

    jobs = []
    for vi, v in enumerate(speed_grid):
        for yi, y in enumerate(np.arange(2.0, 10.001, 0.25)):
            ek = 10**y * np.dot(wt, np.exp(-(10**y) * v**3 * bb))
            if ek > 15000:
                break
            n = (
                2500
                if ek < 120
                else 1400
                if ek < 250
                else 500
                if ek < 650
                else 160
                if ek < 1600
                else 48
                if ek < 4000
                else 20
            )
            jobs.append(job(v, y, n, 378192421 + vi * 200003 + yi * 1613))
    # Extend each speed's fitted range with a resolved high-count anchor. Add
    # denser high-emergence coverage at the three reported fixed speeds.
    for vi, v in enumerate(speed_grid):
        possible = np.arange(4.5, 10.001, 0.25)
        means = np.array([10**y * np.dot(wt, np.exp(-(10**y) * v**3 * bb)) for y in possible])
        anchor = possible[np.argmin(abs(np.log(means / 40000)))]
        levels = {anchor}
        if v == 0.1:
            levels.update([5.5, 6.5, 7.5])
        if v == 0.5:
            levels.update([7.5, 8.5, 9.5, 10.0])
        if v == 0.9:
            levels.update([8.5, 9.5, 10.0])
        if v == 1.0:
            levels.update([8.5, 9.5])
        prior_levels = {r[1] for r in jobs if r[0] == v}
        for yi, y in enumerate(sorted(levels - prior_levels)):
            count = 10 if y <= 8.5 else 6
            jobs.append(job(v, y, count, 100089397 + vi * 132833 + yi * 53239))
    main_count = len(jobs)
    # Independent high-count checks, also including points up to the top prior limit.
    for i, (v, y, n) in enumerate(
        [
            (0.1, 4.5, 48),
            (0.1, 5.25, 24),
            (0.1, 6.0, 12),
            (0.1, 7.0, 4),
            (0.1, 8.0, 2),
            (0.25, 7.0, 16),
            (0.5, 7.0, 20),
            (0.5, 8.0, 12),
            (0.75, 8.5, 12),
            (0.9, 7.5, 32),
            (0.9, 9.0, 12),
            (0.9, 10.0, 6),
            (1.0, 10.0, 6),
        ]
    ):
        jobs.append(job(v, y, n, 63221023 + i * 45233))
    np.savetxt(
        ROOT / "jobs.txt",
        [[i, *row] for i, row in enumerate(jobs)],
        fmt=["%d"] + ["%.17g"] * 9 + ["%d", "%d"],
    )
    (ROOT / "main_count.txt").write_text(str(main_count) + "\n", encoding="utf-8")
    print(
        "main jobs",
        main_count,
        "check jobs",
        len(jobs) - main_count,
        "direct histories",
        sum(4 * row[-2] for row in jobs),
        "speed nodes",
        len(speed_grid),
    )


if __name__ == "__main__":
    main()
