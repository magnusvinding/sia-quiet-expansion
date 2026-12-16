"""Build the three replay archives from the geometry and raw simulation sums."""

import json
from concurrent.futures import ProcessPoolExecutor

from cones import CACHE, HERE, dates
from replay import SHAPES, fit_corrections, integrate, schedule
from weights import coefficients
import numpy as np


def quadrature(record):
    """Store the integrals of the four polynomial terms in each count interval."""
    n, w = coefficients(record["cone_ratio_to_today"])
    counts, _ = schedule()
    z = np.log1p(np.r_[0, 1, counts])
    # Gradually replace the simulation by the analytic tail from 4,800 to 9,600.
    alpha = np.clip(np.log2(np.maximum(1, n / 4800)), 0, 1)
    use = n < 9600
    x = np.log1p(n[use])
    idx = np.searchsorted(z, x, side="right") - 1
    dx = x - z[idx]
    wt = w[use] * (1 - alpha[use, None])
    moments = np.empty((4, len(z) - 1, 2))
    for j in (3, 2, 1, 0):
        for i in range(2):
            moments[j, :, i] = np.bincount(idx, weights=wt[:, i], minlength=len(z) - 1)
        wt = wt * dx[:, None]
    full = w.T @ (1 + record["asymptotic_correction"] * alpha)
    low = w.T @ (0.9 ** (n + 1))
    baseline = np.column_stack((full, low))
    return moments, baseline, n[use], w[use] * (1 - alpha[use, None])


def prepare():
    counts, sizes = schedule()
    records = json.loads((CACHE / "geometry.json").read_text(encoding="utf-8"))
    grid = dates(records[-1]["date_Gyr"])
    expected = [(shape, date) for shape in SHAPES for date in grid]
    if [(r["shape"], r["date_Gyr"]) for r in records] != expected:
        raise ValueError("Geometry order disagrees with the simulator")
    raw = np.fromfile(CACHE / "batches.bin", dtype="<f8").reshape(*sizes.shape, 2, len(records))
    if not np.isfinite(raw).all() or raw.min() < 0:
        raise ValueError("Invalid decision-date simulation sums")
    with ProcessPoolExecutor(max_workers=4) as pool:
        for index, shape in enumerate(SHAPES):
            group = slice(index * len(grid), (index + 1) * len(grid))
            batches = raw[..., group].copy()
            ratios = np.array([r["cone_ratio_to_today"] for r in records[group]])
            moments, baseline = [], []
            for i, (terms, base, n, w) in enumerate(pool.map(quadrature, records[group])):
                fit = fit_corrections(counts, sizes, batches[..., i])
                # Compare the compressed integral to direct evaluation at every count node.
                direct = base + w.T @ fit(np.log1p(n))[:, 0]
                posterior = integrate(fit, terms, base)[0]
                np.testing.assert_allclose(
                    posterior, 100 * (1 - direct[:, 1] / direct[:, 0]), atol=2e-11, rtol=0
                )
                moments.append(terms)
                baseline.append(base)
            np.savez_compressed(
                HERE / f"{shape}.npz",
                counts=counts,
                sizes=sizes,
                dates=grid,
                ratios=ratios,
                batches=batches,
                moments=moments,
                baseline=baseline,
            )
            print(f"Checked {len(grid)} dates for {shape}", flush=True)


if __name__ == "__main__":
    prepare()
