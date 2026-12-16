"""Recompute the emergence measure and radius quantiles at every plotted date."""

from pathlib import Path
import sys
import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import json
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.special import expit, roots_genlaguerre, gamma
from scipy.integrate import simpson
from time import perf_counter

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
CACHE = HERE / "cache"
sys.path.insert(0, str(SOURCE))
import geometry as geo


def dates(today):
    return np.r_[
        np.arange(510, 700, 2) / 100,
        np.arange(700, 800, 4) / 100,
        np.arange(800, 1000, 5) / 100,
        np.arange(1000, 1380, 10) / 100,
        today,
    ]


def build(resolution=8193):
    CACHE.mkdir(exist_ok=True)
    start = perf_counter()
    a = np.linspace(0, 1, 65537)
    e = geo.H0 * np.sqrt(geo.OR + geo.OM * a + geo.OL * a**4)
    ages = geo.cumulative(a / e, a)
    scale = PchipInterpolator(ages, a)
    eta = PchipInterpolator(ages, geo.cumulative(1 / e, a))
    today = ages[-1]
    times = dates(today)
    print("Cosmic dates", len(times), times[0], times[-1], flush=True)
    # Tabulate Cook's smooth rate once. The endpoint of habitability is a knot.
    knot = 13.787
    dense_t = np.linspace(5.0, knot, 65537)
    on_grid = np.r_[dense_t, np.linspace(knot, today, 36)[1:]]
    h0 = geo.raw_cook(today)
    cooks = np.concatenate([geo.raw_cook(q) for q in np.array_split(on_grid, 32)]) / h0
    early = CubicSpline(dense_t, cooks[: len(dense_t)])
    late = CubicSpline(on_grid[len(dense_t) - 1 :], cooks[len(dense_t) - 1 :])
    logits = np.arange(-32000, 32001) / 1000.0
    prob = expit(-np.abs(logits))
    lag, lw = roots_genlaguerre(60, 1 / 3 - 1)
    records = []
    baseline = json.loads((SOURCE / "geometry.json").read_text(encoding="utf-8"))
    for name, key in zip(geo.NAMES, ("hanson", "olson", "cook"), strict=True):
        onset = 4.5 if key == "olson" else 5.0
        exposure_today = next(
            q["cone_integral"] for q in baseline if q["shape"] == name and q["date_Gyr"] > 13.0
        )
        out = np.lib.format.open_memmap(
            CACHE / (key + "_quantiles.npy"), mode="w+", dtype="<f8", shape=(len(times), len(prob))
        )
        for j, horizon in enumerate(times):
            # Match the original spatial quadrature at the five reference dates.
            anchor = horizon in (5.5, 6.0, 8.0, 10.0, today)
            m = 65537 if anchor else resolution
            t = np.linspace(onset, horizon, m)
            u = eta(t) - eta(onset)
            radius = u[-1] - u
            if key == "cook":
                h = early(np.minimum(knot, t))
                h[t > knot] = late(t[t > knot])
                h[0] = 0
                if anchor:
                    h_true = geo.appearance(name, t, today)
                    np.testing.assert_allclose(h, h_true, rtol=0, atol=1e-11)
                    h = h_true
            else:
                h = geo.appearance(name, t, today)
            density = h * (4 * np.pi / 3) * radius**3
            f = geo.cumulative(density, t)
            exposure = f[-1]
            cdf = np.clip(f / exposure, 0.0, 1.0)
            rev = geo.cumulative(density[::-1], -t[::-1]) / exposure
            qq = np.r_[geo.inverse(cdf, radius, prob[:32001]), geo.inverse(rev, radius[::-1], prob[32001:])]
            if not (np.all(np.diff(qq) <= 0) and np.min(qq) > 0 and np.all(np.isfinite(qq))):
                raise ValueError(f"Invalid radius quantiles for {key} at {horizon}")
            out[j] = qq
            back = h * scale(t)
            for _ in range(4):
                back = geo.cumulative(back, u)
            back = np.maximum(0.0, 8 * np.pi * back / exposure)
            if abs(back[-1] - 1) > 2.0e-8:
                raise ValueError((key, horizon, back[-1]))
            retention = (
                simpson(np.exp(-lag[:, None] * back[None, :]) * density[None, :], x=t, axis=-1) / exposure
            )
            limit = float(np.dot(lw, 1 / retention - 1) / gamma(1 / 3))
            if anchor:
                row = next(
                    q for q in baseline if q["shape"] == name and abs(q["date_Gyr"] - horizon) < 1.0e-7
                )
                np.testing.assert_allclose(
                    [exposure, limit], [row["cone_integral"], row["asymptotic_correction"]], rtol=3e-10
                )
            records.append(
                dict(
                    shape=key,
                    date_Gyr=horizon,
                    cone_ratio_to_today=exposure / exposure_today,
                    asymptotic_correction=limit,
                )
            )
            if j % 40 == 0:
                print(key, horizon, exposure / exposure_today, round(perf_counter() - start, 1), flush=True)
        del out
        # The C++ calculation queries every date for a pair of launch times together.
        np.ascontiguousarray(np.load(CACHE / (key + "_quantiles.npy")).T).tofile(CACHE / (key + ".bin"))
        (CACHE / (key + "_quantiles.npy")).unlink()
        (CACHE / "geometry.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("Geometry verified", len(records), round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    build()
