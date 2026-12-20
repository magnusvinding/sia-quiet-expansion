"""Repeat the original eight-shape median calculation with its production seeds.

The recovered study included eleven shapes. The paper shows eight of them.
The uniform-speed Olson draws also supply both four-way posterior charts.
"""

import argparse
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

if __name__ == "__main__":
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


if not TYPE_CHECKING and __spec__ is None:  # Also support python analysis/eight_shapes.py
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

import numpy as np
import pandas as pd

from .common import (
    BY_KEY,
    PRIORS,
    Q_PRIORS,
    ROOT,
    SHAPES,
    compile_sampler,
    exact_evidence,
    executable_path,
    geometry,
    simulation_cache,
)
from .paths import clear_reports, output_directory

if TYPE_CHECKING or (__spec__ is not None and __spec__.parent == "analysis"):
    from original.full_posterior import summarize as posterior
else:
    from ..original.full_posterior import summarize as posterior


def simulate(
    out: Path, keys: list[str] | tuple[str, ...], workers: int, *, batches: int = 64, power: int = 17
) -> None:
    """Run independent Sobol batches and publish each completed shape as a single archive."""
    if TYPE_CHECKING or (__spec__ is not None and __spec__.parent == "analysis"):
        from original.eight_shapes import estimate
    else:
        from ..original.eight_shapes import estimate
    from .spatial import save_sample

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        compile_sampler(ROOT / "model/spatial.cpp", executable_path(work, "spatial"))
        estimate.preload_sobol()
        out.mkdir(exist_ok=True, parents=True)
        for key in keys:
            geometry.prepare(BY_KEY[key], work / key)
            # A shape name alone does not identify a temporary run.
            with np.load(work / key / "geometry.npz") as saved:
                g = dict(saved)

            def one(i: int, key: str = key, g: dict[str, np.ndarray] = g) -> tuple[np.ndarray, np.ndarray]:
                mu, v, u, empty, outside, inside, birth, arrival, distance, r, ref = estimate.spatial(
                    key, "uniform", i, power, work=work
                )
                logmu = np.log10(mu)
                logz = np.log10(mu * v**3)
                d = np.exp(np.interp(logz, g["logz"], g["logD"]))
                c = np.exp(np.interp(logz, g["logz"], g["logC"]))
                mass = estimate.RHO * g["S"] * (-np.expm1(-mu * v**3)) / (mu * d)
                hs = []
                ms = []
                # Integrate p analytically for the Olson outcome splits on the same draws.
                weights = posterior.masses(mu) if key == "olson" else None
                for j, tail in enumerate(estimate.tails(logmu)):
                    lower = np.maximum(-1.0, logmu)
                    y0 = (
                        lower + u * (10 - lower)
                        if j == 0
                        else np.interp((1 - u) * tail, estimate.SOFT_TAIL[::-1], estimate.LOG_GRID[::-1])
                    )
                    mu0 = 10.0**y0
                    w = (empty - outside) * tail / len(mu)
                    hw = inside * tail / len(mu)
                    vals = (mass, distance * 1000, mu0 * g["H"] / (g["S"] * estimate.RHO), mu0 / mu * c / d)
                    hs.append([estimate.hist(val, hw if k == 1 else w, k) for k, val in enumerate(vals)])
                    if weights is None:
                        ms.append([np.mean(empty * tail), np.mean(outside * tail), np.mean(inside * tail)])
                    else:
                        # Keep the column order used by full_posterior.summarize.scenarios.
                        _, launch = weights[j]
                        ms.append(
                            [
                                np.mean(value)
                                for value in (
                                    empty * tail,
                                    empty * launch,
                                    outside * tail,
                                    outside * launch,
                                    inside * tail,
                                    inside * launch,
                                    empty * tail * (r <= 0.1),
                                    ref * tail,
                                )
                            ]
                        )
                return np.array(hs), np.array(ms)

            hist = np.zeros((2, 4, estimate.BINS))
            mom = []
            with ThreadPoolExecutor(workers) as pool:
                for h, m in pool.map(one, range(4400, 4400 + batches)):
                    hist += h
                    mom.append(m)
            moments = np.asarray(mom)
            sample: dict[str, int | np.ndarray] = {
                "hist": hist,
                "sample_identity": np.array(f"eight_shapes/{key}"),
            }
            if key == "olson":
                sample["posterior_moments"] = moments
                moments = moments[:, :, [0, 2, 4]]
            sample["moments"] = moments
            save_sample(out / (key + ".npz"), sample)
            print("Original seed series finished for", key, flush=True)


def olson_moments(cache: Path) -> np.ndarray:
    """Load both sets of prior weights from the same uniform-speed Olson scrambles."""
    from .spatial import sample_archive

    with sample_archive(cache / "olson.npz", "eight_shapes") as sample:
        draws = sample["posterior_moments"]
        if (
            draws.ndim != 3
            or draws.shape[0] < 2
            or draws.shape[1:] != (len(PRIORS), 8)
            or draws.dtype.kind != "f"
            or not np.isfinite(draws).all()
            or not np.array_equal(draws[:, :, [0, 2, 4]], sample["moments"])
        ):
            raise ValueError("Invalid or inconsistent Olson posterior moments")
    return draws.mean(axis=0)


def olson_outcomes(cache: Path) -> pd.DataFrame:
    """Apply the original four-way partitions to the higher-resolution Olson sample."""
    rows = []
    for j, moments in enumerate(olson_moments(cache)):
        shares = posterior.scenarios(j, moments)
        for q, values in zip(posterior.QPRIORS, shares, strict=True):
            for k, percent in enumerate(values[:8]):
                rows.append(("olson", PRIORS[j], q, 1 + k // 4, 1 + k % 4, percent))
    return pd.DataFrame(
        rows, columns=["shape", "mu0_prior", "q_prior", "figure", "category", "posterior_percent"]
    )


def summarize(cache: Path, output: Path) -> None:
    """Estimate occupancy and conditional territory percentiles for the eight emergence curves."""
    if TYPE_CHECKING or (__spec__ is not None and __spec__.parent == "analysis"):
        from original.eight_shapes.estimate import BINS
    else:
        from ..original.eight_shapes.estimate import BINS
    from .spatial import FIELDS, RANGES, check_histograms, sample_archive

    medians = []
    occupancy = []
    for shape in SHAPES:
        with sample_archive(cache / (shape + ".npz"), "eight_shapes") as d:
            moments, hist = d["moments"], d["hist"]
            if (
                moments.ndim != 3
                or moments.shape[0] < 2
                or moments.shape[1:] != (len(PRIORS), 3)
                or moments.dtype.kind != "f"
                or not np.isfinite(moments).all()
            ):
                raise ValueError(f"{shape}.npz: expected at least two finite batches of eight-shape moments")
            check_histograms(hist, BINS, shape)
            for j, prior in enumerate(PRIORS):
                batch = moments[:, j]
                z, _, _ = exact_evidence(prior)
                empty, outside, _ = batch.mean(axis=0)
                if empty <= 0:
                    raise ValueError(f"{shape}.npz: expected positive mean evidence for {prior}")
                for qp, eps in Q_PRIORS.items():
                    den = eps * empty + (1 - eps) * z
                    prob = eps * (empty - outside) / den
                    # Delta-method SE using the paired empty/outside moments per scramble.
                    delta = 100 * (eps / den) * ((1 - prob) * batch[:, 0] - batch[:, 1])
                    occupancy.append([shape, prior, qp, 100 * prob, delta.std(ddof=1) / np.sqrt(len(batch))])
                for name, row, (lo, hi) in zip(FIELDS, hist[j], RANGES, strict=True):
                    cdf = np.r_[0.0, row.cumsum()] / row.sum()
                    q = 10 ** np.interp(
                        [0.05, 0.5, 0.95], np.maximum.accumulate(cdf), np.linspace(lo, hi, len(cdf))
                    )
                    medians.append([shape, prior, name, *q])
    clear_reports(output)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        occupancy, columns=["shape", "mu0_prior", "q_prior", "inside_percent", "mc_se_percentage_points"]
    ).to_csv(output / "eight_shape_occupancy_independent.csv", index=False)
    pd.DataFrame(medians, columns=["shape", "mu0_prior", "metric", "p05", "median", "p95"]).to_csv(
        output / "eight_shape_territories.csv", index=False
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--shapes", nargs="+", choices=SHAPES, default=SHAPES)
    p.add_argument("--cache", type=Path, help="sample directory, required with --simulate")
    p.add_argument("--out", type=Path, default=Path.cwd() / "reproduced")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.workers < 1:
        p.error("--workers must be positive")
    if a.simulate:
        cache = simulation_cache(p, a.cache, (s + ".npz" for s in a.shapes))
        simulate(cache, a.shapes, a.workers)
    else:
        try:
            a.out = output_directory(a.out)
            summarize(a.cache or ROOT / "data" / "eight_shapes", a.out)
        except (ValueError, KeyError, OSError) as error:
            p.error(str(error))
