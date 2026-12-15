"""Repeat the original eight-shape median calculation with its production seeds.

The recovered study included eleven shapes. The paper shows eight of them.
Only its uniform-speed loop is needed for the conditional-geometry figure.
"""

import argparse
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

os.environ["OPENBLAS_NUM_THREADS"] = "1"

if not TYPE_CHECKING and not __package__:  # Also support python analysis/eight_shapes.py
    from _checkout import source_package

    __package__ = source_package()

import numpy as np
import pandas as pd

from .common import (
    BY_KEY,
    PRIORS,
    Q_PRIORS,
    ROOT,
    SHAPES,
    exact_evidence,
    executable_path,
    geometry,
    simulation_cache,
    simulation_compiler,
)
from .paths import output_directory


def simulate(
    out: Path, keys: list[str] | tuple[str, ...], workers: int, *, batches: int = 64, power: int = 17
) -> None:
    """Run independent Sobol batches and publish each completed shape as a single archive."""
    if TYPE_CHECKING or __package__ == "analysis":
        from original.eight_shapes import estimate
    else:
        from ..original.eight_shapes import estimate
    from .spatial import save_sample

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        subprocess.run(
            [
                simulation_compiler(),
                "-O3",
                "-std=c++17",
                str(ROOT / "model" / "spatial.cpp"),
                "-o",
                str(executable_path(work, "spatial")),
            ],
            check=True,
        )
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
                    ms.append([np.mean(empty * tail), np.mean(outside * tail), np.mean(inside * tail)])
                return np.array(hs), np.array(ms)

            hist = np.zeros((2, 4, estimate.BINS))
            mom = []
            with ThreadPoolExecutor(workers) as pool:
                for h, m in pool.map(one, range(4400, 4400 + batches)):
                    hist += h
                    mom.append(m)
            save_sample(out / (key + ".npz"), {"hist": hist, "moments": mom})
            print("Original seed series finished for", key, flush=True)


def summarize(cache: Path, output: Path) -> None:
    """Estimate occupancy and conditional territory percentiles for the eight emergence curves."""
    from .spatial import FIELDS, RANGES

    medians = []
    occupancy = []
    for shape in SHAPES:
        with np.load(cache / (shape + ".npz")) as d:
            for j, prior in enumerate(PRIORS):
                batch = d["moments"][:, j]
                z, _, _ = exact_evidence(prior)
                empty, outside, _ = batch.mean(axis=0)
                for qp, eps in Q_PRIORS.items():
                    den = eps * empty + (1 - eps) * z
                    prob = eps * (empty - outside) / den
                    # Delta-method SE using the paired empty/outside moments per scramble.
                    delta = 100 * (eps / den) * ((1 - prob) * batch[:, 0] - batch[:, 1])
                    occupancy.append([shape, prior, qp, 100 * prob, delta.std(ddof=1) / np.sqrt(len(batch))])
                for name, row, (lo, hi) in zip(FIELDS, d["hist"][j], RANGES, strict=True):
                    cdf = np.r_[0.0, row.cumsum()] / row.sum()
                    q = 10 ** np.interp(
                        [0.05, 0.5, 0.95], np.maximum.accumulate(cdf), np.linspace(lo, hi, len(cdf))
                    )
                    medians.append([shape, prior, name, *q])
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
    if a.simulate:
        cache = simulation_cache(p, a.cache, (s + ".npz" for s in a.shapes))
        simulate(cache, a.shapes, a.workers)
    else:
        try:
            a.out = output_directory(a.out)
        except ValueError as error:
            p.error(str(error))
        summarize(a.cache or ROOT / "data" / "eight_shapes", a.out)
