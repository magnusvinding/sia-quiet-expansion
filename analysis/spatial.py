"""Fresh spatial sampling for the eight-shape and speed comparisons.

Each archived C++ call samples the causal geometry of blocked launches. Its
importance and control-variate weights enter the prior integrals before division.
The saved outputs are sufficient statistics summed within random scrambles.
"""

import argparse
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cache, partial
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

if __name__ == "__main__":
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import qmc

if not TYPE_CHECKING and __spec__ is None:  # Also support python analysis/spatial.py
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .common import (
    BY_KEY,
    MAIN,
    PRIORS,
    Q_EDGES,
    Q_PRIORS,
    RHO,
    ROOT,
    SHAPES,
    compile_sampler,
    exact_evidence,
    executable_path,
    matches_manifest,
    prior_density,
    prior_tail,
    simulation_cache,
)
from .common import geometry as model_geometry
from .joint_bins import Q_BINS
from .paths import clear_reports, output_directory

FIELDS = ("stellar_mass_MW", "distance_Mly", "civs_per_MW", "civs_per_quiet_territory")
RANGES = ((-9, 11), (-9, 5.2), (-16, 10), (-22, 16))
BINS = 4096
SOBOL_BITS = 52
MUGRID = np.linspace(-1, 10, 65537)
MODES = ("uniform", "0.1", "0.5", "0.9")


def speed_modes(shape: str) -> tuple[str, ...]:
    """Only the three benchmark shapes have separate fixed-speed samples."""
    return MODES if shape in MAIN else ("uniform",)


def batch(
    work: Path, shape: str, mode: str, index: int, power: int, geometry: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect the moments, joint bins and quantile histograms for one scrambled Sobol sample."""
    seed = 335987 + 104729 * index
    samples = qmc.Sobol(7, scramble=True, bits=SOBOL_BITS, seed=seed).random_base2(power)
    if mode != "uniform":
        samples[:, 1] = float(mode)
    run = subprocess.run(
        [str(executable_path(work, "spatial")), str(4736999 + 3419021 * index), "uniform"],
        input=samples.astype("<f8").tobytes(),
        cwd=work / shape,
        stdout=subprocess.PIPE,
        check=True,
    )
    rows = np.frombuffer(run.stdout, dtype="<f8").reshape(len(samples), 11)
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite spatial estimate")
    mu, v, u0, empty, outside, inside, birth, arrival, distance, loud, ref = rows.T
    # Native endpoint probes are valid, but the log coordinates and conditional
    # territory estimates below require positive abundance and speed.
    if (mu <= 0).any() or (v <= 0).any():
        raise ValueError("Spatial integration requires positive abundance and speed")
    if (v > 1).any() or (loud < 0).any() or (loud > 1).any() or (u0 < 0).any() or (u0 > 1).any():
        raise ValueError("Spatial speed, loud fraction and prior quantile must lie in [0, 1]")
    logmu = np.log10(mu)
    if mode == "uniform":
        # Bin q = 1 - loud. Values on interior edges go into the higher-q bin.
        qbin = np.searchsorted(Q_EDGES[1:-1], 1 - loud, side="right")
        vbin = np.minimum((10 * v).astype(int), 9)
        logz = logmu + 3 * np.log10(v)
        z = mu * v**3
        surviving = np.exp(np.interp(logz, geometry["logz"], geometry["logD"]))
        enclosed = np.exp(np.interp(logz, geometry["logz"], geometry["logC"]))
        if any(
            not (np.isfinite(measure).all() and (measure > 0).all())
            for measure in (surviving, enclosed, geometry["S"], geometry["H"])
        ):
            raise ValueError("Invalid spatial exposure measures")
        mass = RHO * geometry["S"] * (-np.expm1(-z)) / (mu * surviving)
    vsq, moments, quantiles = [], [], []
    for prior in PRIORS:
        tail = prior_tail(logmu, prior)
        lower = np.maximum(-1.0, logmu)
        if prior == PRIORS[0]:
            y0 = lower + u0 * (10.0 - lower)
        else:
            y0 = np.interp((1 - u0) * tail, np.asarray(prior_tail(MUGRID, prior))[::-1], MUGRID[::-1])
        mu0 = 10.0**y0
        p = mu / mu0
        w = tail / len(mu)
        moments.append(
            [
                np.dot(w, value)
                for value in (empty, outside, inside, empty * p, outside * p, empty * (loud <= 0.1))
            ]
        )
        if mode == "uniform":
            vsq.append(np.bincount(vbin * 10 + qbin, weights=w * empty, minlength=100).reshape(10, 10))
            values = (
                mass,
                1000 * distance,
                mu0 * geometry["H"] / (geometry["S"] * RHO),
                mu0 / mu * enclosed / surviving,
            )
            hist = []
            for i, (value, (lo, hi)) in enumerate(zip(values, RANGES, strict=True)):
                weights = w * (inside if i == 1 else empty - outside)
                if not (np.isfinite(value).all() and np.isfinite(weights).all()):
                    raise ValueError(f"Nonfinite spatial histogram input for {FIELDS[i]}")
                coordinate = np.log10(np.maximum(value, 1e-40))
                bins = np.clip(((coordinate - lo) / (hi - lo) * BINS).astype(int), 0, BINS - 1)
                hist.append(np.bincount(bins, weights=weights, minlength=BINS))
            quantiles.append(hist)
    return np.array(moments), np.array(vsq), np.array(quantiles)


def save_sample(target: Path, saved: dict[str, int | np.ndarray]) -> None:
    """Close the new archive before atomic replacement, including on Windows."""
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        np.savez_compressed(staged, allow_pickle=False, **saved)
        staged.replace(target)


@contextmanager
def sample_archive(path: Path, family: str) -> Iterator[np.lib.npyio.NpzFile]:
    """Accept labeled simulations or byte-identical copies of the original archives."""
    identity = f"{family}/{path.stem}"
    payload = path.read_bytes()
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        if "sample_identity" in archive:
            if archive["sample_identity"].item() != identity:
                raise ValueError(f"{path.name}: expected sample identity {identity}")
        else:
            # The bundled archives predate the shape label. Compare the exact
            # bytes that we read, including for archives in a copied cache.
            if not matches_manifest(payload, f"data/{identity}.npz"):
                raise ValueError(f"{path.name}: unverified {identity} sample. Regenerate with --simulate.")
        yield archive


def simulate(
    cache: Path, shapes: list[str] | tuple[str, ...], batches: int, power: int, workers: int
) -> None:
    """Run the requested shapes and speed choices and save their per-batch statistics."""
    cache.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        compile_sampler(ROOT / "model/spatial.cpp", executable_path(work, "spatial"))
        # Load the Sobol direction numbers once at the workers' precision.
        qmc.Sobol(7, scramble=False, bits=SOBOL_BITS, seed=1)
        for shape in shapes:
            model_geometry.prepare(BY_KEY[shape], work / shape)
            with np.load(work / shape / "geometry.npz") as d:
                geometry = dict(d)
            saved: dict[str, int | np.ndarray] = {
                "batches": batches,
                "power": power,
                "sample_identity": np.array(f"spatial/{shape}"),
            }
            for mode in speed_modes(shape):
                draw = partial(batch, work, shape, mode, power=power, geometry=geometry)
                with ThreadPoolExecutor(workers) as pool:
                    rows = list(pool.map(draw, range(4400, 4400 + batches)))
                saved["moments_" + mode] = np.array([r[0] for r in rows])
                if mode == "uniform":
                    saved["qv"] = np.array([r[1] for r in rows])
                    saved["hist"] = np.mean([r[2] for r in rows], axis=0)
            save_sample(cache / (shape + ".npz"), saved)
            print(f"Finished {shape}", flush=True)


def arrays_match(reference: np.ndarray, fresh: np.ndarray) -> bool:
    """Require the same structure and allow only small floating-point differences."""
    if reference.dtype != fresh.dtype or reference.shape != fresh.shape:
        return False
    if reference.dtype.kind != "f":
        return np.array_equal(reference, fresh)
    if not (np.isfinite(reference).all() and np.isfinite(fresh).all()):
        return False
    # Cancellation in a nearly empty histogram bin can make relative error large.
    # Measure the absolute allowance against the saved array, never the new run.
    atol = 1e-12 * np.max(np.abs(reference), initial=0.0)
    return np.allclose(fresh, reference, rtol=1e-9, atol=atol)


def replay_main(reference: Path, scratch: Path) -> tuple[Path, int]:
    """Regenerate the main spatial samples and verify every array before integration."""
    simulate(scratch, MAIN, batches=32, power=15, workers=4)
    identical = True
    for shape in MAIN:
        with (
            sample_archive(reference / (shape + ".npz"), "spatial") as old,
            sample_archive(scratch / (shape + ".npz"), "spatial") as new,
        ):
            arrays = set(old.files) - {"sample_identity"}
            if arrays != set(new.files) - {"sample_identity"}:
                raise ValueError(f"Spatial replay failed for {shape}.npz: array names differ.")
            for key in sorted(arrays):
                a, b = old[key], new[key]
                if not arrays_match(a, b):
                    raise ValueError(
                        f"Spatial replay failed for {shape}.npz, array {key}. "
                        "Types, dimensions and non-floating values must match exactly. "
                        "Floats must be finite and agree within rtol=1e-9 and "
                        "atol=1e-12 times the largest absolute reference value in the array. "
                        "See SIMULATIONS.md for independent sampling."
                    )
                identical = identical and a.tobytes() == b.tobytes()
    for shape in SHAPES:
        if shape not in MAIN:
            shutil.copyfile(reference / (shape + ".npz"), scratch / (shape + ".npz"))
    match = "bit for bit" if identical else "within numerical tolerance"
    print(f"Reproduced all arrays in {len(MAIN)} benchmark spatial files {match}.", flush=True)
    return scratch, len(MAIN)


def check_histograms(hist: np.ndarray, bins: int, shape: str) -> None:
    """Signed correction bins are valid, but each conditional CDF needs positive total mass."""
    if (
        hist.shape != (len(PRIORS), len(FIELDS), bins)
        or hist.dtype.kind != "f"
        or not np.isfinite(hist).all()
        or not (hist.sum(axis=-1) > 0).all()
    ):
        raise ValueError(f"{shape}.npz: invalid territory histograms")


@cache
def speed_bin_limits(prior: str) -> np.ndarray:
    """Upper bounds on continuous uniform-q evidence in one speed decile, before normalization."""
    mean = quad(lambda x: 10**x * float(prior_density(x, prior)), -1, 10, epsrel=1e-12)[0]
    # Even if the skies were always empty, the weight could be at most mu0.
    return mean * np.diff(Q_EDGES) / 10


def speed_bin_errors(joint: np.ndarray, evidence: np.ndarray, fraction: float, atom: float) -> np.ndarray:
    """Paired jackknife SEs in percentage points, with the q=0 atom in column zero."""
    n = len(evidence)
    if n == 1:
        # A standalone one-scramble run has no estimate of between-scramble variation.
        return np.full((10, len(Q_BINS)), np.nan)
    # Drop the same scramble from each cell and its normalizer. The atom is exact,
    # but its normalized probability still varies with the denominator.
    den = fraction * (evidence.sum() - evidence) / (n - 1) + 10 * atom
    if (den <= 0).any():
        raise ValueError("Nonpositive leave-one-out evidence for speed bins")
    weights = fraction * (joint.sum(axis=0) - joint) / (n - 1)
    cells = np.concatenate((np.full((n, 10, 1), atom), weights), axis=2)
    estimates = 100 * cells / den[:, None, None]
    return estimates.std(axis=0, ddof=1) * (n - 1) / np.sqrt(n)


def summarize(cache: Path, output: Path) -> None:
    """Combine independent batches into the speed comparisons and spatial posterior estimates."""
    outcomes: list[tuple[str, str, str, str, int, float]] = []
    speeds, occupancy, medians, qv, speed_tail = [], [], [], [], []
    for shape in SHAPES:
        with sample_archive(cache / (shape + ".npz"), "spatial") as data:
            modes = speed_modes(shape)
            saved = {key.removeprefix("moments_") for key in data.files if key.startswith("moments_")}
            if missing := set(modes) - saved:
                raise ValueError(f"{shape}.npz: missing speed samples for {', '.join(sorted(missing))}")
            if extra := saved - set(modes):
                raise ValueError(f"{shape}.npz: unexpected speed samples for {', '.join(sorted(extra))}")
            count = data["batches"]
            if count.shape != () or count.dtype.kind not in "iu" or count.item() < 1:
                raise ValueError(f"{shape}.npz: invalid batch count")
            batches = int(count.item())
            hist, joint = data["hist"], data["qv"]
            check_histograms(hist, BINS, shape)
            if (
                joint.shape != (batches, len(PRIORS), 10, len(Q_EDGES) - 1)
                or joint.dtype.kind != "f"
                or not np.isfinite(joint).all()
            ):
                raise ValueError(f"{shape}.npz: invalid joint speed and quiet-fraction weights")
            for mode in modes:
                moments = data["moments_" + mode]
                if (
                    moments.dtype.kind != "f"
                    or moments.shape != (batches, len(PRIORS), 6)
                    or not np.isfinite(moments).all()
                ):
                    raise ValueError(f"{shape}.npz: incomplete or invalid moments for speed {mode}")
                mom = moments.mean(axis=0)
                for j, prior in enumerate(PRIORS):
                    e, o, direct_inside, ep, op, high = mom[j]
                    z, zp, no_civ = exact_evidence(prior)
                    for qp, fraction in Q_PRIORS.items():
                        den = fraction * e + (1 - fraction) * z
                        inside = fraction * (e - o)
                        independent_inside = fraction * (ep - op)
                        outside = fraction * o + (1 - fraction) * z
                        independent_outside = fraction * op + (1 - fraction) * zp
                        label = (shape, prior, qp)
                        speeds.append((*label, mode, 100 * fraction * high / den))
                        if mode != "uniform":
                            continue
                        occupancy.append((*label, 100 * inside / den))
                        for figure, numerators in (
                            ("explanations", (inside, fraction * (o - z), z - no_civ, no_civ)),
                            (
                                "own_expansion",
                                (
                                    inside - independent_inside,
                                    independent_inside,
                                    outside - independent_outside,
                                    independent_outside,
                                ),
                            ),
                        ):
                            np.testing.assert_allclose(sum(numerators), den, rtol=1e-12)
                            outcomes.extend(
                                (*label, figure, i, 100 * n / den) for i, n in enumerate(numerators, 1)
                            )
                        raw = joint[:, j].mean(axis=0)
                        weights = fraction * raw
                        atom = (1 - fraction) * z / 10
                        errors = speed_bin_errors(joint[:, j], moments[:, j, 0], fraction, atom)
                        # Flag sampling excursions without clipping cells or shifting their marginals.
                        above = raw > speed_bin_limits(prior) * (1 + 1e-10)
                        for vi, row in enumerate(weights):
                            key = (*label, vi / 10, (vi + 1) / 10)
                            bins = zip(
                                Q_BINS, np.r_[atom, row], errors[vi], np.r_[False, above[vi]], strict=True
                            )
                            for interval, w, se, flag in bins:
                                qv.append((*key, *interval, 100 * w / den, se, flag))
                        speed_tail.append((*label, 100 * (weights[5:].sum() + 5 * atom) / den))
            for j, prior in enumerate(PRIORS):
                for name, h, (lo, hi) in zip(FIELDS, hist[j], RANGES, strict=True):
                    cdf = np.maximum.accumulate(np.r_[0.0, np.cumsum(h)] / h.sum())
                    q = 10 ** np.interp([0.05, 0.5, 0.95], cdf, np.linspace(lo, hi, BINS + 1))
                    medians.append((shape, prior, name, *q))
    clear_reports(output)
    output.mkdir(parents=True, exist_ok=True)
    keys = ["shape", "mu0_prior", "q_prior"]
    for name, rows, columns in (
        ("speed_comparison", speeds, keys + ["speed", "q_ge_90_percent"]),
        ("inside_by_shape", occupancy, keys + ["inside_percent"]),
        ("outcomes", outcomes, keys + ["figure", "category", "posterior_percent"]),
        ("conditional_territories", medians, ["shape", "mu0_prior", "metric", "p05", "median", "p95"]),
        (
            "speed_q_joint",
            qv,
            [
                *keys,
                "v_lower",
                "v_upper",
                "q_atom",
                "q_lower",
                "q_upper",
                "posterior_percent",
                "mc_se_percentage_points",
                "exceeds_evidence_bound",
            ],
        ),
        ("speed_above_half", speed_tail, keys + ["posterior_percent"]),
    ):
        pd.DataFrame(rows, columns=columns).to_csv(output / (name + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, help="sample directory, required with --simulate")
    p.add_argument("--out", type=Path, default=Path.cwd() / "reproduced")
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--shapes", nargs="+", choices=SHAPES, default=SHAPES)
    p.add_argument("--batches", type=int, default=32)
    p.add_argument("--power", type=int, default=15)
    p.add_argument("--workers", type=int, default=4)
    ns = p.parse_args()
    if ns.simulate:
        if min(ns.batches, ns.workers) < 1:
            p.error("Batches and workers must be positive.")
        if not 1 <= ns.power <= SOBOL_BITS:
            p.error(f"Power must be between 1 and {SOBOL_BITS}.")
        directory = simulation_cache(p, ns.cache, (s + ".npz" for s in ns.shapes))
        simulate(directory, ns.shapes, ns.batches, ns.power, ns.workers)
    else:
        try:
            ns.out = output_directory(ns.out)
            summarize(ns.cache or ROOT / "data" / "spatial", ns.out)
        except (ValueError, KeyError, OSError) as error:
            p.error(str(error))
