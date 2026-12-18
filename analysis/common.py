"""Shared units, emergence priors, bin definitions and simulation configuration."""

import hashlib
import os
import shutil
import subprocess
import zipfile
from argparse import ArgumentParser
from collections.abc import Callable, Iterable
from functools import cache
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from .paths import ROOT as ROOT
from .paths import is_protected

# Direct checkouts and installed distributions use the same analysis modules.
if TYPE_CHECKING or (__spec__ is not None and __spec__.parent == "analysis"):
    from model import geometry, shapes
else:
    from ..model import geometry, shapes

BY_KEY = shapes.BY_KEY
raw = shapes.raw
cosmology = geometry.cosmology
RHO = geometry.RHO


def matches_manifest(payload: bytes, relative_path: str) -> bool:
    """Match both the file's contents and its expected role in the replay."""
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    return f"{hashlib.sha256(payload).hexdigest()}  {relative_path}" in entries


def history_archive(directory: Path) -> zipfile.ZipFile:
    """Open the exact bytes checked against the manifest, including in staged copies."""
    path = directory / "histories.zip"
    relative_path = f"original/{directory.name}/{path.name}"
    payload = path.read_bytes()
    if not matches_manifest(payload, relative_path):
        raise ValueError(f"{relative_path} does not match SHA256SUMS")
    return zipfile.ZipFile(BytesIO(payload))


@cache
def _launch_measure(shape: str) -> tuple[float, np.ndarray, np.ndarray]:
    """Cache the conformal-time integration weights and backward-cone depths."""
    u, _, _, extent, formation = geometry.formation_grid(BY_KEY[shape], geometry.TIME_POINTS)
    _, _, mass, volume, duration, exposure = geometry.cell_moments(u, extent, formation)
    _, _, _, _, depth, weights = geometry.exposure_table(extent, formation, exposure, mass, duration)
    depth.setflags(write=False)
    weights.setflags(write=False)
    return duration / (volume * geometry.stellar_density()), depth, weights


def launch_geometry(shape: str, mu: np.ndarray) -> tuple[float, np.ndarray]:
    """Recover H/(S ρ) and E[K] at half speed from the geometric survival probability."""
    rate, depth, weights = _launch_measure(shape)
    # A would-be launch at depth B survives with probability exp(-mu B / 8).
    # Limit the size of the temporary array for the full abundance quadrature.
    mean = np.empty_like(mu, dtype=float)
    for start in range(0, len(mu), 64):
        block = slice(start, start + 64)
        mean[block] = mu[block] * (np.exp(-(mu[block, None] / 8) * depth) @ weights)
    return rate, mean


def replay_environment() -> dict[str, str]:
    """Use UTF-8 for archived Python scripts, including redirected output."""
    return {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    }


def simulation_cache(parser: ArgumentParser, cache: Path | None, targets: Iterable[str | Path]) -> Path:
    """Keep simulated files out of the bundled data, even through symlinks."""
    if cache is None:
        parser.error("--simulate requires --cache, for example --cache fresh/run.")
    cache = cache.resolve()
    if cache.exists() and not cache.is_dir():
        parser.error(f"Expected a cache directory, found a file at {cache}")
    destinations = [cache] + [(cache / name).resolve() for name in targets]
    if any(is_protected(path) for path in destinations):
        parser.error("Choose a --cache outside the source, bundled data and reference results directories.")
    return cache


def executable_path(directory: Path, name: str) -> Path:
    """Select the same filename for compiling and running a native program."""
    return directory / (name + (".exe" if os.name == "nt" else ""))


def simulation_compiler() -> str:
    """Locate the C++17 compiler for optional simulations."""
    requested = os.environ.get("CXX")
    for name in (requested,) if requested else ("g++", "clang++", "c++"):
        compiler = shutil.which(name)
        if compiler:
            return compiler
    raise SystemExit("The optional simulation needs a C++17 compiler. Set CXX to its executable path.")


def compile_sampler(source: Path, binary: Path) -> None:
    """Avoid fused rounding that can change rejection decisions and subsequent random draws."""
    subprocess.run(
        [simulation_compiler(), "-O3", "-ffp-contract=off", "-std=c++17", str(source), "-o", str(binary)],
        check=True,
    )


SHAPES = ("cook1", "cook", "hanson", "cook4", "olson", "hanson12", "hanson_undelayed", "cook_unadjusted")
MAIN = ("hanson", "olson", "cook")
PRIORS = ("Log-uniform", "Soft cutoff")
Q_PRIORS = {"Uniform": 1.0, "A": 0.01, "B": 0.001, "C": 0.0001}
Q_EDGES = np.array([0.0, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999, 0.9999999, 1.0])
INTRINSIC_ABUNDANCES = tuple(10.0**exponent for exponent in range(-1, 11))
LN10 = np.log(10.0)


def primitive(z: float | np.ndarray) -> float | np.ndarray:
    """Antiderivative of the standard normal CDF for the soft-cutoff prior."""
    return z * ndtr(z) + np.exp(-z * z / 2) / np.sqrt(2 * np.pi)


SOFT_NORM = primitive(8.0) - primitive(-3.0)


def prior_density(x: float | np.ndarray, prior: str) -> float | np.ndarray:
    """Density with respect to log₁₀ μ₀ on the supported interval."""
    if prior == PRIORS[0]:
        return np.ones_like(x) / 11
    if prior == PRIORS[1]:
        return ndtr(7 - x) / SOFT_NORM
    raise ValueError(f"Unknown emergence prior {prior!r}. Expected one of {PRIORS}.")


def prior_tail(x: float | np.ndarray, prior: str) -> float | np.ndarray:
    """P(log10 mu0 >= x) for a prior supported on [-1, 10]."""
    y = np.clip(x, -1.0, 10.0)
    if prior == PRIORS[0]:
        return (10 - y) / 11
    if prior == PRIORS[1]:
        return (primitive(7 - y) - primitive(-3.0)) / SOFT_NORM
    raise ValueError(f"Unknown emergence prior {prior!r}. Expected one of {PRIORS}.")


@cache
def exact_evidence(prior: str) -> tuple[float, float, float]:
    """All-grabby weights for matching, independently expanding, and no other civ."""

    def integrate(fn: Callable[[float], float]) -> float:
        return quad(lambda x: float(prior_density(x, prior)) * fn(10.0**x), -1, 10, epsabs=1e-13)[0]

    return (
        integrate(lambda m: -np.expm1(-m)),
        integrate(lambda m: (-np.expm1(-m) - m * np.exp(-m)) / m),
        integrate(lambda m: m * np.exp(-m)),
    )
