"""Positive cell quadrature for common-speed fronts in flat Lambda-CDM."""

import json
from math import comb, isclose
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import PchipInterpolator

from .shapes import Shape, legendre_unit, raw

SECONDS_PER_GYR = 365.25 * 86400 * 1e9
KM_PER_MPC = 3.0856775814913673e19
MPC_PER_GLY = 299792.458 * SECONDS_PER_GYR / KM_PER_MPC
H0 = 67.4 * SECONDS_PER_GYR / KM_PER_MPC
OM, OR = 0.315, 9.2e-5
OL = 1 - OM - OR
FOUR_PI_3 = 4 * np.pi / 3

# Both stellar masses are in solar units. See CALCULATIONS.md for the sources.
STELLAR_MASS_PER_MPC3 = 3e8
MILKY_WAY_STELLAR_MASS = 5e10


def stellar_density() -> float:
    """Milky Way stellar masses per comoving Gly^3."""
    return (STELLAR_MASS_PER_MPC3 / MILKY_WAY_STELLAR_MASS) * MPC_PER_GLY**3


# Keep the exact value used in the archived runs, independent of rounding.
RHO = 172931.3073611864
if not isclose(stellar_density(), RHO, rel_tol=1e-12):
    raise ValueError("The stellar mass conversion disagrees with the archived density")


def cosmology(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale factor, cosmic age and conformal time on the same uniform scale grid."""
    scale = np.linspace(0, 1, n)
    denominator = H0 * np.sqrt(OR + OM * scale + OL * scale**4)
    time = cumulative_simpson(scale / denominator, x=scale, initial=0)
    conformal = cumulative_simpson(1 / denominator, x=scale, initial=0)
    return scale, time, conformal


# The cosmology uses 2**17 intervals. The uniform conformal-time grid
# uses 2**16 intervals by default. Each grid includes both endpoints.
COSMOLOGY_POINTS = 2**17 + 1
TIME_POINTS = 2**16 + 1
# One entry per 0.004 dex in log10(mu*v**3), endpoints included.
LOG_EXPOSURE_MIN, LOG_EXPOSURE_MAX = -18, 10
EXPOSURE_POINTS = (LOG_EXPOSURE_MAX - LOG_EXPOSURE_MIN) * 250 + 1
# The C++ inverse lookup reads 512 subdivisions of each dyadic interval.
QUANTILE_SUBDIVISIONS = 512


def formation_grid(
    shape: Shape, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, PchipInterpolator]:
    """Map the emergence rate to a uniform conformal-time grid."""
    scale, age, eta = cosmology(COSMOLOGY_POINTS)
    start_eta = float(PchipInterpolator(age, eta)(shape.start))
    extent = eta[-1] - start_eta
    u = np.linspace(0, extent, n)
    a = PchipInterpolator(eta, scale)(start_eta + u)
    t = PchipInterpolator(eta, age)(start_eta + u)
    t[0], t[-1] = shape.start, age[-1]
    h = raw(t, shape) / raw(t[-1], shape)[0]
    formation = PchipInterpolator(u, h * a)
    return u, t, h, extent, formation


def cell_moments(
    u: np.ndarray, extent: float, formation: PchipInterpolator
) -> tuple[np.ndarray, np.ndarray, float, float, float, PchipInterpolator]:
    """Integrate the first four backward-cone moments with positive cell weights."""
    n = len(u)
    spacing = extent / (n - 1)
    unit, weights = legendre_unit(6)
    nodes = u[:-1, None] + spacing * unit
    density = np.maximum(formation(nodes), 0)
    cell_mass = spacing * weights * density
    # moments[k,i] = integral g(b)(u_i-b)^k db, with g=h*a.
    moments = np.zeros((4, n))
    for k in range(4):
        increments = np.sum(cell_mass * (spacing * (1 - unit)) ** k, axis=1)
        for j in range(k):
            increments += comb(k, j) * spacing ** (k - j) * moments[j, :-1]
        moments[k, 1:] = np.cumsum(increments)
    measure = np.sum(cell_mass * (extent - nodes) ** 3, axis=1)
    light_mass = moments[3, -1]
    if not (abs(measure.sum() / light_mass - 1) < 2e-11):
        raise ValueError("Light-cone cell weights do not match the integrated mass")
    S = FOUR_PI_3 * light_mass
    H = moments[0, -1]
    moments /= light_mass
    exposure = PchipInterpolator(u, moments[3])
    return measure, moments, light_mass, S, H, exposure


def exposure_table(
    extent: float, formation: PchipInterpolator, exposure: PchipInterpolator, light_mass: float, H: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tabulate the claimed, surviving and light-cone measures on a log grid."""
    # Continuous velocity and intensity lookups are smooth in log10(mu*v^3).
    panels = 256
    x, w = legendre_unit(24)
    qnodes = (extent / panels) * (np.arange(panels)[:, None] + x)
    qweights = ((extent / panels) * np.maximum(formation(qnodes), 0) * w).ravel()
    qnodes = qnodes.ravel()
    light_weights = qweights * (extent - qnodes) ** 3 / light_mass
    B = np.maximum(exposure(qnodes), 0)
    if not (max(abs(light_weights.sum() - 1), abs(qweights.sum() / H - 1)) < 5e-8):
        raise ValueError("Quadrature weights are not normalized")
    logz = np.linspace(LOG_EXPOSURE_MIN, LOG_EXPOSURE_MAX, EXPOSURE_POINTS)
    values = []
    for group in np.array_split(logz, 110):
        optical_depth = (10.0**group)[:, None] * B
        unclaimed = np.exp(-optical_depth)
        values.append(
            np.stack(
                (unclaimed @ qweights, (-np.expm1(-optical_depth)) @ qweights, unclaimed @ light_weights),
                axis=-1,
            )
        )
    D, C, f = np.vstack(values).T
    if not (np.all(D > 0) and np.all(C > 0) and np.all(f > 0)):
        raise ValueError("Expected positive surviving, claimed and light-cone measures")
    if not (np.max(np.abs((C + D) / H - 1)) < 5e-8):
        raise ValueError("Claimed and unclaimed masses do not sum to the total")
    return logz, D, C, f, B, light_weights


def inverse_table(u: np.ndarray, measure: np.ndarray, extent: float) -> np.ndarray:
    """Invert both tails to retain resolution near the present day."""
    subdivisions = QUANTILE_SUBDIVISIONS
    levels = np.r_[
        np.concatenate([np.ldexp(1 + np.arange(subdivisions) / subdivisions, e) for e in range(-72, -1)]), 0.5
    ]
    left = np.r_[0, np.cumsum(measure)]
    right = np.r_[0, np.cumsum(measure[::-1])]
    inverse = []
    for probabilities, coords in ((left, u), (right, u[::-1])):
        probabilities = probabilities / probabilities[-1]
        keep = np.r_[True, np.diff(probabilities) > 0]
        inverse.append(PchipInterpolator(probabilities[keep], 0.5 * coords[keep])(levels))
    return np.r_[extent, extent / 2, 0.0, 0.0, *inverse].astype("<f8")


def prepare(shape: Shape, directory: Path, n: int = TIME_POINTS) -> dict[str, float]:
    """Write validated lookup tables and return diagnostic quantities for a shape."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    u, t, h, extent, formation = formation_grid(shape, n)
    measure, moments, light_mass, S, H, exposure = cell_moments(u, extent, formation)
    logz, D, C, f, B, light_weights = exposure_table(extent, formation, exposure, light_mass, H)
    inverse = inverse_table(u, measure, extent)
    np.savez(directory / "geometry.npz", logz=logz, logD=np.log(D), logC=np.log(C), logf=np.log(f), S=S, H=H)
    # The spatial engine needs all four backward-cone moments and light-cone time quantiles.
    np.r_[float(n - 1), extent, moments.T.ravel(), float(len(logz)), logz[0], logz[-1], np.log(f)].astype(
        "<f8"
    ).tofile(directory / "cosmology.bin")
    inverse.tofile(directory / "inverse.bin")
    z = 1e10 / 8
    K = float(1e10 * np.dot(np.exp(-z * B), light_weights))
    diagnostics = dict(
        t0=float(t[-1]),
        S=S,
        H=H,
        eta_span_Gly=extent,
        mean_launches=K,
        t_start=shape.start,
        h_start=h[0],
        first_dense_time_Gyr=float(np.interp(1 / z, moments[3], t)),
    )
    (directory / "geometry.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    return diagnostics
