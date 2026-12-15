"""Eight essay shapes and three retained exploratory definitions.

The eight public analysis keys are listed in analysis/common.py."""

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.special import expit, hyp1f1, roots_legendre

# Median of Cook's truncated 5 * 10**X sampler in Gyr, X exponential
# with scale 0.71. See CALCULATIONS.md for the source and the printed alternative.
MAX_LIFETIME = 15.36995679983271
HARD_WAIT = 1e10
EXTRA_WAIT = np.sqrt(0.45)
HABIT_ANCHOR = 0.99
# Geometric midpoint of Cook's early habitability prior.
EARLY_HABITABILITY_GEOMEAN = np.sqrt(1e-10 * HABIT_ANCHOR)
# Fixed calibration date in Cook's habitability curve, independent of the
# present cosmic age computed in geometry.cosmology().
COOK_CALIBRATION_AGE_GYR = 13.787


@dataclass(frozen=True)
class Shape:
    key: str
    label: str
    family: str
    start: float
    steps: int = 0
    clock: float = 0.0


SHAPES = (
    Shape("constant", "Constant from 5 Gyr", "power", 5, 1),
    Shape("linear", "Linear from 5 Gyr", "power", 5, 2),
    Shape("cook1", "Cook, 1 hard step, clocks from 5 Gyr", "cook", 5, 1, 5),
    Shape("cook_clipped", "Cook, emergence clipped before 5 Gyr", "cook", 5, 2, 0),
    Shape("cook", "Cook benchmark", "cook", 5, 2, 5),
    Shape("hanson", "Hanson et al. benchmark", "power", 5, 6),
    Shape("cook4", "Cook, 4 hard steps, clocks from 5 Gyr", "cook", 5, 4, 5),
    Shape("olson", "Olson benchmark", "olson", 4.5),
    Shape("hanson12", "Hanson et al., 12 hard steps", "power", 5, 12),
    Shape("hanson_undelayed", "Hanson et al., no 5-Gyr delay", "power", 0, 6),
    Shape("cook_unadjusted", "Cook, no 5-Gyr adjustment", "cook", 0, 2, 0),
)
BY_KEY = {s.key: s for s in SHAPES}


@cache
def legendre_unit(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Map Gauss–Legendre nodes and weights to the unit interval."""
    x, w = roots_legendre(order)
    nodes, weights = (1 + x) / 2, w / 2
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def evolutionary_density(age: np.ndarray, steps: int) -> np.ndarray:
    """Erlang(n, H) plus Exp(D) density up to an age-independent factor."""
    lam = 1 / EXTRA_WAIT - 1 / HARD_WAIT
    z = lam * age
    if steps == 1:
        kernel = -np.expm1(-z)
    elif steps == 2:
        kernel = z + np.expm1(-z)
        small = z < 0.001
        zs = z[small]
        kernel[small] = zs**2 * (0.5 + zs * (-1 / 6 + zs * (1 / 24 - zs / 120)))
    else:
        # Positive hypergeometric integral, also stable arbitrarily close to zero.
        kernel = age**steps * hyp1f1(1, steps + 1, -z)
    return np.exp(-age / HARD_WAIT) * kernel


def cook_raw(time: np.ndarray, shape: Shape, order: int = 40) -> np.ndarray:
    """Integrate the evolutionary delay density over formation times and apply habitability."""
    time = np.asarray(time, dtype=float)
    nodes, weights = legendre_unit(order)
    upper = np.sqrt(np.minimum(np.maximum(time, 0), MAX_LIFETIME))[..., None]
    elapsed = np.maximum(time - shape.clock, 0)[..., None]
    split = np.minimum(upper, np.sqrt(elapsed))
    integrated = np.zeros_like(time)
    for lo, hi in ((0, split), (split, upper)):
        root_age = lo + (hi - lo) * nodes
        age = root_age**2
        formation = np.maximum(time[..., None] - age, 0)
        kernel = evolutionary_density(np.minimum(elapsed, age), shape.steps)
        density = formation**3 * np.exp(-formation / 4) * kernel * (1 - root_age / np.sqrt(MAX_LIFETIME))
        integrated += np.sum(2 * root_age * (hi - lo) * weights * density, axis=-1)
    return integrated * cook_habitability(time)


def cook_habitability(time: float | np.ndarray) -> float | np.ndarray:
    """Normalized habitability factor at the cosmic date of appearance, in Gyr."""
    upper_logit = np.log(HABIT_ANCHOR / EARLY_HABITABILITY_GEOMEAN - 1)
    lower_logit = np.log(1 / HABIT_ANCHOR - 1)
    return np.minimum(
        1, expit((upper_logit - lower_logit) * time / COOK_CALIBRATION_AGE_GYR - upper_logit) / HABIT_ANCHOR
    )


def star_mass(time: np.ndarray) -> np.ndarray:
    """Olson star-formation rate integrated from the Big Bang."""
    time = np.maximum(time, 0)
    k = np.log(10)
    d = k / (13.75 - 3)
    x = k * np.minimum(time, 3)
    phi = x + (x - 1) * np.expm1(x)
    y = np.where(x < 0.025, x, 0)
    series = (
        y * y * (0.5 + y * (1 / 3 + y * (1 / 8 + y * (1 / 30 + y * (1 / 144 + y * (1 / 840 + y / 5760))))))
    )
    return np.where(x < 0.025, series, phi) / (3000 * k * k) - np.expm1(-d * np.maximum(time - 3, 0)) / d


def raw(time: float | np.ndarray, shape: Shape) -> np.ndarray:
    """Evaluate an unnormalized emergence curve with zero weight before its onset."""
    time = np.atleast_1d(np.asarray(time, dtype=float))
    if shape.family == "cook":
        value = np.concatenate(
            [cook_raw(part, shape) for part in np.array_split(time, max(1, (len(time) + 4095) // 4096))]
        )
    elif shape.family == "power":
        value = np.maximum(time - shape.start, 0) ** (shape.steps - 1)
    elif shape.family == "olson":
        value = 0.5 * (star_mass(time - 4.5) ** 2 - star_mass(time - 6) ** 2)
    else:
        raise ValueError(f"Unknown emergence family {shape.family!r} for {shape.key!r}")
    return np.where(time >= shape.start, value, 0)
