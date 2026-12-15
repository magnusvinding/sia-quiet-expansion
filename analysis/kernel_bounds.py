"""Constraints shared by the fixed-speed and standalone Cook quadratures."""

import numpy as np


def poisson_bins(mu: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Integrate the no-blocking probability over each quiet-fraction bin."""
    m = mu[:, None]
    return np.exp(-m * (1 - edges[1:])) * (-np.expm1(-m * np.diff(edges))) / m


def bounded_bins(bins: np.ndarray, mu: np.ndarray, mean: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Enforce both lower bounds while retaining the Poisson-bounded row totals when feasible."""
    width = np.diff(edges)
    poisson = poisson_bins(mu, edges)
    result = np.clip(bins, poisson, width)
    # Convexity in K gives E[q**K] >= q**E[K]. Integrate the right side
    # analytically, using a log ratio to keep the narrowest bins accurate.
    b = edges[1:]
    power = mean[:, None] + 1
    with np.errstate(divide="ignore"):  # log(0) = -inf in the first bin
        jensen = b**power * (-np.expm1(power * np.log1p(-width / b))) / power
    floor = np.minimum(width, np.maximum(poisson, jensen))

    # Raise deficient bins and fund the increase by a common fractional
    # reduction of bins still above their floors. Each pass fixes at least
    # one more bin. If the total is too small, use the sum of the floors.
    for _ in range(len(width)):
        deficit = np.maximum(floor - result, 0).sum(axis=1)
        if not deficit.any():
            break
        free = np.where(result > floor, result, 0)
        available = free.sum(axis=1)
        fraction = np.divide(deficit, available, out=np.zeros_like(deficit), where=available > 0)
        result = np.maximum(result, floor) - free * np.minimum(fraction, 1)[:, None]
    return np.maximum(result, floor)
