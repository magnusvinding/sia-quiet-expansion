"""Constraints shared by the fixed-speed and standalone Cook quadratures."""

import numpy as np
from scipy.optimize import isotonic_regression


def poisson_bins(mu: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Integrate the no-blocking probability over each quiet-fraction bin."""
    m = mu[:, None]
    return np.exp(-m * (1 - edges[1:])) * (-np.expm1(-m * np.diff(edges))) / m


def _redistribute(bins: np.ndarray, floor: np.ndarray, ceiling: np.ndarray) -> np.ndarray:
    """Keep the original row sum, or the nearest feasible sum, after clipping."""
    target = np.clip(bins.sum(axis=1), floor.sum(axis=1), ceiling.sum(axis=1))
    result = np.clip(bins, floor, ceiling)
    # Each pass either reaches the target or brings another bin to its limit.
    # Do not redistribute roundoff into a tiny tail if only that bin is free.
    for _ in range(bins.shape[1]):
        delta = target - result.sum(axis=1)
        active = np.abs(delta) > 4 * np.finfo(float).eps * target
        if not active.any():
            break
        change = delta[active, None]
        current = result[active]
        limit = np.where(change > 0, ceiling[active], floor[active])
        weights = np.where(current != limit, current, 0)
        # If only zero bins can grow, use their remaining capacity as weights.
        empty = ~weights.any(axis=1)
        weights[empty] = limit[empty] - current[empty]
        weights /= weights.sum(axis=1, keepdims=True)
        result[active] = np.clip(current + change * weights, floor[active], ceiling[active])
    return result


def bounded_bins(bins: np.ndarray, mu: np.ndarray, mean: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Constrain the bin integrals and keep their average likelihoods nondecreasing in q."""
    width = np.diff(edges)
    poisson = poisson_bins(mu, edges)
    # Convexity in K gives E[q**K] >= q**E[K]. Integrate the right side
    # analytically, using a log ratio to keep the narrowest bins accurate.
    b = edges[1:]
    power = mean[:, None] + 1
    with np.errstate(divide="ignore"):  # log(0) = -inf in the first bin
        jensen = b**power * (-np.expm1(power * np.log1p(-width / b))) / power
    floor = np.minimum(width, np.maximum(poisson, jensen))

    # Write s=1-q. K=0 iff N=0, so q**K <= 1-s on every nonempty history.
    # Taylor's upper bound is 1-K*s+K*(K-1)*s**2/2; K<=N and E[N*(N-1)]=mu**2.
    s0, s1 = 1 - edges[1:], 1 - edges[:-1]
    first = (s0 + s1) / 2
    second = (s0**2 + s0 * s1 + s1**2) / 3
    upper = np.minimum(
        1 + np.expm1(-mu[:, None]) * first,
        1 - mean[:, None] * first + 0.5 * mu[:, None] ** 2 * second,
    )
    # q**K is nondecreasing, so every upper bound on a bin average also
    # applies to all earlier bins. The lower bounds are already nondecreasing.
    upper = np.minimum.accumulate(upper[:, ::-1], axis=1)[:, ::-1]
    ceiling = np.maximum(floor, width * upper)
    result = _redistribute(bins, floor, ceiling)

    # Pool any remaining reversals. Width weighting preserves the integral,
    # and pooling between ordered bounds keeps each average within its bounds.
    averages = result / width
    for i in np.flatnonzero((np.diff(averages, axis=1) < 0).any(axis=1)):
        pooled = isotonic_regression(averages[i], weights=width).x
        result[i] = np.clip(pooled * width, floor[i], ceiling[i])
    return result
