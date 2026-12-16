"""Constraints shared by the fixed-speed and standalone Cook quadratures."""

import numpy as np


def poisson_bins(mu: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Integrate the no-blocking probability over each quiet-fraction bin."""
    m = mu[:, None]
    return np.exp(-m * (1 - edges[1:])) * (-np.expm1(-m * np.diff(edges))) / m


def bounded_bins(bins: np.ndarray, mu: np.ndarray, mean: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Constrain each bin, preserving the independently fitted total whenever feasible."""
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
    result = np.maximum(result, floor)
    # Write s=1-q. K=0 iff N=0, so q**K <= 1-s on every nonempty history.
    # Taylor's upper bound is 1-K*s+K*(K-1)*s**2/2; K<=N and E[N*(N-1)]=mu**2.
    s0, s1 = 1 - edges[1:], 1 - edges[:-1]
    first = (s0 + s1) / 2
    second = (s0**2 + s0 * s1 + s1**2) / 3
    ceiling = width * np.minimum(
        1 + np.expm1(-mu[:, None]) * first,
        1 - mean[:, None] * first + 0.5 * mu[:, None] ** 2 * second,
    )
    # At tiny mu the two analytic bounds can coincide to floating-point precision.
    ceiling = np.maximum(floor, ceiling)
    excess = np.maximum(result - ceiling, 0).sum(axis=1)
    result = np.minimum(result, ceiling)
    for _ in range(len(width)):
        if not excess.any():
            break
        room = ceiling - result
        weights = np.where(room > 0, result, 0)
        weights = np.where(weights.sum(axis=1, keepdims=True) > 0, weights, room)
        total = weights.sum(axis=1)
        shares = np.divide(weights, total[:, None], out=np.zeros_like(weights), where=total[:, None] > 0)
        increase = np.minimum(room, shares * excess[:, None])
        result = np.minimum(result + increase, ceiling)
        excess = np.maximum(excess - increase.sum(axis=1), 0)
    return result
