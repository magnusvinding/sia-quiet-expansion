"""Monotone, local inversion of a paired control-variate CDF."""

import numpy as np
from scipy.optimize import isotonic_regression


def project(values, weights):
    """Weighted least-squares projection onto nondecreasing probabilities."""
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite cumulative probability")
    return np.clip(isotonic_regression(values, weights=weights).x, 0., 1.)


def inverse(grid, cdf, probability, discrete):
    """First crossing of a monotone CDF, preserving jumps and flat stretches."""
    if np.any(np.diff(cdf) < 0):
        raise ValueError("Expected a nondecreasing CDF")
    if not cdf[0] < probability <= cdf[-1]:
        raise ArithmeticError("Quantile outside the fitted interval")
    i = np.searchsorted(cdf, probability, side="left")
    if discrete:
        return int(grid[i])
    fraction = (probability - cdf[i - 1]) / (cdf[i] - cdf[i - 1])
    return grid[i - 1] + fraction * (grid[i] - grid[i - 1])


def grid_points(anchor, discrete, axis, actual, proxy, scale):
    """Use every integer, or both sides of each date jump with spacing weights."""
    if discrete:
        radius = max(16, 8 * np.sqrt(anchor)) * scale
        grid = np.arange(max(0, np.floor(anchor - radius)), np.ceil(anchor + radius) + 1)
        return grid, grid, np.ones_like(grid)
    # Sample each continuous segment of the proxy histogram and its boundaries.
    # Repeating each interior knot lets the CDF jump at the exact simulated date.
    radius = 0.045 * scale
    lower, upper = max(axis[0], anchor - radius), min(axis[-1], anchor + radius)
    knots = np.concatenate((axis, actual, proxy))
    points = np.unique(np.r_[np.linspace(lower, upper, 4097), knots[(lower < knots) & (knots < upper)]])
    grid = np.repeat(points, 2)[1:-1]
    query = grid.copy()
    query[1::2] = np.nextafter(query[1::2], -np.inf)
    return grid, query, np.repeat(np.diff(points), 2)


def save_groups(path, histograms, targets, specs):
    """Retain the eight group CDFs only where the second stage needs them.

    These are cumulative sums of unnormalized histogram masses. The final
    column carries the total, including both tails outside the local window.
    """
    data = {}
    for j in range(2):
        for metric in (1, 2):
            lo, hi, log = specs[metric]
            h = histograms[:, j, metric]
            axis = np.linspace(lo, hi, h.shape[1] + 1)
            cdf = np.column_stack((np.zeros(len(h)), h.cumsum(axis=1)))
            for ip, anchor in enumerate(targets[j, metric]):
                grid, _, _ = grid_points(anchor, log, axis, [], [], 2.)
                endpoints = grid[[0, -1]]
                if log:
                    endpoints = np.log10(endpoints + 0.5)
                left, right = np.searchsorted(axis, endpoints)
                keep = np.r_[np.arange(max(0, left - 1), min(len(axis), right + 1)), len(axis) - 1]
                data[f"groups_{j}_{metric}_{ip}"] = np.vstack((axis[keep], cdf[:, keep]))
    np.savez_compressed(path, **data)


def jackknife(deleted):
    """Delete-one-group standard error after nonlinear inversion."""
    return np.sqrt((len(deleted) - 1) * np.mean((deleted - deleted.mean()) ** 2))


def histogram_error(saved, coordinate, base, correction, grid, spacing, probability, discrete):
    """Re-estimate both the proxy CDF and the normalization for each deletion."""
    axis, groups = saved[0, :-1], saved[1:]
    if coordinate[0] < axis[0] or coordinate[-1] > axis[-1]:
        raise ArithmeticError("Histogram jackknife lies outside its saved support")
    total = groups.sum(axis=0)
    reconstructed = np.interp(coordinate, axis, total[:-1] / total[-1])
    if len(groups) != 8 or not np.allclose(reconstructed, base, rtol=0, atol=1e-10):
        raise ValueError("Histogram groups do not match the first-stage CDF")
    estimates = []
    for group in groups:
        remaining = total - group
        proxy = np.interp(coordinate, axis, remaining[:-1] / remaining[-1])
        # Each batch contributes equally. The denominator is also present
        # in the importance-weighted correction. Hold its proposal fixed.
        ratio = (len(groups) - 1) / len(groups) * total[-1] / remaining[-1]
        fit = project(proxy + correction * ratio, spacing)
        estimates.append(inverse(grid, fit, probability, discrete))
    return jackknife(np.array(estimates))


def fit_quantile(anchor, discrete, axis, base_cdf, probability, actual, proxy, weight, rep, *, scale=1., saved=None):
    """Project before inversion. Keep whole balanced replicates together in resampling."""
    groups, sizes = np.unique(rep, return_counts=True)
    if len(groups) < 2 or np.any(sizes != sizes[0]):
        raise ValueError("Expected at least two equally sized independent replicates")
    # Start from the proposal target, independent of the realized histories.
    # Widen only if a split or a deliberately small run has no crossing.
    for attempt in range(12):
        grid, query, spacing = grid_points(anchor, discrete, axis, actual, proxy, scale * 2**attempt)
        coordinate = np.log10(grid + 0.5) if discrete else grid
        base = np.interp(coordinate, axis, base_cdf)
        # Tabulate paired differences as a sum of signed steps. The half-count
        # shift applies to the continuous proxy only. Zero-weight draws stay
        # in the denominator of each independent estimate.
        start = np.searchsorted(query, actual)
        stop = np.searchsorted(query + 0.5 if discrete else query, proxy)
        delta = np.empty((len(groups), len(grid)))
        for i, group in enumerate(groups):
            mask = rep == group
            jumps = np.bincount(start[mask], weights=weight[mask], minlength=len(grid) + 1)
            jumps -= np.bincount(stop[mask], weights=weight[mask], minlength=len(grid) + 1)
            delta[i] = np.cumsum(jumps[:-1]) / sizes[i]

        def invert(change, grid=grid, base=base, spacing=spacing):
            return inverse(grid, project(base + change, spacing), probability, discrete)

        total = delta.sum(axis=0)
        n = len(groups)
        try:
            estimate = invert(total / n)
            even, odd = (invert(delta[groups % 2 == i].mean(axis=0)) for i in (0, 1))
            deleted = np.array([invert((total - row) / (n - 1)) for row in delta])
        except ArithmeticError:
            continue
        histogram_se = None
        if saved is not None:
            histogram_se = histogram_error(saved, coordinate, base, total / n, grid, spacing, probability, discrete)
        return estimate, even, odd, jackknife(deleted), scale * 2**attempt, histogram_se
    raise ArithmeticError("Insufficient data to bracket the realized quantile")


def positive_tail(anchor, axis, base_cdf, probability, predicted, realized, weight, *, width=8):
    """Independent post-stratified check using nonnegative weights throughout.

    Split the proxy window into sqrt(anchor)-wide cells. Preserve each cell's
    probability, distributing it over the realized counts in the broad run.
    Proxy mass beyond the window is held fixed on its original side.
    """
    boundaries = anchor + np.arange(-width, width + 1) * np.sqrt(anchor)
    cdf = np.interp(np.log10(boundaries), axis, base_cdf)
    if np.any(np.diff(cdf) < 0) or not cdf[0] < probability < cdf[-1]:
        raise ArithmeticError("Invalid proxy masses for positive tail check")
    cell = np.searchsorted(boundaries, predicted, side="right") - 1
    mass = np.zeros_like(weight)
    for i, target_mass in enumerate(np.diff(cdf)):
        use = cell == i
        total = weight[use].sum()
        if total <= 0 or np.any(weight[use] < 0):
            raise ArithmeticError("Missing or negative broad-proposal weight")
        mass[use] = target_mass * weight[use] / total
    order = np.argsort(realized)
    crossing = np.searchsorted(np.cumsum(mass[order]), probability - cdf[0])
    estimate = int(realized[order[crossing]])
    if not boundaries[0] < estimate < boundaries[-1]:
        raise ArithmeticError("Post-stratified estimate outside the check window")
    return estimate
