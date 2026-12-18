"""Check small-q occupancy from the retained first-origin and tempered histories."""

from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

SMALL_Q_EDGES = (0.0001, 0.01, 0.05, 0.1, 0.5, 0.9, 0.99, 1.0)
SMALL_Q_ABUNDANCES = (100.0, 1000.0, 10000.0)


def normalizer_nodes(series: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pool normalizing constants on a common schedule before taking logarithms."""
    # Pilots used adaptive schedules at mu=100. Combine at common log-q via
    # interpolation, taking the arithmetic mean of the normalizers.
    grid = np.unique(np.concatenate([np.log(s[:, 1]) for s in series]))
    grid = grid[(grid >= max(np.log(s[-1, 1]) for s in series)) & (grid <= 0)]
    logs = [np.interp(grid, np.log(s[::-1, 1]), s[::-1, 2]) for s in series]
    return grid, logsumexp(logs, axis=0) - np.log(len(series))


def extended_log_normalizer(directory: Path, originals: list[np.ndarray]) -> float:
    """Pool the two fixed-schedule estimates of S(0.0001) on the linear scale."""
    if len(originals) != 2:
        raise ValueError("Expected two original mu=10000 histories")
    log_s = []
    for i, original in enumerate(originals):
        path = directory / f"extended10000_{i}.tsv"
        with path.open(encoding="utf-8") as stream:
            if stream.readline().split() != ["beta", "q", "logS", "meanK", "meanN", "P_J", "ESS"]:
                raise ValueError(f"{path.name}: unexpected sampler columns")
            run = np.loadtxt(stream, ndmin=2)
        if run.shape != (len(original) + 48, 7) or not np.isfinite(run).all():
            raise ValueError(f"{path.name}: incomplete or nonfinite history")
        # These are continuations of the original seeds, not two extra replicates.
        if not np.array_equal(run[: len(original)], original):
            raise ValueError(f"{path.name}: history differs from the original through q=0.01")
        tail = run[len(original) :]
        beta = np.linspace(-np.log(0.01), -np.log(0.0001), 49)[1:]
        if not (
            np.allclose(tail[:, 0], beta, rtol=1e-12, atol=0)
            and np.allclose(tail[:, 1], np.exp(-beta), rtol=1e-12, atol=0)
            and (np.diff(run[:, 2]) <= 0).all()
        ):
            raise ValueError(f"{path.name}: invalid schedule or logS through q=0.0001")
        log_s.append(run[-1, 2])
    return logsumexp(log_s) - np.log(len(log_s))


def outside_log_weight(mu: float, hist: dict[str, np.ndarray], path: Path) -> Callable[[float], float]:
    """Return the outside-weight estimator for one of the three low-q checks."""
    if mu == 100:
        # Direct unoccupied histories sampled under an unoccupied-cone proposal.
        # At small q, the zero-origin contribution is analytic.
        def direct(logq: float) -> float:
            k, _, _, n, w, _ = hist["shell100low" if logq < np.log(0.16) else "shell100half"].T
            if logq >= np.log(0.65):
                k, _, n = hist["shell100high"].T
                return -mu / 8 + logsumexp(np.log(n) + k * logq) - np.log(n.sum())
            return np.logaddexp(-mu, logsumexp(np.log(w) + k * logq) - np.log(n.sum()))

        return direct
    if mu == 1000:
        bx, lb = normalizer_nodes([np.loadtxt(path / "shell1000.tsv", skiprows=1, encoding="utf-8")])

        def tempered(logq: float) -> float:
            i = min(len(bx) - 1, int(np.searchsorted(bx, logq)))
            return lb[i]

        return tempered
    return lambda logq: -mu / 8


def checks(path: Path, output: Path, extended_path: Path) -> pd.DataFrame:
    """Compare low-q occupancy estimates with direct histories and slope extrapolations."""
    with np.load(path / "history_summaries.npz") as archive:
        hist = dict(archive)
    records = []
    for mu in SMALL_Q_ABUNDANCES:
        label = int(mu)
        prefix = "prod100" if mu == 100 else f"fixed{label}"
        count = {100: 6, 1000: 4, 10000: 2}[label]
        series = [np.loadtxt(path / f"{prefix}_{i}.tsv", skiprows=1, encoding="utf-8") for i in range(count)]
        x, ls = normalizer_nodes(series)
        # In log q, the exact log normalizer is convex with derivative
        # E_q[K]. Use the tangent at q=.01 without choosing a slope based
        # on which noisy estimate gives the stronger occupancy result.
        first, second = np.log([0.01, 0.05])
        log1 = np.interp(first, x, ls)
        final = np.array([run[-1] for run in series])
        if not np.allclose(final[:, 1], 0.01, rtol=1e-12, atol=0):
            raise ValueError(f"Expected all runs at mu={mu} to end at q=0.01")
        lognorm = logsumexp(final[:, 2])
        tilted_mean = np.dot(np.exp(final[:, 2] - lognorm), final[:, 3])
        # Stress test with the larger slope. Below the endpoint a steeper
        # line reduces the denominator, raising the outside estimate.
        secant = (np.interp(second, x, ls) - log1) / (second - first)
        slopes = np.array([tilted_mean, max(tilted_mean, secant)])
        shell = outside_log_weight(mu, hist, path)

        for a, b in pairwise(SMALL_Q_EDGES):
            upper = np.full(2, -np.inf)
            pts = np.linspace(np.log(a), np.log(b), 129)
            for lo, hi in zip(pts[:-1], pts[1:], strict=True):
                # Use monotonicity across the small interval. All inputs except
                # the analytic void weight are finite-sample estimates.
                lower = (
                    log1 + (lo - first) * slopes
                    if lo < first
                    else ls[max(0, np.searchsorted(x, lo, side="right") - 1)]
                )
                upper = np.maximum(upper, np.minimum(0.0, shell(hi) - lower))
            tangent, conservative = upper
            estimate = tangent
            method = "tangent extrapolation" if a < 0.01 else "tempered histories"
            if mu == 10000 and a == 0.0001:
                # S(q) increases with q. The void numerator is at most
                # exp(-mu*v^3) throughout this interval, so its left endpoint
                # suffices for the denominator. Keep both extrapolations for comparison.
                log_s = extended_log_normalizer(extended_path, series)
                estimate = min(0.0, -mu / 8 - log_s)
                method = "extended tempered histories"
            records.append([label, a, b, estimate, -np.expm1(estimate), conservative, tangent, method])
    estimates = pd.DataFrame(
        records,
        columns=[
            "mu",
            "q_min",
            "q_max",
            "ln_outside_probability_upper_estimate",
            "inside_probability_lower_estimate",
            "ln_outside_upper_steeper_slope",
            "ln_outside_upper_tangent",
            "method",
        ],
    )
    estimates.to_csv(output / "hanson_small_q_checks.csv", index=False)
    return estimates


def high_abundance(output: Path) -> None:
    """Independent change-of-measure bound for the high-mu occupancy statement.

    Use a proposal that changes the candidate intensity only where a launch
    would be accepted. Its accepted process has the same law as a deterministic
    time-scaled candidate rate m(t)*lambda at all locations. For the latter
    law the probability of remaining unreached is an analytic Poisson void.
    Jensen/change of measure gives -log E[q^K] <= E[-K log q + log(dQ/dP)].
    The conditional intensity entropy adds m*log(m)-m+1 per base intensity
    while unreached. The outside numerator never exceeds exp(-mu*v^3).
    Holding q and the proposal fixed, the cost divided by mu decreases
    with mu: its integrand is a positive factor times exp(-mu*cone).
    A negative log bound at mu=50,000 thus extends to every larger mu.
    Increasing q also improves the bound, since q^K increases there.
    """
    from scipy.integrate import cumulative_trapezoid, simpson
    from scipy.interpolate import PchipInterpolator

    from .common import cosmology

    _, time, eta = cosmology(65537)
    q = 0.0001

    def integrate(mu: float, resolution: int) -> float:
        # Split at the only jump so each quadrature sees a smooth integrand.
        onset, split = 5.0, 5.47
        left = np.linspace(onset, split, resolution // 4 + 1)
        right = np.linspace(split, time[-1], resolution + 1)
        t = np.r_[left, right[1:]]
        z = PchipInterpolator(time, eta)(t)
        r = eta[-1] - z
        z = z - z[0]
        h = ((t - onset) / (time[-1] - onset)) ** 5
        f = h * r**3
        cut = len(left) - 1
        S = simpson(f[: cut + 1], x=left) + simpson(f[cut:], x=right)
        moment = []
        for j in range(4):
            a = cumulative_trapezoid(1300 * h[: cut + 1] * z[: cut + 1] ** j, left, initial=0)
            b = cumulative_trapezoid(0.003 * h[cut:] * z[cut:] ** j, right, initial=0) + a[-1]
            moment.append(np.r_[a, b[1:]])
        cone = np.maximum(
            0, (z**3 * moment[0] - 3 * z * z * moment[1] + 3 * z * moment[2] - moment[3]) / (8 * S)
        )
        u = f * np.exp(-mu * cone) / S

        def factor(m: float) -> float:
            return m * np.log(m / q) - m + 1

        cost = mu * (factor(1300) * simpson(u[: cut + 1], x=left) + factor(0.003) * simpson(u[cut:], x=right))
        return cost - mu / 8

    rows = []
    for mu in (5e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10):
        coarse, fine = (integrate(mu, n) for n in (4096, 16384))
        rows.append((mu, q, fine, abs(fine - coarse)))
    pd.DataFrame(
        rows, columns=["mu", "q_min", "ln_outside_probability_upper", "absolute_quadrature_change"]
    ).to_csv(output / "hanson_high_abundance_occupancy_bound.csv", index=False)
