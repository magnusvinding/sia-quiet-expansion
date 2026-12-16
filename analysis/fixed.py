"""Integrate the 0.5c launch histories over q, p and the emergence priors."""

import argparse
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import roots_legendre
from scipy.stats import poisson

if not TYPE_CHECKING and __spec__ is None:  # Also support python analysis/fixed.py
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .common import (
    LN10,
    MAIN,
    PRIORS,
    Q_EDGES,
    Q_PRIORS,
    ROOT,
    history_archive,
    launch_geometry,
    prior_density,
    prior_tail,
)
from .joint_bins import UNRESOLVED_FROM, unresolved_mu_bins
from .kernel_bounds import bounded_bins
from .kernel_bounds import poisson_bins as poisson_bins
from .paths import clear_reports, output_directory

if TYPE_CHECKING or (__spec__ is not None and __spec__.parent == "analysis"):
    from original.grid_batches import OLSON_STRATA, check_olson_strata, read_cook_shell
    from original.hanson_grid.analysis import likelihood_core as hanson
else:
    from ..original.grid_batches import OLSON_STRATA, check_olson_strata, read_cook_shell
    from ..original.hanson_grid.analysis import likelihood_core as hanson

INTERVALS = list(zip(Q_EDGES[:-1], Q_EDGES[1:], strict=True))
WIDTH = np.diff(Q_EDGES)
# Keeps log interpolation finite. Floor-sensitive tails are never reported as estimates.
INTERPOLATION_FLOOR = 1e-300


Kernel = Callable[[np.ndarray], np.ndarray]


def history_bins(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each K, integral of q**K over each bin and derivative with respect to K."""
    k = np.asarray(k, dtype=float)
    bins = np.stack([hanson.g(k, a, b) for a, b in INTERVALS], axis=-1)
    slopes = np.stack([hanson.dg(k, a, b) for a, b in INTERVALS], axis=-1)
    return bins, slopes


def positive_interpolator(x: np.ndarray, integrated_bins: np.ndarray, all_q: np.ndarray) -> Kernel:
    """Interpolate positive bin weights while preserving the separately fitted total."""
    total = PchipInterpolator(x, np.log(all_q))
    fractions = PchipInterpolator(
        x, np.log(np.maximum(integrated_bins / all_q[:, None], INTERPOLATION_FLOOR)), axis=0
    )

    def evaluate(y: np.ndarray) -> np.ndarray:
        f = np.exp(fractions(y))
        return np.exp(total(y))[:, None] * f / f.sum(axis=1)[:, None]

    return evaluate


def olson_launch_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match the Olson histograms to unique diagnostics by mu, independent of file order."""
    folder = ROOT / "original/olson_grid/results"
    direct = pd.read_csv(folder / "launch_histories.csv")
    diag = pd.read_csv(folder / "launch_diagnostics.csv").set_index("mu").sort_index()
    if not diag.index.is_unique:
        raise ValueError("Duplicate Olson diagnostic mu")
    for mu_values in (direct.mu.to_numpy(), diag.index.to_numpy()):
        if not len(mu_values) or not np.isfinite(mu_values).all() or (mu_values <= 0).any():
            raise ValueError("Olson mu values must be finite and positive")
    counts = direct.groupby("mu").histories.sum()
    unmatched = counts.index.symmetric_difference(diag.index)
    if len(unmatched):
        raise ValueError(f"Olson history and diagnostic mu grids differ at {unmatched.tolist()}")
    if not (counts == diag.histories).all():
        raise ValueError("Olson history counts disagree with diagnostics by mu")
    # Two groups can have the same sample budget. Their weighted means still
    # have to reproduce the diagnostics recorded for their respective mu.
    for column, statistic in (("actual_K", "simulated_mean_K"), ("reached_J", "simulated_reached")):
        means = (direct[column] * direct.histories).groupby(direct.mu).sum() / counts
        match = np.isclose(means, diag[statistic], rtol=1e-14, atol=1e-15)
        if not match.all():
            raise ValueError(f"Olson {statistic} disagrees with histories at mu={diag.index[~match][0]}")
    return direct, diag


def poisson_mixture(conditional: np.ndarray, curve: Kernel, log_cutoff: float = 2.0) -> Kernel:
    """Use fixed-count histories up to their supported abundance and the grid interpolator above it."""
    counts = np.arange(len(conditional))

    def evaluate(y: np.ndarray) -> np.ndarray:
        lower = y <= log_cutoff
        result = np.empty((len(y), len(WIDTH)))
        result[lower] = poisson.pmf(counts, 10.0 ** y[lower, None]) @ conditional
        result[~lower] = curve(y[~lower])
        return result

    return evaluate


def hanson_kernel() -> Kernel:
    """Mix the two independent fixed-count runs directly through μ=10."""
    g, _ = history_bins(np.arange(43))
    conditional = np.zeros_like(g)
    seeds = (2026111701, 2026111702)
    for seed in seeds:
        path = ROOT / "original/hanson_tables" / f"strata_run_{seed}.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["seed"] != seed or run["reps"] != 1_000_000 or len(run["hist"]) != len(g):
            raise ValueError(f"Incomplete Hanson fixed-count run in {path.name}")
        for n, row in enumerate(run["hist"]):
            counts = np.asarray(row)
            if (
                counts.dtype.kind not in "iu"
                or counts.shape != (2 * (n + 1),)
                or (counts < 0).any()
                or counts.sum() != run["reps"]
                or (n > 0 and counts[:2].any())
                or counts[1] != 0
            ):
                raise ValueError(f"Invalid Hanson fixed-count histogram for N={n} in {path.name}")
            conditional[n] += counts.reshape(-1, 2).sum(axis=1) @ g[: n + 1] / (len(seeds) * run["reps"])
    interpolator = hanson.Integrands()

    def grid(y: np.ndarray) -> np.ndarray:
        values = interpolator(y)
        return values[:, :10] * (values[:, 10] / values[:, :10].sum(axis=1))[:, None]

    # Anchor the first interpolated interval to the measured mixture at mu=10.
    # Fade its log-ratio correction to zero at the next original grid node.
    direct = poisson.pmf(np.arange(len(g)), 10) @ conditional
    fitted = grid(np.array([1.0]))[0]
    next_node = min(y for y in hanson.grid_nodes() if y > 1)
    log_ratio = np.log(direct / fitted)
    log_total_ratio = np.log(direct.sum() / fitted.sum())

    def curve(y: np.ndarray) -> np.ndarray:
        values = grid(y)
        bridge = y < next_node
        weight = (next_node - y[bridge]) / (next_node - 1)
        total = values[bridge].sum(axis=1) * np.exp(weight * log_total_ratio)
        adjusted = values[bridge] * np.exp(weight[:, None] * log_ratio)
        values[bridge] = adjusted * (total / adjusted.sum(axis=1))[:, None]
        return values

    # P(Poisson(10) > 42) < 1e-14, and decreases at smaller abundances.
    return poisson_mixture(conditional, curve, log_cutoff=1.0)


def olson_kernel() -> Kernel:
    """Build the fixed-speed Olson likelihood from the archived launch-count samples."""
    folder = ROOT / "original" / "olson_grid" / "results"
    strata = pd.read_csv(folder / "fixed_count_histories.csv")
    check_olson_strata(
        strata[["potential_N", "actual_K", "reached_J", "histories"]].itertuples(index=False, name=None)
    )
    counts = np.arange(max(OLSON_STRATA) + 1)
    g, _ = history_bins(counts)
    conditional = np.zeros_like(g)
    conditional[:2] = g[:2]
    for n, frame in strata.groupby("potential_N"):
        conditional[cast(int, n)] = np.average(g[frame.actual_K], weights=frame.histories, axis=0)
    direct, diag = olson_launch_tables()
    logs, values = [], []
    for mu, frame in direct.groupby("mu", sort=True):
        m = cast(float, mu)
        logs.append(np.log10(m))
        if m <= 100:
            values.append(poisson.pmf(counts, m) @ conditional)
        else:
            actual = frame.actual_K.to_numpy()
            mean_k = float(diag.at[m, "exact_mean_K"])
            b, db = history_bins(np.asarray(mean_k))
            per_history, _ = history_bins(actual)
            residual = per_history - b - (actual - mean_k)[:, None] * db
            values.append(b + np.average(np.maximum(residual, 0.0), weights=frame.histories, axis=0))
    bins = np.array(values)
    curve = positive_interpolator(np.asarray(logs), bins, bins.sum(axis=1))
    return poisson_mixture(conditional, curve)


def cook_kernel() -> Kernel:
    """Use Cook's existing strata, including the separately integrated one-launch mass."""
    with np.load(ROOT / "original/cook_grid/results/posterior_kernels.npz") as data:
        if "by_count" not in data:
            raise ValueError("Missing Cook fixed-count kernels for N=0 through 208")
        x, nodes, by_count = data["x"], data["nodes"], data["by_count"]
    # Columns after the bins are the full-q and low-q integrals.
    if by_count.shape != (209, len(WIDTH) + 2) or not np.isfinite(by_count).all():
        raise ValueError("Expected finite Cook kernels for N=0 through 208")
    bins = by_count[:, :-2]
    # K <= N in each stratum. At N=0 and N=1 the counts agree exactly.
    # The archived and maintained formulas differ slightly for very narrow q bins.
    no_blocking, _ = history_bins(np.arange(len(bins)))
    if (
        (bins < no_blocking * (1 - 1e-9)).any()
        or not np.allclose(bins[:2], no_blocking[:2], rtol=1e-9, atol=0)
        or (bins > WIDTH * (1 + 1e-12)).any()
        or not np.allclose(bins.sum(axis=1), by_count[:, -2], rtol=1e-12, atol=0)
        or not np.allclose(bins[:, :3].sum(axis=1), by_count[:, -1], rtol=1e-12, atol=0)
    ):
        raise ValueError("Invalid Cook fixed-count bin integrals")
    curve = positive_interpolator(x, nodes[:, :-2], nodes[:, -2])
    direct = poisson_mixture(bins, curve)
    low = x <= 2.0
    if not np.array_equal(x[low], np.arange(-1, 2.25, 0.25)) or not np.allclose(
        direct(x[low]), nodes[low, :-2], rtol=1e-9, atol=0
    ):
        raise ValueError("Cook fixed-count mixture disagrees with the archived abundance grid")
    return direct


def likelihood(shape: str, *, for_integration: bool = False) -> Kernel:
    """Bound each q integral before combining bins. Hide unresolved estimates by default.

    Aggregate integration retains small internal weights even when launch
    histories are sparse or a positive numerical floor affects the result.
    """
    if shape == "hanson":
        regular = hanson_kernel()
    elif shape == "cook":
        regular = cook_kernel()
    elif shape == "olson":
        regular = olson_kernel()
    else:
        raise ValueError(f"Unknown benchmark shape {shape!r}. Expected one of {MAIN}.")

    def evaluate(y: np.ndarray) -> np.ndarray:
        result = regular(y)
        mu = 10.0**y
        result = bounded_bins(result, mu, launch_geometry(shape, mu)[1], Q_EDGES)
        if not for_integration:
            for j, upper in enumerate(Q_EDGES[1:]):
                if upper in UNRESOLVED_FROM:
                    result[y >= UNRESOLVED_FROM[upper], j] = np.nan
        return result

    return evaluate


def quadrature() -> tuple[np.ndarray, np.ndarray]:
    """Return nodes and weights for integration over log₁₀ μ."""
    # At fixed mu, each 1-p bin introduces two kinks in the prior mass.
    pec = 1 - Q_EDGES[:-1]
    shifted = (np.log10(pec)[:, None] + np.array([-1.0, 10.0])).ravel()
    # The active bin constraints can change between simulation nodes.
    # Use four subintervals per high-abundance grid interval for these kinks.
    fine = np.r_[np.arange(2, 8, 0.0625), np.arange(8, 10, 0.03125)]
    knots = np.unique(np.round(np.r_[np.arange(-14, -1, 0.25), hanson.grid_nodes(), shifted, fine, 10.0], 12))
    x, w = roots_legendre(32)
    widths = np.diff(knots) / 2
    return ((knots[:-1, None] + widths[:, None] * (1 + x)).ravel(), (widths[:, None] * w).ravel())


def outside_q_integrals(shape: str, y: np.ndarray) -> np.ndarray:
    """Uniform-q and q>=0.9 weights for an unreached observer at speed 0.5.

    The empty inner cone has exact probability exp(-mu/8). The zero-launch
    contribution is also analytic. Conditioned histograms supply the remaining
    q integrals, which matter mainly at low and intermediate intensity.
    """
    mu = 10.0**y
    grid = []
    conditional = []
    if shape == "cook":
        shells = []
        with history_archive(ROOT / "original/cook_grid") as archive:
            for i in (0, 1):
                with (
                    archive.open(f"runs/shell_{i}.csv") as raw,
                    io.TextIOWrapper(raw, encoding="utf-8", newline="") as stream,
                ):
                    shells.append(read_cook_shell(stream, i))
        tables = pd.DataFrame(np.vstack(shells), columns=["n", "k", "count", "batch"])
        fn = [np.array([1.0, 0.1]), np.array([0.5, 0.095])]
        for n, tab in tables.groupby("n"):
            if not (n == len(fn)):
                raise ValueError("Cook history length disagrees with the job count")
            k = tab.k.to_numpy()
            fn.append(
                np.average(
                    np.column_stack((hanson.g(k, 0.0, 1.0), hanson.g(k, 0.9, 1.0))),
                    axis=0,
                    weights=tab["count"],
                )
            )
        valid = mu < 400
        result = np.zeros((len(mu), 2))
        result[valid] = np.exp(-mu[valid, None] / 8) * (
            poisson.pmf(np.arange(len(fn)), mu[valid, None] * 0.875) @ np.array(fn)
        )
        return result
    if shape == "hanson":
        histories = []
        for node in hanson.metadata():
            x = node["log10_mu"]
            h = np.concatenate([hanson.histories()[f"y{x:.3f}_half{i}"] for i in (0, 1)])
            if node["mu"] <= 100:
                histories.append((node["mu"], h[:, 0], h[:, 1], h[:, 2]))
    elif shape == "olson":
        frame, _ = olson_launch_tables()
        histories = [
            (m, h.actual_K.to_numpy(), h.reached_J.to_numpy(), h.histories.to_numpy())
            for m, h in frame.groupby("mu")
            if cast(float, m) <= 100
        ]
    else:
        raise ValueError(f"Unknown benchmark shape {shape!r}. Expected one of {MAIN}.")
    for m, k, j, frequency in histories:
        use = (j == 0) & (k > 0)
        if np.any(use):
            grid.append(np.log10(m))
            conditional.append(
                [np.average(hanson.g(k[use], a, 1.0), weights=frequency[use]) for a in (0.0, 0.9)]
            )
    cond = np.exp(PchipInterpolator(grid, np.log(conditional), axis=0)(np.clip(y, grid[0], grid[-1])))
    low = y < grid[0]
    first = np.array([0.5, 0.095])
    cond[low] = first + (np.array(conditional[0]) - first) * mu[low, None] / 10.0 ** grid[0]
    p0 = np.exp(-mu)
    return p0[:, None] * np.array([1.0, 0.1]) + (np.exp(-mu / 8) - p0)[:, None] * cond


def summarize(output: Path) -> None:
    """Integrate the fixed-speed results for each shape and write the posterior tables."""
    y, dy = quadrature()
    mu = 10.0**y
    fixed = y >= -1
    p_edges = 1 - Q_EDGES
    headlines = []
    paths = []
    joint = []
    fixed_joint = []
    prior_rows = []
    for shape in MAIN:
        g = likelihood(shape, for_integration=True)(y)
        outside = outside_q_integrals(shape, y)
        for prior in PRIORS:
            fixed_weights = dy[fixed] * prior_density(y[fixed], prior) * mu[fixed]
            fq = fixed_weights @ g[fixed]
            f0 = np.dot(fixed_weights, np.exp(-mu[fixed]))
            # SIA mu0 dp becomes dmu after substituting mu=p*mu0.
            # For p in [lo,hi], mu0 lies in [mu/hi,mu/lo].
            common = LN10 * dy * mu
            slab_rows = []
            for hi, lo in zip(p_edges[:-1], p_edges[1:], strict=True):
                a = prior_tail(y - np.log10(hi), prior)
                b = prior_tail(y - np.log10(lo), prior) if lo > 0 else 0.0
                slab_rows.append(common * np.maximum(a - b, 0.0))
            slabs = np.array(slab_rows)
            bins = slabs @ g
            atom = slabs @ np.exp(-mu)
            for name, numerator in (
                ("neither", f0),
                ("q_only", fq.sum()),
                ("p_only", atom.sum()),
                ("both", bins.sum()),
            ):
                paths.append((shape, prior, name, numerator / f0))
            for qp, eps in Q_PRIORS.items():
                den_p1 = eps * fq.sum() + (1 - eps) * f0
                den_joint = eps * bins.sum() + (1 - eps) * atom.sum()
                for p_mode, distribution, den, atom_weight, out in (
                    ("1", fq, den_p1, f0, fixed_weights @ outside[fixed]),
                    ("uniform", bins.sum(axis=0), den_joint, atom.sum(), slabs.sum(axis=0) @ outside),
                ):
                    high = eps * distribution[3:].sum() / den
                    inside = eps * (distribution.sum() - out[0]) / den
                    high_inside = high - eps * out[1] / den
                    headlines.append(
                        (
                            shape,
                            prior,
                            qp,
                            p_mode,
                            100 * high,
                            100 * (1 - eps) * atom_weight / den,
                            100 * inside,
                            100 * high_inside,
                        )
                    )
                for i, (a, b) in enumerate(INTERVALS):
                    joint.append(
                        (shape, prior, qp, a, b, True, 0.0, 0.0, 100 * (1 - eps) * atom[i] / den_joint)
                    )
                    joint.extend(
                        (shape, prior, qp, a, b, False, lo, hi, 100 * eps * w / den_joint)
                        for (lo, hi), w in zip(INTERVALS, bins[i], strict=True)
                    )
                for decade in range(-1, 10):
                    which = (y[fixed] >= decade) & (y[fixed] < decade + 1)
                    w = fixed_weights[which]
                    z = w @ np.exp(-mu[fixed][which])
                    fixed_joint.append(
                        (shape, prior, qp, decade, decade + 1, True, 0.0, 0.0, 100 * (1 - eps) * z / den_p1)
                    )
                    u = w @ g[fixed][which]
                    fixed_joint.extend(
                        (shape, prior, qp, decade, decade + 1, False, lo, hi, 100 * eps * val / den_p1)
                        for (lo, hi), val in zip(INTERVALS, u, strict=True)
                    )
            if shape == MAIN[0]:
                for decade in range(-1, 10):
                    prior_rows.append(
                        (
                            prior,
                            decade,
                            decade + 1,
                            100 * (prior_tail(decade, prior) - prior_tail(decade + 1, prior)),
                        )
                    )
    clear_reports(output)
    output.mkdir(exist_ok=True, parents=True)
    fields = ["shape", "mu0_prior", "q_prior"]
    q_fields = ["q_atom", "q_lower", "q_upper", "posterior_percent"]
    for name, rows, columns in (
        (
            "fixed_headlines",
            headlines,
            fields
            + ["p", "q_ge_90_percent", "q_zero_percent", "inside_percent", "q_ge_90_and_inside_percent"],
        ),
        ("path_weights", paths, ["shape", "mu0_prior", "available_paths", "relative_weight"]),
        ("fixed_q_intrinsic_joint", joint, fields + ["intrinsic_lower", "intrinsic_upper"] + q_fields),
        ("fixed_q_mu_joint", fixed_joint, fields + ["log10_mu_lower", "log10_mu_upper"] + q_fields),
        (
            "emergence_prior_bins",
            prior_rows,
            ["mu_prior", "log10_mu_lower", "log10_mu_upper", "prior_percent"],
        ),
    ):
        table = pd.DataFrame(rows, columns=columns)
        if name == "fixed_q_mu_joint":
            table["unresolved"] = unresolved_mu_bins(table)
            table.loc[table.unresolved, "posterior_percent"] = np.nan
        table.to_csv(output / (name + ".csv"), index=False)
    qprior = []
    for qp, eps in Q_PRIORS.items():
        qprior.append((qp, True, 0, 0, 100 * (1 - eps)))
        qprior.extend((qp, False, lo, hi, 100 * eps * (hi - lo)) for lo, hi in INTERVALS)
    pd.DataFrame(qprior, columns=["q_prior", "q_atom", "q_lower", "q_upper", "prior_percent"]).to_csv(
        output / "quiet_prior_bins.csv", index=False
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path.cwd() / "reproduced")
    args = p.parse_args()
    try:
        summarize(output_directory(args.out))
    except ValueError as error:
        p.error(str(error))
