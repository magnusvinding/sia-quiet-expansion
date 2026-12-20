"""Verify numerical results against archived runs, independent estimators and analytic identities."""

import json
from collections.abc import Callable, Iterable
from math import comb, exp, fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import gammainc

from .common import (
    LN10,
    MAIN,
    PRIORS,
    Q_EDGES,
    Q_PRIORS,
    ROOT,
    SHAPES,
    exact_evidence,
    prior_density,
    prior_tail,
)
from .essay_examples import calculate as calculate_examples
from .evidence_checks import check_evidence, check_front_distances, check_matched_fractions
from .joint_bins import Q_BINS, cook_panel
from .paths import clear_reports as clear_reports
from .paths import report_directory
from .rebuild_full import cache_source, replay
from .result_tables import check_result_files

REF = ROOT / "reference"
Result = Callable[[str], pd.DataFrame]
Check = Callable[..., None]


def check_archived_bars(shape: str, y: np.ndarray, slabs: np.ndarray, check: Check) -> None:
    """Reconstruct the historical log-uniform plot without the later Jensen adjustment."""
    from .fixed import WIDTH, cook_kernel, olson_kernel
    from .kernel_bounds import poisson_bins

    mu = 10.0**y
    raw = cook_kernel() if shape == "cook" else olson_kernel()
    bins = np.clip(raw(y), poisson_bins(mu, Q_EDGES), WIDTH)
    joint = slabs @ np.column_stack((np.exp(-mu), bins))
    source = reference(shape + "_fixed_joint").copy()
    source["q_atom"] = source.q_bin_type == "point mass"
    source["q_prior"] = source.q_prior.replace(
        {"Skeptical": "A", "Very skeptical": "B", "Extremely skeptical": "C"}
    )
    index = ["q_prior", "non_expansion_lower", "q_atom", "q_lower"]
    target = source.set_index(index, verify_integrity=True).posterior_percent
    keys = [(qp, lo, atom, q) for qp in Q_PRIORS for lo in Q_EDGES[:-1] for atom, q, _ in Q_BINS]
    if len(target) != len(keys):
        raise ValueError(f"Unexpected number of archived {shape} bars")
    panels = []
    for eps in Q_PRIORS.values():
        weighted = joint * np.r_[1 - eps, np.full(len(WIDTH), eps)]
        panels.append(100 * weighted / weighted.sum())
    # The frozen plots used earlier interpolation. Across 440 bars per shape,
    # maximum reconstruction gaps are 2.11e-6 (Olson) and 3.83e-6 (Cook)
    # percentage points. Use the same rounded-up bound for both archives.
    check(
        shape + " fixed q and intrinsic bars before Jensen adjustment",
        np.asarray(panels).ravel(),
        target.loc[keys],
        4e-6,
        "percentage points",
        "archived numerical plot data",
        keys,
    )


def check_fixed_cells(
    table: pd.DataFrame,
    check: Check,
    shape: str,
    prior: str,
    mode: str,
    y: np.ndarray,
    dy: np.ndarray,
    weights: np.ndarray,
    kernels: np.ndarray,
) -> dict[tuple[str, str, str], float]:
    """Reconstruct every fixed-speed bar by bin key, using the unbinned evidence for normalization."""
    mu = 10.0**y
    if mode == "1":
        label, name = "log10_mu_lower", "fixed_q_mu_joint"
        edges = np.arange(-1, 10)
        slabs = weights * (np.floor(y) == edges[:, None])
    else:
        label, name = "intrinsic_lower", "fixed_q_intrinsic_joint"
        edges = Q_EDGES[:-1]
        # With u = 1-p, mu0 = mu/(1-u). Differences of upper-tail
        # probabilities give the allowed prior mass for each interval in u.
        tails = np.vstack([prior_tail(y - np.log10(1 - u), prior) for u in edges] + [np.zeros_like(y)])
        slabs = LN10 * mu * dy * np.maximum(0, -np.diff(tails, axis=0))
        if prior == "Log-uniform" and shape in ("olson", "cook"):
            check_archived_bars(shape, y, slabs, check)
    values = np.column_stack((np.exp(-mu), kernels))
    joint = slabs @ values
    evidence = weights @ values
    keys = [label, "q_atom", "q_lower"]
    index = pd.MultiIndex.from_tuples([(lo, atom, q) for lo in edges for atom, q, _ in Q_BINS], names=keys)
    panel = table[(table["shape"] == shape) & (table.mu0_prior == prior)]
    omitted = {}
    for qp, eps in Q_PRIORS.items():
        cell = panel[panel.q_prior == qp].set_index(keys, verify_integrity=True)
        if len(cell) != len(index) or not index.isin(cell.index).all():
            raise ValueError(f"{name}: wrong bin keys for {shape}, {prior}, {qp}")
        cell = cell.loc[index]
        prior_weights = np.full(values.shape[1], eps)
        prior_weights[0] = 1 - eps
        expected = (100 * joint * prior_weights / (evidence @ prior_weights)).ravel()
        visible = np.ones(len(index), dtype=bool)
        if mode == "1":
            visible = ~cell.unresolved.to_numpy()
            omitted[shape, prior, qp] = float(expected[~visible].sum())
        check(
            f"{name} cells / {shape} / {prior} / {qp}",
            cell.posterior_percent.to_numpy()[visible],
            expected[visible],
            1e-8 * expected[visible],
            "percentage points",
            "joint cell integration",
            index[visible],
        )
    return omitted


def check_cook_joint(result: Result, check: Check) -> None:
    """Compare Cook's 24-point and 32-point integrations for bins and aggregate probabilities."""
    table = result("fixed_q_mu_joint")
    panel = table[table["shape"] == "cook"]
    keys = ["mu0_prior", "q_prior", "log10_mu_lower", "log10_mu_upper", "q_atom", "q_lower", "q_upper"]
    match = pair(panel, cook_panel(result("cook_p1_joint")), keys, 968).set_index(keys)
    visible = match.loc[~match.unresolved_x]
    check(
        "Cook fixed q and mu cells",
        visible.posterior_percent_y,
        visible.posterior_percent_x,
        2e-6 * visible.posterior_percent_x,
        "percentage points",
        "joint cell integration",
        visible.index,
    )
    headlines = result("fixed_headlines")
    current = headlines[(headlines["shape"] == "cook") & (headlines.p == "1")]
    standalone = result("cook_fixed_p1").rename(columns={"mu_prior": "mu0_prior"})
    summary = pair(current, standalone, ["mu0_prior", "q_prior"], 8).set_index(["mu0_prior", "q_prior"])
    # Both quadratures use the same bin constraints. The separate integrals
    # over all q and q < 0.9 bypass those constraints and the bin fractions.
    check(
        "Cook high-q bins vs unbinned complement",
        100 * summary.independent_q_bin_closure,
        0,
        1e-8,
        "percentage points",
        "unbinned prior integration",
        summary.index,
    )
    # The unreached term also uses different shell estimators in the two paths.
    for field, column, tolerance in (
        ("q_ge_90_percent", "Pr_q_ge_90", 1e-8),
        ("q_zero_percent", "Pr_q_zero", 1e-8),
        ("inside_percent", "Pr_inside_quiet", 1e-6),
    ):
        check(
            "Cook 24-point vs 32-point " + column,
            100 * summary[column],
            summary[field],
            tolerance,
            "percentage points",
            "unbinned prior integration",
            summary.index,
        )


def check_fixed(result: Result, check: Check) -> None:
    """Check all four headline columns and the paths without binning in 1-p."""
    from .common import launch_geometry
    from .fixed import history_bins, likelihood, outside_q_integrals, quadrature

    keys = ["shape", "mu0_prior", "q_prior"]
    headlines = result("fixed_headlines").set_index(keys + ["p"])
    paths = result("path_weights").set_index(keys[:2] + ["available_paths"])
    joint_tables = {"1": result("fixed_q_mu_joint"), "uniform": result("fixed_q_intrinsic_joint")}
    for mode, joint in joint_tables.items():
        name = "fixed_q_mu_joint" if mode == "1" else "fixed_q_intrinsic_joint"
        summary = headlines.xs(mode, level="p")
        for field, selected in (("q_ge_90_percent", joint.q_lower >= 0.9), ("q_zero_percent", joint.q_atom)):
            totals = joint.posterior_percent.where(selected, 0).groupby([joint[k] for k in keys]).sum()
            check(
                f"{name} vs {field}",
                summary[field],
                totals.loc[summary.index],
                1e-10,
                "percentage points",
                "normalization",
                summary.index,
            )

    # For uniform p the integrated prior is simply P(mu0 >= mu) dmu.
    # This avoids using the exported path weights to validate their own scale.
    y, dy = quadrature()
    mu = 10.0**y
    expected_paths, expected = {}, {}
    omitted = {}
    for shape in MAIN:
        bins = likelihood(shape, for_integration=True)(y)
        # Evaluate the integral of q**E[K] via the history kernel, independently
        # of the constraint implementation. Check the worst deficit in each bin.
        mean = launch_geometry(shape, mu)[1]
        lower, _ = history_bins(mean)
        shortfall = np.maximum(lower - bins, 0) / np.maximum(lower, np.finfo(float).tiny)
        check(
            f"{shape} binwise Jensen bound across all abundance nodes",
            shortfall.max(axis=0),
            0,
            1e-9,
            "relative shortfall",
            "analytic",
            Q_EDGES[1:],
        )
        # Simpson's rule is exact for both of these polynomials in s=1-q.
        # Compare average likelihoods so that narrow bins get the same precision.
        left, right = 1 - Q_EDGES[:-1], 1 - Q_EDGES[1:]
        mid = (left + right) / 2
        second = (left**2 + 4 * mid**2 + right**2) / 6
        upper = np.minimum(
            1 - (-np.expm1(-mu[:, None])) * mid,
            1 - mean[:, None] * mid + (mu[:, None] ** 2 / 2) * second,
        )
        averages = bins / np.diff(Q_EDGES)
        check(
            f"{shape} binwise upper bound across all abundance nodes",
            np.maximum(averages - upper, 0).max(axis=0),
            0,
            3e-14,
            "absolute probability excess",
            "analytic",
            Q_EDGES[1:],
        )
        check(
            f"{shape} nondecreasing bin averages across all abundance nodes",
            np.maximum(-np.diff(averages, axis=1), 0).max(axis=0),
            0,
            3e-14,
            "absolute probability decrease",
            "analytic",
            Q_EDGES[1:-1],
        )
        outside = outside_q_integrals(shape, y)
        for prior in PRIORS:
            fixed = (y >= -1) * dy * prior_density(y, prior) * mu
            uniform = LN10 * dy * mu * prior_tail(y, prior)
            baseline = fixed @ np.exp(-mu)
            for mode, w, atom, continuous in (
                ("1", fixed, "neither", "q_only"),
                ("uniform", uniform, "p_only", "both"),
            ):
                zero = w @ np.exp(-mu)
                total = w @ bins.sum(axis=1)
                high = w @ bins[:, Q_EDGES[:-1] >= 0.9].sum(axis=1)
                out, high_out = w @ outside
                expected_paths[shape, prior, atom] = zero / baseline
                expected_paths[shape, prior, continuous] = total / baseline
                omitted.update(
                    check_fixed_cells(joint_tables[mode], check, shape, prior, mode, y, dy, w, bins)
                )
                for qp, eps in Q_PRIORS.items():
                    den = eps * total + (1 - eps) * zero
                    expected[shape, prior, qp, mode] = (
                        100
                        * np.array(
                            [eps * high, (1 - eps) * zero, eps * (total - out), eps * (high - high_out)]
                        )
                        / den
                    )

    # Reconstruct the unreported integration mass independently of the CSV.
    # This preserves the full normalization check without publishing tiny point estimates.
    missing = pd.Series(omitted, dtype=float)
    if not missing.between(0, 1e-6).all():
        raise ValueError("Unresolved fixed-speed integration mass exceeds the plotting allowance")
    resolved = result("fixed_q_mu_joint")
    if (resolved.posterior_percent < 0).any():
        raise ValueError("Negative posterior probability in fixed_q_mu_joint")
    visible = resolved.groupby(keys).posterior_percent.sum()
    check(
        "fixed_q_mu_joint sums",
        visible + missing.reindex(visible.index),
        100,
        1e-8,
        "percentage points",
        "normalization",
    )

    labels = ["q_ge_90_percent", "q_zero_percent", "inside_percent", "q_ge_90_and_inside_percent"]
    for field, values in zip(labels, np.array(list(expected.values())).T, strict=True):
        check(
            "Fixed speed " + field,
            headlines.loc[pd.MultiIndex.from_tuples(list(expected)), field],
            values,
            1e-9,
            "percentage points",
            "unbinned prior integration",
            expected,
        )
    check(
        "Relative weights of all four paths",
        paths.loc[pd.MultiIndex.from_tuples(list(expected_paths)), "relative_weight"]
        / list(expected_paths.values())
        - 1,
        0,
        1e-10,
        "relative",
        "unbinned prior integration",
        expected_paths,
    )


def check_speeds(result: Result, check: Check) -> None:
    """Check the speed table against the estimates used for each cell."""
    keys = ["shape", "mu0_prior", "q_prior"]
    grid = pd.MultiIndex.from_product(
        [MAIN, PRIORS, list(Q_PRIORS), ["0.1", "0.5", "0.9", "uniform"]], names=keys + ["speed"]
    )
    benchmark = result("benchmark_speed").set_index(grid.names).loc[grid]
    paired = result("speed_estimators").set_index(grid.names).loc[grid]
    spatial = result("speed_comparison").set_index(grid.names).loc[grid]
    check(
        "Benchmark speeds vs primary estimates",
        benchmark.q_ge_90_percent,
        paired.q_ge_90_percent_primary,
        1e-10,
        "percentage points",
        "table consistency",
        grid,
    )
    check(
        "Spatial speed estimates",
        spatial.q_ge_90_percent,
        paired.q_ge_90_percent_spatial,
        1e-10,
        "percentage points",
        "table consistency",
        grid,
    )
    check(
        "Speed differences",
        paired.difference_percentage_points,
        benchmark.q_ge_90_percent - spatial.q_ge_90_percent,
        1e-10,
        "percentage points",
        "table consistency",
        grid,
    )

    # Olson uses three sources, with no separate draws at 0.1c and 0.9c.
    fixed = result("fixed_headlines").query("p == 'uniform'").set_index(keys)
    full = result("full_headlines").set_index(keys)
    olson = benchmark.q_ge_90_percent.xs("olson", level="shape")
    for speed in ("0.1", "0.5", "0.9", "uniform"):
        values = olson.xs(speed, level="speed")
        if speed == "0.5":
            source = fixed.q_ge_90_percent.xs("olson", level="shape")
        elif speed == "uniform":
            source = full.high_q_given_evidence_pct.xs("olson", level="shape")
        else:
            source = spatial.q_ge_90_percent.xs(("olson", speed), level=("shape", "speed"))
        check(
            "Olson speed " + speed,
            values,
            source.loc[values.index],
            1e-10,
            "percentage points",
            "table consistency",
            values.index,
        )


class OccupancyRow(TypedDict):
    """Fields used from each archived abundance row."""

    mu: float
    cells: list[dict[str, float]]


def check_examples(result: Result, check: Check, archived_weights: list[dict[str, float]]) -> None:
    """Check the unrounded worked examples against other tables or separate calculations."""
    tables = {
        name: result(name)
        for name in (
            "hanson_point_weights",
            "intrinsic_surface",
            "path_weights",
            "benchmark_outcomes",
            "model_diagnostics",
            "fixed_headlines",
        )
    }
    examples = calculate_examples(tables)
    diagnostic = tables["model_diagnostics"].set_index("statistic").at["stellar_mass_density", "value"]
    check(
        "Worked example / stellar mass density",
        examples.density,
        diagnostic,
        1e-7,
        "MW per Gly^3",
        "table consistency",
    )

    # For q = 0, the intrinsic-only weight is mu0 * exp(1 - p * mu0).
    weights = {(r["mu"], r["q"]): r["relative_weight"] for r in archived_weights}
    h = examples.hanson
    check(
        "Worked example / empty skies",
        h.empty_probability,
        weights[1e10, 0.99999] * exp(-1) / 1e10,
        1e-10,
        "probability",
        "original histories",
    )
    check(
        "Worked example / 3D weight ratio",
        h.weight_ratio,
        weights[1e4, 0.999] / (1e4 * exp(-9)),
        1e-7,
        "ratio",
        "original histories",
    )
    # Prior A assigns odds 1:99 to the continuous component versus the atom at zero.
    fixed = tables["fixed_headlines"].set_index(["shape", "p", "q_prior", "mu0_prior"])
    for prior in PRIORS:
        zero = fixed.at[("hanson", "uniform", "A", prior), "q_zero_percent"]
        check(
            f"Worked example / odds multiplier / {prior}",
            h.odds_multipliers[prior],
            99 * (100 - zero) / zero,
            1e-8,
            "ratio",
            "table consistency",
        )

    outcomes = (
        tables["benchmark_outcomes"]
        .set_index(["shape", "mu0_prior", "q_prior", "figure", "category"])
        .posterior_percent
    )
    for prior, q, shape, *values in examples.expansion:
        if q == "q = 0":
            # Integrate the first two incomplete gamma functions over log10(mu0).
            def integral(order: int, prior: str = prior) -> float:
                return quad(
                    lambda x: (
                        float(prior_density(x, prior)) * gammainc(order, 10.0**x) / 10.0 ** (x * (order - 1))
                    ),
                    -1,
                    10,
                )[0]

            baseline = 100 * integral(2) / integral(1)
            expected = [baseline, baseline, 0.0, 0.0]
            kind = "analytic"
        else:
            # Use the first figure's occupancy and the complements of intrinsic non-expansion.
            inside = outcomes.at[shape, prior, q, 1, 1]
            outside_intrinsic = outcomes.at[shape, prior, q, 2, 3]
            would = 100 - outside_intrinsic - outcomes.at[shape, prior, q, 2, 1]
            launch = 100 - inside - outside_intrinsic
            expected = [would, launch, inside, 100 * (1 - launch / would)]
            kind = "table consistency"
        check(
            f"Worked example / expansion / {shape} / {prior} / {q}",
            values,
            expected,
            1e-8,
            "percentage points",
            kind,
            ["would expand", "launch", "inside", "inside given would"],
        )

    # Sum exact binomial counts instead of evaluating a probability mass function.
    expected_cases = [[0.5, 1 / 3, 0.75], [0.75, 0.75, 0.75]]
    for n in (2, 10, 100, 1000):
        terms = [(comb(n, k) / 2**n, 6 * k, 2 * (n - k)) for k in range(n + 1)]
        narrow = fsum(w * a / (a + b) for w, a, b in terms)
        broad_joint = fsum(w * a / (2 * a + b) for w, a, b in terms)
        broad_evidence = fsum(w * (a + b) / (2 * a + b) for w, a, b in terms)
        expected_cases.append([narrow, broad_joint / broad_evidence, 0.75])
    for (case, region_values), expected in zip(examples.regions, expected_cases, strict=True):
        check(
            f"Worked example / H1 / {case}",
            region_values,
            expected,
            1e-12,
            "probability",
            "analytic",
            ["SSA matches", "SSA all", "SIA"],
        )
    odds, inside_a, inside_b = examples.fnc
    check("Worked example / FNC odds", odds, 3, 1e-12, "ratio", "analytic")
    check("Worked example / FNC inside", [inside_a, inside_b], [0.75, 0.25], 1e-12, "probability", "analytic")


def check_extended_histories(estimate: "pd.Series[float]", check: Check) -> None:
    """Check both archived endpoints and reconstruct the outside estimate separately."""
    endpoints = []
    for i in range(2):
        path = ROOT / f"data/hanson_small_q/extended10000_{i}.tsv"
        last = pd.read_csv(path, sep="\t").iloc[-1]
        if not np.isclose(last.q, 0.0001, rtol=1e-12, atol=0):
            raise ValueError(f"{path.name} did not reach q=0.0001")
        endpoints.append(last.logS)
    check(
        "Hanson extended log S at mu = 10000 and q = 0.01%",
        endpoints,
        [-1150.0188134479013, -1144.2780733852662],
        1e-9,
        "log probability",
        "archived extended histories",
    )
    check(
        "Hanson extended outside upper estimate at mu = 10000",
        estimate,
        -10000 * 0.5**3 - (np.logaddexp(*endpoints) - np.log(2)),
        1e-9,
        "log probability",
        "table consistency",
    )


PRIOR_NAMES = {"log_uniform": "Log-uniform", "soft_cutoff": "Soft cutoff"}


def reference(name: str) -> pd.DataFrame:
    """Load an archived numerical export by its table name."""
    return pd.read_csv(REF / (name + ".csv"))


def pair(left: pd.DataFrame, right: pd.DataFrame, keys: list[str], n: int) -> pd.DataFrame:
    """Join two tables on unique parameter keys and require the expected number of matches."""
    joint = left.merge(right, on=keys, validate="one_to_one")
    if len(joint) != n:
        raise ValueError(f"Joined {len(joint)} rows on {keys}; expected {n}")
    return joint


def check_probability_ranges(tables: dict[str, pd.DataFrame], check: Check) -> set[str]:
    """Check all probability percentages, keeping range tests separate from value comparisons."""
    checked = set()
    for name, table in tables.items():
        for col in map(str, table.columns):
            if "percent" not in col and "_pct" not in col:
                continue
            if col.endswith("_mc_se") or col in {"mc_se_percentage_points", "difference_percentage_points"}:
                continue
            values = table[col]
            if name == "fixed_q_mu_joint" and col == "posterior_percent":
                # check_result_files already verified the exact pattern of unresolved cells.
                values = values[~table.unresolved]
            check(
                f"{name}.{col} in [0, 100]",
                values,
                values.clip(0, 100),
                0,
                "percentage points",
                "probability range",
                values.index,
            )
            checked.add(name)
    return checked


def check_marginals(result: Result, check: Check) -> None:
    """Recover inside and speed probabilities from the matching eight-shape panels."""
    keys = ["shape", "mu0_prior", "q_prior"]
    outcomes = result("outcomes")
    inside = outcomes.loc[(outcomes.figure == "explanations") & (outcomes.category == 1)]
    joint = result("speed_q_joint")
    totals = joint.groupby(keys).posterior_percent.sum()
    check("speed_q_joint sums to 100", totals, 100, 1e-10, "percentage points", "normalization", totals.index)
    high = joint.loc[joint.q_lower >= 0.9].groupby(keys).posterior_percent.sum().rename("total")
    uniform = result("speed_comparison").query("speed == 'uniform'")
    q_marginal = pair(uniform, high.reset_index(), keys, 64).set_index(keys)
    check(
        "speed_q_joint vs uniform-speed high-q probability",
        q_marginal.total,
        q_marginal.q_ge_90_percent,
        1e-10,
        "percentage points",
        "table consistency",
        q_marginal.index,
    )
    fast = joint.loc[joint.v_lower >= 0.5].groupby(keys)["posterior_percent"].sum().reset_index()
    for name, expected, col in (
        ("inside_by_shape", inside, "inside_percent"),
        ("speed_above_half", fast, "posterior_percent"),
    ):
        total = expected[keys + ["posterior_percent"]].rename(columns={"posterior_percent": "total"})
        joined = pair(result(name), total, keys, 64).set_index(keys)
        check(
            name + " vs component probabilities",
            joined[col],
            joined.total,
            1e-10,
            "percentage points",
            "table consistency",
            joined.index,
        )


def check_speed_cells(result: Result, check: Check) -> None:
    """Reconstruct cell probabilities and paired errors using only the archived speed bins."""
    from .spatial import sample_archive, speed_bin_limits

    keys = ["shape", "mu0_prior", "q_prior", "v_lower", "q_atom", "q_lower"]
    table = result("speed_q_joint").set_index(keys)
    labels: list[tuple[str, str, str, float, bool, float]] = []
    estimates, errors, flags = [], [], []
    for shape in SHAPES:
        with sample_archive(ROOT / "data/spatial" / (shape + ".npz"), "spatial") as samples:
            joint = samples["qv"]
        n = len(joint)
        for j, prior in enumerate(PRIORS):
            z, _, _ = exact_evidence(prior)
            for qp, fraction in Q_PRIORS.items():
                # Sum over the exhaustive grid instead of using the separate evidence moment.
                cells = np.empty((n, 10, len(Q_BINS)))
                cells[:, :, 0] = (1 - fraction) * z / 10
                cells[:, :, 1:] = fraction * joint[:, j]
                total = cells.sum(axis=0)
                estimates.append(100 * total / total.sum())
                omitted = total - cells
                ratios = 100 * omitted / omitted.sum(axis=(1, 2), keepdims=True)
                deviations = ratios - ratios.mean(axis=0)
                errors.append(np.sqrt((n - 1) / n * (deviations**2).sum(axis=0)))
                ceiling = np.r_[np.inf, fraction * speed_bin_limits(prior)]
                flags.append(total / n > ceiling * (1 + 1e-10))
                labels.extend(
                    (shape, prior, qp, i / 10, atom, lo) for i in range(10) for atom, lo, _ in Q_BINS
                )
    aligned = table.reindex(labels)
    for field, values, tol, unit in (
        ("posterior_percent", estimates, 1e-10, "percentage points"),
        ("mc_se_percentage_points", errors, 1e-10, "percentage points"),
        ("exceeds_evidence_bound", flags, 0, "indicator"),
    ):
        check(
            "speed_q_joint." + field + " vs spatial samples",
            aligned[field],
            np.asarray(values).ravel(),
            tol,
            unit,
            "original seeds",
            labels,
        )


def check_spatial_quantiles(result: Result, check: Check) -> None:
    """Evaluate the archived spatial CDFs at the reported conditional territory quantiles."""
    from .spatial import BINS, FIELDS, RANGES, sample_archive

    table = result("conditional_territories").set_index(["shape", "mu0_prior", "metric"])
    targets = ("p05", "median", "p95")
    levels = []
    labels: list[tuple[str, str, str, str]] = []
    for shape in SHAPES:
        with sample_archive(ROOT / "data/spatial" / (shape + ".npz"), "spatial") as samples:
            histograms = samples["hist"]
        for prior, panel in zip(PRIORS, histograms, strict=True):
            for name, (lo, hi), hist in zip(FIELDS, RANGES, panel, strict=True):
                key = (shape, prior, name)
                if key not in table.index:
                    raise ValueError(f"Missing conditional_territories row for {key}")
                values = table.loc[key, list(targets)].to_numpy(float)
                if (values <= 0).any() or (np.diff(values) < 0).any():
                    raise ValueError(f"Invalid conditional_territories percentiles for {key}")
                # As in the exporter, use the running maximum for signed correction bins.
                cdf = np.maximum.accumulate(np.r_[0.0, np.cumsum(hist) / hist.sum()])
                levels.append(np.interp(np.log10(values), np.linspace(lo, hi, BINS + 1), cdf))
                labels.extend((*key, target) for target in targets)
    check(
        "conditional_territories percentiles vs spatial histograms",
        levels,
        [0.05, 0.5, 0.95],
        1e-8,
        "cumulative probability",
        "original seeds",
        labels,
    )


def numerical_checks(out: Path) -> pd.DataFrame:
    """Collect all comparisons in the order used in the published verification report."""
    tables = check_result_files(out)

    compared: set[str] = set()

    def result(name: str) -> pd.DataFrame:
        compared.add(name)
        return tables[name].copy()

    rows: list[list[object]] = []

    def check(
        section: str,
        calc: object,
        expected: object,
        tolerance: object,
        unit: str,
        kind: str,
        identifiers: Iterable[object] | None = None,
    ) -> None:
        a, b = np.broadcast_arrays(np.asarray(calc, float), np.asarray(expected, float))
        if not a.size:
            raise ValueError("Empty check: " + section)
        tol = np.broadcast_to(np.asarray(tolerance, float), a.shape)
        # Enforce exact probability limits and relative-only tolerances for joint cells.
        if kind not in {"probability range", "joint cell integration"}:
            tol = tol + 16 * np.finfo(float).eps * np.maximum(1, abs(b))
        errors = np.abs(a - b)
        good = np.isfinite(a) & np.isfinite(b) & (errors <= tol)
        worst = int(np.argmax(errors))
        rows.append([section, kind, a.size, int(good.sum()), float(errors.flat[worst]), unit])
        if not good.all():
            i = int(np.flatnonzero(~good)[0])
            who = list(identifiers)[i] if identifiers is not None else i
            print(
                f"  {section} [{who}]: calculated {a.flat[i]:g}, reference {b.flat[i]:g}, "
                f"tolerance {tol.flat[i]:g}"
            )

    ranged = check_probability_ranges(tables, check)
    check_marginals(result, check)
    check_speed_cells(result, check)
    check_front_distances(result, check)
    check_evidence(result, check)
    check_matched_fractions(result, check)
    check_spatial_quantiles(result, check)
    check_fixed(result, check)
    check_cook_joint(result, check)
    check_speeds(result, check)
    low_rates = json.loads((REF / "hanson_occupancy.json").read_text(encoding="utf-8"))["rows"]
    check_dates_and_fixed_rates(result, check, low_rates)
    check_frequencies_and_territories(result, check)
    check_point_weights(result, check, low_rates)
    check_speed_tables(result, check)
    check_percentiles(result, check)
    check_outcomes(result, check)
    check_selection(result, check)
    check_occupancy(result, check)
    check_independent_estimators(result, check)
    for label, names in (
        ("No numerical check", tables.keys() - compared - ranged),
        ("Probability range checks only", ranged - compared),
    ):
        if names:
            print(f"{label}: " + ", ".join(sorted(names)))
    print(
        "For a cell-by-cell comparison with the bundled tables, run "
        "python analysis/compare_results.py on a fresh replay directory."
    )
    return verification_report(rows)


def check_dates_and_fixed_rates(result: Result, check: Check, low_rates: list[OccupancyRow]) -> None:
    """Compare decision dates and fixed-speed occupation with archived simulations."""
    # Use the numerical exports from the original runs to check the derived tables.
    date_keys = ["date_Gyr", "shape", "mu0_prior", "q_prior", "speed_over_c", "condition"]
    dates = pd.read_csv(ROOT / "original/decision_dates/quiet-expansion-by-date.csv")
    selected = dates[
        (dates.q_prior == "Uniform")
        & (dates.speed_over_c == "uniform")
        & (dates.condition == "Independently expands")
    ].copy()
    selected["shape"] = selected["shape"].map({"Hanson et al.": "hanson", "Olson": "olson", "Cook": "cook"})
    joined = pair(result("decision_dates"), selected, date_keys, 30)
    check(
        "Decision-date posterior from original histograms",
        joined.posterior_percent_x,
        joined.posterior_percent_y,
        1e-8,
        "percentage points",
        "original histories",
    )

    # The figure evaluates each age with shared draws. Compare every shared point
    # to the five-date replay, including the unrounded age of the universe.
    dense = result("decision_dates_dense")
    keys = ["date_Gyr", "shape", "mu0_prior"]
    shared = pair(dense, result("decision_dates"), keys, 30).set_index(keys)
    check(
        "Dense decision dates vs five-date calculation",
        shared.posterior_percent_x,
        shared.posterior_percent_y,
        1e-6,
        "percentage points",
        "table consistency",
        shared.index,
    )
    ages = np.r_[
        np.arange(510, 700, 2) / 100,
        np.arange(700, 800, 4) / 100,
        np.arange(800, 1000, 5) / 100,
        np.arange(1000, 1380, 10) / 100,
        selected.date_Gyr.max(),
    ]
    expected = pd.MultiIndex.from_product([ages, MAIN, PRIORS], names=keys)
    if not dense.set_index(keys).index.sort_values().equals(expected.sort_values()):
        raise ValueError("Unexpected dense decision-date grid")
    if not (
        (dense.total_weight > 0)
        & (dense.batch_SE_pp >= 0)
        & (dense.cone_ratio_to_today > 0)
        & (dense.cone_ratio_to_today <= 1)
    ).all():
        raise ValueError("Invalid decision-date weight, standard error or light-cone ratio")
    # Moving an entire estimate to another date preserves its weight identity.
    # The cone grows with age and its exposure is independent of the abundance prior.
    ratios = dense.pivot(index=["shape", "date_Gyr"], columns="mu0_prior", values="cone_ratio_to_today")
    ratios = ratios.sort_index()
    if not ratios[PRIORS[0]].equals(ratios[PRIORS[1]]):
        raise ValueError("Decision-date cone ratios disagree between abundance priors")
    if (ratios[PRIORS[0]].groupby(level="shape").diff() <= 0).any():
        raise ValueError("Decision-date cone ratios must increase with age within each shape")
    check(
        "Dense decision dates vs evidence weights",
        dense.posterior_percent,
        100 * dense.high_q_weight / dense.total_weight,
        1e-9,
        "percentage points",
        "table consistency",
        dense.set_index(keys).index,
    )

    cooked = pair(result("cook_fixed_p1"), reference("cook_fixed_p1"), ["mu_prior", "q_prior"], 8)
    for column in ("Pr_q_ge_90", "Pr_inside_quiet"):
        check(
            "Cook fixed-p posterior " + column,
            cooked[column + "_x"],
            cooked[column + "_y"],
            # Only the historical soft-cutoff high-q comparison needs an
            # extra allowance for the old interpolation below mu=100.
            np.where((column == "Pr_q_ge_90") & (cooked.mu_prior == "Soft cutoff"), 3e-7, 1e-7),
            "probability",
            "archived pre-bound integration",
        )

    archived = pd.DataFrame(
        [(row["mu"], cell["q"], cell["quiet_probability"]) for row in low_rates for cell in row["cells"]],
        columns=["mu", "q", "quiet_probability"],
    )
    fixed = result("hanson_fixed_occupancy")
    expected_cells = pd.MultiIndex.from_product(
        [[0.1, 1.0, 10.0, 100.0, 1000.0], [0.0, 0.0001, 0.1, 0.5, 0.9, 0.99, 1.0]], names=["mu", "q"]
    )
    if not fixed.set_index(["mu", "q"]).index.sort_values().equals(expected_cells):
        raise ValueError("Unexpected or missing cells in the Hanson occupancy table")
    joined = pair(archived, fixed, ["mu", "q"], 18)
    check(
        "Hanson stratified quiet occupation",
        joined.inside_probability_or_lower_estimate,
        joined.quiet_probability,
        1e-12,
        "probability",
        "original histories",
    )

    # The original 18-cell reference predates the 0.01% column. Compare its
    # low-rate entries with the pooled percentages from check_probabilities.py.
    small_q = fixed.loc[fixed.q == 0.0001].set_index("mu")
    check(
        "Hanson quiet occupation at q = 0.01%",
        100 * small_q.loc[[0.1, 1, 10], "inside_probability_or_lower_estimate"],
        [0.00012548467828180917, 0.0013005914349455596, 0.021756407832912016],
        1e-12,
        "percentage points",
        "pooled stratified histories",
    )


def check_frequencies_and_territories(result: Result, check: Check) -> None:
    """Check planet counts, prior-B allocations and the eight-shape quantiles."""
    # Unsuppressed frequencies are proportional to abundance at fixed shape.
    planets = result("planet_frequencies")
    scaled = planets.planets_per_civilization * planets.mu0
    check(
        "Inverse scaling of planets per civilization with abundance",
        scaled / scaled.groupby(planets["shape"]).transform("first"),
        1.0,
        1e-12,
        "ratio",
        "analytic",
    )
    check(
        "Reciprocal planet frequencies",
        planets.civs_per_planet * planets.planets_per_civilization,
        1.0,
        1e-12,
        "ratio",
        "analytic",
    )

    # With 999 purely grabby runs per quiet-allowed run, the mixture gives prior B.
    allocation = result("simulation_allocation")
    if not ((allocation.grabby_runs == 999) & (allocation.quiet_allowed_runs == 1)).all():
        raise ValueError("Unexpected mixture in the simulation allocation")
    occupation = result("eight_shape_occupancy").query("q_prior == 'B'")
    joined = pair(allocation, occupation, ["shape", "mu0_prior"], 6)
    check(
        "Simulated observer allocation and equivalent mixture prior",
        joined.inside_percent_x,
        joined.inside_percent_y,
        1e-10,
        "percentage points",
        "analytic",
    )

    f = reference("eight_shape_quantiles")
    f["shape"] = f.emergence_shape.map(
        {
            "Cook, 1 step": "cook1",
            "Cook, 2 steps": "cook",
            "Hanson et al., 6 steps": "hanson",
            "Cook, 4 steps": "cook4",
            "Olson": "olson",
            "Hanson et al., 12 steps": "hanson12",
            "Hanson et al., no delay": "hanson_undelayed",
            "Cook, no delay": "cook_unadjusted",
        }
    )
    names = {
        "Stellar mass per territory": "stellar_mass_MW",
        "Comoving distance to origin of first expansion to reach our location": "distance_Mly",
        "Civilizations at our stage per Milky Way stellar mass to date": "civs_per_MW",
        "Civilizations at our stage per quiet territory to date": "civs_per_quiet_territory",
    }
    f["metric"] = f.quantity.map(names)
    t = pair(f, result("eight_shape_territories"), ["shape", "mu0_prior", "metric"], 64)
    check(
        "Eight-shape original unrounded quantiles",
        np.concatenate([t[c] / t["posterior_" + c] - 1 for c in ("p05", "median", "p95")]),
        0,
        1e-10,
        "relative",
        "original seeds",
    )


def check_point_weights(result: Result, check: Check, low_rates: list[OccupancyRow]) -> None:
    """Check controls, censored estimates and the worked examples."""
    for sh, grid, measure in (
        ("cook", "cook_grid", "relative_SIA_weight"),
        ("olson", "olson_grid", "weight"),
    ):
        x = reference(grid)
        allpts = result(sh + "_point_weights")
        t = pair(x, allpts, ["mu", "q"], len(x))
        a, b = t[measure + "_x"], t[measure + "_y"]
        if not a.isna().equals(b.isna()):
            raise ValueError("Censoring differs for " + grid)
        finite = np.isfinite(a) & (a > 0)
        check(
            sh + " positive point weights",
            b[finite] / a[finite] - 1,
            0,
            1e-8,
            "relative",
            "original histories",
        )
    h = json.loads((REF / "hanson_tables.json").read_text(encoding="utf-8"))
    check_examples(result, check, h["point_weights"]["results"])
    t = pair(pd.DataFrame(h["point_weights"]["results"]), result("hanson_point_weights"), ["mu", "q"], 144)
    # This point uses the weight archived with the stratified occupation run.
    stratified = (t.mu == 10) & (t.q == 0.1)
    point = t.loc[stratified].iloc[0]
    expected_weight = next(
        cell["relative_SIA_weight"]
        for row in low_rates
        if row["mu"] == 10
        for cell in row["cells"]
        if cell["q"] == 0.1
    )
    if point.status_y != "stratified counts and exact controls" or not 0 < point.SE_y < point.SE_x:
        raise ValueError("Unexpected Hanson weight method or sampling error at mu=10, q=0.1")
    check(
        "Hanson weight at mu=10 and q=0.1",
        point.relative_weight_y / expected_weight - 1,
        0,
        1e-9,
        "relative",
        "pooled stratified histories",
    )
    t = t.loc[~stratified]
    if not (t["status_x"] == t["status_y"]).all():
        raise ValueError("Changed Hanson rare-event status")
    a, b = t.relative_weight_x, t.relative_weight_y
    check("Hanson positive point weights", b[a > 0] / a[a > 0] - 1, 0, 1e-9, "relative", "original histories")
    bounds = t.upper_estimate_x.notna()
    auxiliary = result("hanson_weight_bounds")
    aux = auxiliary.set_index("mu", verify_integrity=True).loc[t.loc[bounds, "mu"]]
    if not (t.loc[bounds, "q"].to_numpy() <= aux.q_aux.to_numpy()).all():
        raise ValueError("A Hanson threshold estimate uses a lower quiet fraction")
    np.testing.assert_array_equal(t.loc[bounds, "q_aux_y"].to_numpy(), aux.q_aux.to_numpy())
    np.testing.assert_allclose(
        t.loc[bounds, "upper_estimate_y"].to_numpy(),
        (aux.relative_weight + 5 * aux.SE).to_numpy(),
        rtol=1e-10,
        atol=0,
    )
    check(
        "Hanson quoted upper estimates",
        t.upper_estimate_y[bounds] / t.upper_estimate_x[bounds] - 1,
        0,
        1e-9,
        "relative",
        "original histories",
    )


def check_speed_tables(result: Result, check: Check) -> None:
    """Compare speed posteriors and joint bins with the archived runs."""
    f = reference("hanson_speed").rename(columns={"speed_prior_or_fixed_value": "speed"})
    f.mu0_prior = f.mu0_prior.map(PRIOR_NAMES)
    t = pair(f, result("benchmark_speed").query("shape=='hanson'"), ["mu0_prior", "q_prior", "speed"], 32)
    current = t.loc[t.speed != "0.5"]
    check(
        "Hanson speed table",
        current.q_ge_90_percent_y,
        current.q_ge_90_percent_x,
        0.0002,
        "percentage points",
        "archived numerical table",
    )
    # The archived half-speed comparison used its own full-q and high-q grid integrals.
    # Replay those integrals at their original tolerance after switching to fixed-count histories.
    from .fixed import hanson, quadrature
    from .kernel_bounds import poisson_bins

    y, dy = quadrature()
    mu = 10.0**y
    grid = hanson.Integrands()
    use = y >= -1
    integrals = np.empty((len(mu), 2))
    integrals[use] = grid(y[use])[:, 10:12]

    def baseline(abundance: np.ndarray) -> np.ndarray:
        bins = poisson_bins(abundance, Q_EDGES)
        return np.column_stack((bins.sum(axis=1), bins[:, 3:].sum(axis=1)))

    correction = grid(np.array([-1.0]))[:, 10:12] - baseline(np.array([0.1]))
    integrals[~use] = baseline(mu[~use]) + (mu[~use, None] / 0.1) ** 2 * correction
    half = t.loc[t.speed == "0.5"].set_index(["mu0_prior", "q_prior"])
    for prior in PRIORS:
        weights = dy * mu * prior_tail(y, prior)
        total, high = weights @ integrals
        atom = weights @ np.exp(-mu)
        restored = [100 * eps * high / (eps * total + (1 - eps) * atom) for eps in Q_PRIORS.values()]
        check(
            "Hanson archived half-speed integration, " + prior,
            restored,
            half.loc[prior].loc[list(Q_PRIORS), "q_ge_90_percent_x"],
            0.0002,
            "percentage points",
            "archived numerical table",
            Q_PRIORS,
        )
    fitted = (
        result("fixed_headlines").query("shape == 'hanson' and p == 'uniform'").set_index(half.index.names)
    )
    check(
        "Hanson half-speed table vs fixed-count integration",
        half.q_ge_90_percent_y,
        fitted.loc[half.index, "q_ge_90_percent"],
        1e-10,
        "percentage points",
        "table consistency",
        half.index,
    )
    f = reference("cook_speed").melt(
        id_vars=["Prior over μ₀", "Prior over q"], var_name="speed", value_name="target"
    )
    f = f.rename(columns={"Prior over μ₀": "mu0_prior", "Prior over q": "q_prior"})
    f.speed = f.speed.str.replace("v = ", "", regex=False).replace({"Uniform v": "uniform"})
    t = pair(f, result("benchmark_speed").query("shape=='cook'"), ["mu0_prior", "q_prior", "speed"], 32)
    check("Cook speed table", t.q_ge_90_percent, t.target, 1e-7, "percentage points", "original histories")
    f = reference("hanson_qv")
    f.mu0_prior = f.mu0_prior.map(PRIOR_NAMES)
    f = f.rename(columns={"q_is_atom": "q_atom"})
    g = result("hanson_q_speed_joint")
    for u in (f, g):
        u["v"] = u.v_lower.round(3)
        u["q"] = u.q_lower.round(7)
    t = pair(f, g, ["mu0_prior", "q_prior", "v", "q", "q_atom"], 660)
    check(
        "Hanson joint q and v bars",
        t.posterior_percent_y,
        t.posterior_percent_x,
        1e-9,
        "percentage points",
        "original speed nodes",
    )
    t = pair(reference("hanson_speed_marginal"), result("hanson_marginal_speed"), ["mu0_prior", "q_prior"], 8)
    check(
        "Hanson posterior v above 0.5",
        100 * t.P_v_gt_0_5_y,
        100 * t.P_v_gt_0_5_x,
        1e-8,
        "percentage points",
        "original speed nodes",
    )


def check_percentiles(result: Result, check: Check) -> None:
    """Check every conditional percentile against its own posterior run."""
    # Check the export against the *same* run at full precision. The separate
    # simulation comparisons below allow sampling variation. Panels 2 and 3
    # use realized histories, so the first-stage quantiles are only proxies.
    panels = [1, 4, 5, 6, 7, 8]
    columns = ["p05", "median", "p95"]
    all_keys = pd.MultiIndex.from_product([PRIORS, list(range(1, 9))], names=["mu0_prior", "panel"])
    keys = pd.MultiIndex.from_product([PRIORS, panels], names=all_keys.names)
    cells = [(prior, panel, column) for prior, panel in keys for column in columns]
    for sh in MAIN:
        table = result(sh + "_conditional_full")
        indexed = table.set_index(list(all_keys.names), verify_integrity=True)
        if not indexed.index.sort_values().equals(all_keys) or not table["shape"].eq(sh).all():
            raise ValueError(f"Unexpected {sh} conditional posterior rows")
        exported = indexed.loc[keys, columns].to_numpy()
        with np.load(cache_source(sh) / "summary.npz") as summary:
            saved = summary["quantiles"][:, np.array(panels) - 1, :].reshape(-1, 3)
        check(
            sh + " conditional percentiles from the same run",
            exported / saved - 1,
            0,
            1e-12,
            "relative",
            "stored full-posterior quantiles",
            identifiers=cells,
        )

        # For panels 2 and 3, replay the second stage from the actual draws.
        # The stored first-stage quantiles here are only proposal targets.
        with TemporaryDirectory() as tmp:
            replay(Path(tmp), sh, cache_source(sh), quiet=True)
            realized = pd.read_csv(Path(tmp) / "realized_quantiles.csv")
        # A second anchor protects against a change to the inversion itself.
        # Both the replay and its export can move together under such a change.
        recorded = reference("realized_quantiles")
        fields = ["mu0_prior", "metric", "p"]
        reference_rows = recorded.loc[recorded["shape"] == sh]
        audit = pair(realized, reference_rows, fields, 12)
        # Recompute the uncertainty and sensitivity columns as well. Allow
        # tiny cancellation errors when subtracting nearly identical dates.
        for field in recorded.columns.difference([*fields, "shape", "estimate"]):
            if field not in realized:
                if reference_rows[field].notna().any():
                    raise ValueError(f"Missing {sh} diagnostic {field}")
                continue
            np.testing.assert_allclose(
                audit[field + "_x"].to_numpy(dtype=float),
                audit[field + "_y"].to_numpy(dtype=float),
                rtol=1e-6,
                atol=1e-10,
                equal_nan=True,
                err_msg=f"Changed {sh} quantile diagnostic {field}",
            )
        check(
            sh + " monotone quantile inversion",
            audit.estimate_x / audit.estimate_y - 1,
            0,
            1e-10,
            "relative",
            "recorded monotone estimates",
            identifiers=list(audit[fields].itertuples(index=False, name=None)),
        )
        realized["panel"] = realized.metric + 1
        corrected = realized.pivot(index=["mu0_prior", "panel"], columns="p", values="estimate")
        realized_keys = pd.MultiIndex.from_product([PRIORS, [2, 3]], names=all_keys.names)
        expected = corrected.loc[realized_keys, [0.05, 0.5, 0.95]].to_numpy()
        exported = indexed.loc[realized_keys, columns].to_numpy()
        check(
            sh + " realized launch counts and dates",
            exported / expected - 1,
            0,
            1e-12,
            "relative",
            "corrected launch histories",
            identifiers=[(*key, col) for key in realized_keys for col in columns],
        )


def check_outcomes(result: Result, check: Check) -> None:
    """Compare outcomes with the archived figure data."""
    outcomes = result("benchmark_outcomes")
    for sh in ("olson", "cook"):
        ref = reference(sh + "_full")
        f = ref[ref.figure < 3].rename(columns={"series_or_panel": "category"})
        t = pair(f, outcomes[outcomes["shape"] == sh], ["figure", "mu0_prior", "q_prior", "category"], 64)
        check(
            sh + " explanations and outcomes",
            t.posterior_percent_y,
            t.posterior_percent_x,
            0.08 if sh == "olson" else 1e-7,
            "percentage points",
            "independent simulation" if sh == "olson" else "original spatial moments",
        )
        f = ref[ref.figure == 3].rename(columns={"series_or_panel": "panel"})
        t = pair(f, result(sh + "_conditional_full"), ["mu0_prior", "panel"], 16)
        if sh == "cook":
            # The historical Cook date export predates monotone inversion.
            # Compare like with like at the original tolerance. The six current
            # dates have separate replay and recorded-estimate checks above.
            legacy = pd.read_csv(ROOT / "original/full_posterior/realized_quantiles.csv")
            archived = legacy.loc[legacy.metric == 2].pivot(index="mu0_prior", columns="p", values="estimate")
            dates = t.loc[t.panel == 3].set_index("mu0_prior")
            check(
                "cook archived date export before monotone inversion",
                archived.loc[dates.index, [0.05, 0.5, 0.95]].to_numpy()
                / dates[["p05_x", "median_x", "p95_x"]].to_numpy()
                - 1,
                0,
                1e-8,
                "relative",
                "original spatial histories",
            )
            t = t.loc[t.panel != 3]
        errors: list[float] = []
        for m in ("p05", "median", "p95"):
            expected = t[m + "_x"]
            if sh == "olson":
                expected = t[m + "_at_172931"].fillna(expected)
            errors.extend(t[m + "_y"] / expected - 1)
        check(
            sh + " conditional distributions against historical figures",
            errors,
            0,
            0.02 if sh == "olson" else 1e-8,
            "relative",
            "independent spatial histories" if sh == "olson" else "original spatial histories",
        )
    f = reference("hanson_own_expansion")
    f.mu0_prior = f.mu0_prior.map(PRIOR_NAMES)
    names = [
        "P_intrinsic_inside_quiet",
        "P_prevented_by_quiet",
        "P_intrinsic_outside_quiet",
        "P_initiates_expansion",
    ]
    f = f.melt(id_vars=["mu0_prior", "q_prior"], value_vars=names, var_name="name", value_name="p")
    f["category"] = f.name.map({k: i + 1 for i, k in enumerate(names)})
    t = pair(f, outcomes.query("shape=='hanson' and figure==2"), ["mu0_prior", "q_prior", "category"], 32)
    check(
        "Hanson dispositions and own expansion",
        t.posterior_percent,
        100 * t.p,
        1e-8,
        "percentage points",
        "original speed nodes",
    )
    # Conditional on no launches, the probability of no other civilization depends
    # only on the abundance prior. The shared posterior normalizer cancels.
    no_other_share = {}
    for prior in PRIORS:
        no_launch, _, no_other = exact_evidence(prior)
        no_other_share[prior] = no_other / no_launch
    for name in ("outcomes", "benchmark_outcomes", *(shape + "_full_outcomes" for shape in MAIN)):
        table = result(name)
        panel = table.groupby(["shape", "mu0_prior", "q_prior", "figure"])
        if not (table.category.isin([1, 2, 3, 4]).all() and panel.size().eq(4).all()):
            raise ValueError(f"{name} must have four categories per outcome panel")
        totals = panel.posterior_percent.sum()
        check(name + " sums", totals, 100, 1e-8, "percentage points", "normalization", totals.index)
        # Inside observers either would not expand or are prevented from doing so.
        keys = ["shape", "mu0_prior", "q_prior"]
        cases = table.pivot(index=keys, columns=["figure", "category"], values="posterior_percent")
        first, second = ("explanations", "own_expansion") if name == "outcomes" else (1, 2)
        check(
            name + " inside vs two civilization outcomes",
            cases[first, 1],
            cases[second, 1] + cases[second, 2],
            1e-10,
            "percentage points",
            "table consistency",
            cases.index,
        )
        check(
            name + " no other civilization given no launches",
            cases[first, 4] / (cases[first, 3] + cases[first, 4]),
            cases.index.get_level_values("mu0_prior").map(no_other_share),
            1e-10,
            "probability",
            "analytic",
            cases.index,
        )
    for name, grp in (
        ("fixed_q_intrinsic_joint", ["shape", "q_prior", "mu0_prior"]),
        ("hanson_q_speed_joint", ["q_prior", "mu0_prior"]),
    ):
        g = result(name)
        check(
            name + " sums",
            g.groupby(grp).posterior_percent.sum(),
            100,
            1e-8,
            "percentage points",
            "normalization",
        )
        if g.posterior_percent.min() < -1e-9:
            raise ValueError("Negative posterior probability in " + name)


def check_selection(result: Result, check: Check) -> None:
    """Check the mixed prior, the SSA comparison and joint probabilities."""
    f = reference("mixed_prior_and_selection").copy()
    f.q_prior = f.q_prior.replace({"Proposed": "50% at zero, 49% below 0.999, 1% at or above 0.999"})
    f.mu0_prior = f.mu0_prior.replace({"log_uniform": "Log-uniform", "soft_cutoff_7": "Soft cutoff"})
    # P(high and inside) = P(high) - P(outside) P(high | outside).
    # All three terms come from the separate archived export.
    f["high_q_and_inside_given_evidence_pct"] = (
        f.high_q_given_evidence_pct
        - (100 - f.inside_quiet_given_evidence_pct) * f.high_q_given_outside_and_evidence_pct / 100
    )
    t = pair(f, result("full_headlines"), ["shape", "mu0_prior", "q_prior"], 30)
    probabilities = [c for c in f.columns if c.endswith("_pct")]
    for name in probabilities:
        check(
            "Full posterior " + name,
            t[name + "_y"],
            t[name + "_x"],
            1e-8,
            "percentage points",
            "original mixed-prior moments",
        )
    alternative = result("alternative_q_prior")
    source = f.loc[f.q_prior == "50% at zero, 49% below 0.999, 1% at or above 0.999"]
    alternative = pair(alternative, source, ["shape", "mu0_prior", "q_prior"], 6)
    for column in probabilities:
        check(
            "Alternative prior " + column,
            alternative[column + "_x"],
            alternative[column + "_y"],
            1e-8,
            "percentage points",
            "original mixed-prior moments",
        )
    # The original sensitivity run summed matching, outside and high-q weights
    # directly on each draw. The replay uses the three saved q bins instead.
    declining = pair(
        result("declining_q_prior"), reference("declining_q_prior"), ["shape", "mu0_prior", "q_prior"], 12
    )
    for column in (
        "prior_q_ge_90_pct",
        "posterior_q_ge_90_pct",
        "posterior_inside_pct",
        "se_q_ge_90_pp",
        "se_inside_pp",
    ):
        check(
            "Declining prior comparison " + column,
            declining[column + "_x"],
            declining[column + "_y"],
            1e-8,
            "percentage points",
            "original per-draw estimates",
        )
    comparison = result("ssa_comparison")
    if len(comparison) != 6:
        raise ValueError("Expected the six SSA comparison rows from the essay")
    raw_ssa = pd.read_csv(ROOT / "original/ssa/results.csv")
    selected = raw_ssa.loc[
        (raw_ssa.reference == "our_date")
        & (raw_ssa.speed == "uniform")
        & (raw_ssa.p_prior == "uniform")
        & (raw_ssa.mu0_prior == "Soft cutoff")
    ]
    ssa = pair(comparison, selected, ["shape", "q_prior"], 6)
    sia = pair(comparison, f.loc[f.mu0_prior == "Soft cutoff"], ["shape", "q_prior"], 6)
    for column, source in (("ssa_q_ge_90_pct", "q_ge_0.9"), ("ssa_inside_quiet_pct", "inside_quiet")):
        check(
            "Same-date SSA " + source,
            ssa[column],
            ssa[source],
            1e-10,
            "percentage points",
            "original SSA simulation",
        )
    for column, source in (
        ("sia_q_ge_90_pct", "high_q_given_evidence_pct"),
        ("sia_inside_quiet_pct", "inside_quiet_given_evidence_pct"),
    ):
        check(
            "SIA in the SSA comparison " + source,
            sia[column],
            sia[source],
            1e-8,
            "percentage points",
            "original mixed-prior moments",
        )
    prior_mass = ssa.q_prior.map({"Uniform": 10.0, "A": 0.1})
    check(
        "SSA comparison prior probability for q >= 90%",
        ssa.prior_q_ge_90_pct,
        prior_mass,
        1e-12,
        "percentage points",
        "analytic",
    )
    joint = t.high_q_and_inside_given_evidence_pct_y
    if not (
        (joint <= t.high_q_given_evidence_pct_y + 1e-10)
        & (joint <= t.inside_quiet_given_evidence_pct_y + 1e-10)
        & (joint >= 0)
    ).all():
        raise ValueError("Invalid high-q and quiet-territory joint probability")
    example = result("sia_example").set_index("hypothesis", verify_integrity=True)
    if set(example.index) != {"A", "B", "C"}:
        raise ValueError("Expected hypotheses A, B and C in sia_example")
    check(
        "Introductory SIA example",
        example.loc[["A", "B", "C"], "posterior_percent"],
        [62.5, 25.0, 12.5],
        1e-9,
        "percentage points",
        "analytic",
    )


def check_occupancy(result: Result, check: Check) -> None:
    """Check geometry, small-q diagnostics and high-abundance bounds."""
    fixed = result("hanson_fixed_occupancy")
    small_q = fixed.loc[fixed.q == 0.0001].set_index("mu")
    shape = result("shape_constants").set_index("shape").loc[["hanson", "olson", "cook"]]
    check(
        "Main shape light-cone integrals",
        shape.mu0_per_A_Gly3_Gyr,
        [74.5448, 1542.1306, 243.4748],
        0.00006,
        "Gly³ Gyr",
        "original geometry",
    )
    occ = result("hanson_small_q_checks")
    if not {"ln_outside_upper_tangent", "method"}.issubset(occ):
        raise ValueError("Rebuild hanson_small_q_checks.csv with the extended histories")
    inside = occ.inside_probability_lower_estimate
    primary = occ.ln_outside_probability_upper_estimate
    if (
        len(occ) != 21
        or not (inside > 0.999).all()
        or not np.allclose(inside, -np.expm1(primary), rtol=0, atol=1e-15)
    ):
        raise ValueError("Unexpected low-q occupancy diagnostic")
    # The extrapolations remain diagnostics even where a direct run is available.
    stress = occ.ln_outside_upper_steeper_slope
    tangent = occ.ln_outside_upper_tangent
    low = occ.q_min == 0.0001
    extended = low & (occ.mu == 10000)
    if not (
        (occ.loc[low, "q_max"] == 0.01).all()
        and (occ.loc[extended, "method"] == "extended tempered histories").all()
        and (occ.loc[low & ~extended, "method"] == "tangent extrapolation").all()
        and (occ.loc[~low, "method"] == "tempered histories").all()
        and np.array_equal(primary[~extended], tangent[~extended])
    ):
        raise ValueError("Unexpected small-q estimation method or interval")
    if not (
        (stress >= tangent).all() and (stress <= 0).all() and np.array_equal(stress[~low], tangent[~low])
    ):
        raise ValueError("Inconsistent small-q slope sensitivity")
    by_mu = occ[low].set_index("mu", verify_integrity=True).loc[[100, 1000, 10000]]
    if not np.allclose(
        by_mu[["ln_outside_upper_tangent", "ln_outside_upper_steeper_slope"]],
        [
            [-36.2769519859169, -33.37211991065931],
            [-226.4317975705547, -212.88085930853725],
            [-45.19779362428585, 0.0],
        ],
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError("Unexpected small-q slope sensitivity")
    check_extended_histories(primary[extended], check)
    # Both high-rate cells round to 100%. The archived log estimates distinguish them.
    high = small_q.loc[[100, 1000]]
    interval = occ.loc[(occ.q_min == 0.0001) & (occ.q_max == 0.01)]
    interval = interval.set_index("mu", verify_integrity=True).loc[high.index]
    check(
        "Hanson outside upper estimates at q = 0.01%",
        high.ln_outside_probability_or_upper,
        [-36.2769519859169, -226.4317975705547],
        1e-9,
        "log probability",
        "archived rare-event estimates",
    )
    if not (
        np.array_equal(high.inside_probability_or_lower_estimate, interval.inside_probability_lower_estimate)
        and np.array_equal(
            high.ln_outside_probability_or_upper, interval.ln_outside_probability_upper_estimate
        )
    ):
        raise ValueError("The Hanson 0.01% column disagrees with the rare-event interval estimates")
    if not np.allclose(
        high.inside_probability_or_lower_estimate,
        -np.expm1(high.ln_outside_probability_or_upper),
        rtol=0,
        atol=1e-15,
    ):
        raise ValueError("Inconsistent inside and outside estimates in the Hanson 0.01% column")
    bound = result("hanson_high_abundance_occupancy_bound")
    if sorted(bound.mu) != [5e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10] or not (bound.q_min == 0.0001).all():
        raise ValueError("Unexpected high-abundance occupancy grid")
    # Allow for the observed quadrature change and require P(outside) below one in a billion.
    log_upper = bound.ln_outside_probability_upper + bound.absolute_quadrature_change
    if (bound.absolute_quadrature_change < 0).any() or not (log_upper < np.log(1e-9)).all():
        raise ValueError("High-abundance change-of-measure bound must give P(outside) < 1e-9")


def check_independent_estimators(result: Result, check: Check) -> None:
    """Compare estimates from independent spatial simulations."""
    f = result("eight_shape_occupancy_independent")
    keys = ["shape", "mu0_prior", "q_prior"]
    occupancy = result("eight_shape_occupancy")
    # The published Olson probabilities now use the 64-scramble run. Compare
    # them with the separate 32-scramble run rather than with themselves.
    olson = result("olson_full_outcomes").query("figure == 1 and category == 1")
    independent = pd.concat(
        [
            f.loc[f["shape"] != "olson", [*keys, "inside_percent"]],
            olson[[*keys, "posterior_percent"]].rename(columns={"posterior_percent": "inside_percent"}),
        ]
    )
    t = pair(independent, occupancy, keys, 64)
    check(
        "Independent eight-shape occupancy",
        t.inside_percent_x,
        t.inside_percent_y,
        0.05,
        "percentage points",
        "independent spatial histories",
    )
    primary = occupancy.query("shape == 'olson'").set_index(keys).inside_percent
    benchmark = result("benchmark_outcomes").query("shape == 'olson' and figure == 1 and category == 1")
    for name, estimate in (
        ("seeded occupancy", f.query("shape == 'olson'").set_index(keys).inside_percent),
        ("empty skies", benchmark.set_index(keys).posterior_percent),
    ):
        check(
            "Olson occupancy vs " + name,
            primary,
            estimate.reindex(primary.index),
            1e-10,
            "percentage points",
            "table consistency",
            primary.index,
        )
    paired = result("speed_estimators")
    for shape, tolerance in (("hanson", 0.01), ("cook", 0.01), ("olson", 0.05)):
        points = paired[(paired["shape"] == shape) & paired.separate_estimate]
        expected = 16 if shape == "olson" else 32
        if len(points) != expected:
            raise ValueError(f"Missing independent speed estimate for {shape}")
        check(
            shape + " speed estimators",
            points.q_ge_90_percent_primary,
            points.q_ge_90_percent_spatial,
            tolerance,
            "percentage points",
            "independent spatial histories",
        )


def verification_report(rows: list[list[object]]) -> pd.DataFrame:
    """Summarize numerical comparisons by method."""
    report = pd.DataFrame(
        rows,
        columns=["calculation", "comparison", "values_checked", "passed", "max_absolute_difference", "unit"],
    )
    kinds = {
        "probability range": "probability range checks",
        "joint cell integration": "fixed-speed joint cell comparisons",
        "analytic": "analytic and normalization checks",
        "normalization": "analytic and normalization checks",
        "table consistency": "cross-table and integration checks",
        "unbinned prior integration": "cross-table and integration checks",
    }

    def category(kind: str) -> str:
        if kind.startswith("independent"):
            return "independent estimator comparisons"
        return kinds.get(kind, "archive and original-seed comparisons")

    report["category"] = report.comparison.map(category)
    return report


def verify(results: Path, spatial_replays: int = 0, *, report_dir: Path | None = None) -> None:
    """Replace old reports and fail if any scheduled comparison fails."""
    if not results.is_dir():
        raise ValueError(f"Results directory does not exist or is not a directory: {results}")
    out = report_directory(results, report_dir)
    out.mkdir(parents=True, exist_ok=True)
    clear_reports(out)
    try:
        report = numerical_checks(results)
    except (Exception, SystemExit):
        (out / "verification_summary.csv").write_text(
            "category,values_checked,passed\nVerification aborted before completion,1,0\n",
            encoding="utf-8",
        )
        raise
    report.to_csv(out / "verification.csv", index=False)
    counts = report.groupby("category")[["values_checked", "passed"]].sum()
    for name, row in counts.iterrows():
        print(f"  {name}: {row.passed}/{row.values_checked}", flush=True)
    counts.loc["fresh spatial files resimulated in this invocation"] = [spatial_replays, spatial_replays]
    counts.to_csv(out / "verification_summary.csv")
    failures = int((report.values_checked - report.passed).sum())
    if failures:
        raise ValueError(f"{failures} checks failed. See {out / 'verification.csv'}")
    print(f"Fresh spatial cache files compared in this invocation: {spatial_replays}.", flush=True)
