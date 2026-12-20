"""Replay archived analyses in a temporary tree and give their tables stable names."""

import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from .common import (
    MAIN,
    Q_PRIORS,
    ROOT,
    exact_evidence,
    history_archive,
    matches_manifest,
    replay_environment,
)
from .eight_shapes import olson_outcomes
from .rare import checks as small_q_checks
from .rare import high_abundance

ORIGINAL = ROOT / "original"
PRIOR_NAMES = {"log_uniform": "Log-uniform", "soft_cutoff": "Soft cutoff", "soft_cutoff_7": "Soft cutoff"}
SHAPE_NAMES = {"Hanson et al.": "hanson", "Olson": "olson", "Cook": "cook"}


def invoke(directory: Path, *arguments: str | Path) -> None:
    """Run an archived script and surface its final diagnostics on failure."""
    run = subprocess.run(
        [sys.executable, *map(str, arguments)],
        cwd=directory,
        env=replay_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
    )
    if run.returncode:
        raise RuntimeError(f"{directory.name}/{arguments[0]} failed\n{run.stdout[-5500:]}")


def stage(work: Path, name: str, unpack: bool = False) -> Path:
    """Copy an archive to an isolated directory and optionally restore its histories."""
    target = work / name
    # Extract the archive into a clean tree even if a local simulation has
    # already produced histories or backups in the source checkout.
    ignored = ["__pycache__", "outputs"]
    if unpack:
        ignored.extend(["runs", "fixed_runs", "direct_runs"])
    shutil.copytree(
        ORIGINAL / name, target, ignore=shutil.ignore_patterns(*ignored), copy_function=shutil.copyfile
    )
    # copytree preserves directory modes even with copyfile. Only the staged
    # directories need write access when the installation is read-only.
    for directory, _, _ in target.walk():
        mode = directory.stat().st_mode
        if not mode & stat.S_IWUSR:
            directory.chmod(mode | stat.S_IWUSR)
    if name in {"cook_grid", "olson_grid"}:
        shutil.copyfile(ORIGINAL / "grid_batches.py", target / "grid_batches.py")
    if name == "cook_grid":
        shutil.copyfile(ROOT / "analysis/kernel_bounds.py", target / "kernel_bounds.py")
    if unpack:
        with history_archive(target) as archive:
            archive.extractall(target)
    return target


def read(path: Path) -> dict[str, Any]:
    """Read a JSON export from a staged run."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def write(frame: pd.DataFrame, out: Path, name: str) -> None:
    """Write one named scientific table without a pandas row index."""
    frame.to_csv(out / (name + ".csv"), index=False)


def hanson_tables(work: Path, out: Path) -> None:
    """Recompute the launch grid, likelihoods and occupancy diagnostics."""
    production = stage(work, "hanson_production")
    stage(work, "hanson_grid")
    tables = stage(work, "hanson_tables")
    middle = production / "sia_highmu"
    high = production / "sia_mu10"
    low = middle / "prior" / "extracted" / "sia_shifted_run"
    invoke(middle, "analyze_extension.py")
    invoke(high, "analyze_tables.py")
    weights = read(high / "results.json")

    # The grid's only first-origin importance estimate has a much larger
    # sampling error than the pooled fixed-count estimate for the same cell.
    invoke(tables, "check_probabilities.py")
    checks = read(tables / "quiet_probability_checks.json")["rows"]
    pooled = next(row["pooled"] for row in checks if row["mu"] == 10)
    cell = next(c for c in pooled if c["q"] == 0.1)
    point = next(r for r in weights["results"] if r["mu"] == 10 and r["q"] == 0.1)
    point.update(
        status="stratified counts and exact controls",
        relative_weight=cell["relative_SIA_weight"],
        SE=cell["relative_SIA_weight_SE"],
    )
    write(pd.DataFrame(weights["results"]), out, "hanson_point_weights")
    write(pd.DataFrame(weights["upper_estimates"]), out, "hanson_weight_bounds")
    invoke(tables, "recompute.py", "structural")
    invoke(tables, "recompute.py", "combine")
    invoke(tables, "compare_q_intrinsic.py")
    write(pd.DataFrame(read(tables / "structural.json")["rows"]), out, "hanson_launch_statistics")
    write(pd.DataFrame(read(tables / "q_vs_intrinsic.json")["rows"]), out, "matched_fraction_weights")

    rows = []
    for row in read(tables / "quiet_probabilities.json")["rows"]:
        for cell in row["cells"]:
            rows.append(
                [
                    row["mu"],
                    cell["q"],
                    cell["quiet_probability"],
                    np.nan,
                    "stratified counts and exact controls",
                ]
            )
    intervals = small_q_checks(low, out, ROOT / "data/hanson_small_q")
    intervals = intervals.set_index(["mu", "q_min", "q_max"], verify_integrity=True)
    previous = pd.DataFrame(read(low / "results.json")["results"])
    for mu in (100, 1000):
        cells = previous[previous.mu == mu].set_index("q")
        for q in (0.0, 0.0001, 0.1, 0.5, 0.9, 0.99, 1.0):
            if q == 0.0001:
                # The rare-event estimate covers the entire interval, including its lower endpoint.
                interval = intervals.xs((mu, q, 0.01))
                rows.append(
                    [
                        mu,
                        q,
                        interval.inside_probability_lower_estimate,
                        interval.ln_outside_probability_upper_estimate,
                        "rare-event lower estimate over 0.0001 <= q <= 0.01",
                    ]
                )
                continue
            if q != 0.1:
                cell = cells.loc[q]
                rows.append(
                    [
                        mu,
                        q,
                        cell.PQ,
                        cell.get("log_probability_unoccupied"),
                        cell.get("occupation_method") if q not in (0, 1) else "exact endpoint",
                    ]
                )
                continue
            # log E[q^K (1-J)] is convex in log q. The denominator increases with q.
            # Use archived stochastic normalizers; this is a numerical bound estimate.
            at = np.log(0.1 / 0.05) / np.log(0.5 / 0.05)
            shell = (1 - at) * cells.at[0.05, "log_unoccupied_weight"] + at * cells.at[
                0.5, "log_unoccupied_weight"
            ]
            log_upper = shell - cells.at[0.05, "logS"]
            rows.append(
                [
                    mu,
                    q,
                    -np.expm1(log_upper),
                    log_upper,
                    "lower estimate from bracketing the outside and total weights",
                ]
            )
    write(
        pd.DataFrame(
            rows,
            columns=[
                "mu",
                "q",
                "inside_probability_or_lower_estimate",
                "ln_outside_probability_or_upper",
                "method",
            ],
        ),
        out,
        "hanson_fixed_occupancy",
    )

    high_abundance(out)


def point_grids(work: Path, out: Path) -> None:
    """Rebuild Olson and Cook estimates from the archived histories."""
    olson = stage(work, "olson_grid")
    invoke(olson, "summarize.py", "--from-histograms")
    shutil.copyfile(olson / "results" / "weights.csv", out / "olson_point_weights.csv")
    cook = stage(work, "cook_grid", unpack=True)
    invoke(cook, "analyze.py")
    with (
        np.load(ORIGINAL / "cook_grid/results/posterior_kernels.npz") as retained,
        np.load(cook / "results/posterior_kernels.npz") as fresh,
    ):
        if set(fresh.files) != set(retained.files):
            raise ValueError("Cook kernel archive and reconstructed arrays differ in their names")
        for k in retained.files:
            # The fixed-count integrals are strictly positive, including some
            # far below the old grid's absolute tolerance.
            np.testing.assert_allclose(
                fresh[k], retained[k], rtol=1e-12, atol=0 if k == "by_count" else 1e-14
            )
    for source, target in (
        ("weights_and_territory", "cook_point_weights"),
        ("unconditional_launch_and_territory_statistics", "cook_launch_statistics"),
        ("posterior_summary", "cook_fixed_p1"),
        ("posterior_joint_bins", "cook_p1_joint"),
    ):
        shutil.copyfile(cook / "results" / (source + ".csv"), out / (target + ".csv"))


def ssa_comparison(sia: pd.DataFrame, out: Path) -> None:
    """Build the essay table from same-date SSA evidence and matching SIA results."""
    raw = pd.read_csv(ORIGINAL / "ssa/results.csv")
    continuous = raw.loc[
        (raw.reference == "our_date")
        & (raw.speed == "uniform")
        & (raw.p_prior == "uniform")
        & (raw.mu0_prior == "Soft cutoff")
        & (raw.q_prior == "Uniform")
    ].set_index("shape", verify_integrity=True)
    sia = sia.loc[sia.mu0_prior == "Soft cutoff"].set_index(["shape", "q_prior"], verify_integrity=True)

    rows = []
    for prior in ("Uniform", "A"):
        eps = Q_PRIORS[prior]
        for shape in MAIN:
            src = continuous.loc[shape]
            positive = eps * src.uniform_q_evidence
            positive_share = positive / (positive + (1 - eps) * src.atom_evidence)
            # Both events have zero joint probability on the all-grabby atom.
            match = cast("pd.Series[float]", sia.loc[(shape, prior)])
            rows.append(
                {
                    "q_prior": prior,
                    "prior_q_ge_90_pct": 10 * eps,
                    "shape": shape,
                    "ssa_q_ge_90_pct": positive_share * src["q_ge_0.9"],
                    "sia_q_ge_90_pct": match.high_q_given_evidence_pct,
                    "ssa_inside_quiet_pct": positive_share * src.inside_quiet,
                    "sia_inside_quiet_pct": match.inside_quiet_given_evidence_pct,
                }
            )
    write(pd.DataFrame(rows), out, "ssa_comparison")


def newer_tables(work: Path, out: Path) -> None:
    """Recompute date-conditioned, mixed-prior and SSA comparisons."""
    dated = stage(work, "decision_dates")
    invoke(dated, "calculate.py")
    f = pd.read_csv(dated / "outputs" / "quiet-expansion-by-date.csv")
    paper = f[
        (f.q_prior == "Uniform") & (f.speed_over_c == "uniform") & (f.condition == "Independently expands")
    ].copy()
    paper["shape"] = paper["shape"].map(SHAPE_NAMES)
    write(paper, out, "decision_dates")
    for shape in MAIN:
        archive = dated / "dense" / f"{shape}.npz"
        relative = f"original/decision_dates/dense/{archive.name}"
        if not matches_manifest(archive.read_bytes(), relative):
            raise ValueError(f"{relative} does not match SHA256SUMS")
    invoke(dated, "dense/replay.py")
    dense = "decision_dates_dense.csv"
    shutil.copyfile(dated / "outputs" / dense, out / dense)
    mixed = stage(work, "mixed_prior")
    invoke(mixed, "decision_weights.py", "--from-moments")
    f = pd.read_csv(mixed / "outputs" / "results.csv")
    f["mu0_prior"] = f.mu0_prior.map(PRIOR_NAMES)
    alternative = "50% at zero, 49% below 0.999, 1% at or above 0.999"
    f["q_prior"] = f.q_prior.replace({"Proposed": alternative})
    outside_fraction = 1 - f.inside_quiet_given_evidence_pct / 100
    f["high_q_and_inside_given_evidence_pct"] = (
        f.high_q_given_evidence_pct - outside_fraction * f.high_q_given_outside_and_evidence_pct
    )
    write(f, out, "full_headlines")
    write(f[f.q_prior == alternative], out, "alternative_q_prior")
    ssa_comparison(f, out)

    archive = mixed / "declining_moments.npz"
    relative = f"original/mixed_prior/{archive.name}"
    if not matches_manifest(archive.read_bytes(), relative):
        raise ValueError(f"{relative} does not match SHA256SUMS")
    invoke(mixed, "decision_weights.py", "--declining", "--from-moments")
    declining = pd.read_csv(mixed / "outputs" / "declining_results.csv")
    declining["mu0_prior"] = declining.mu0_prior.map(PRIOR_NAMES)
    # Compare priors using the same seeds and both emergence distributions.
    comparison = pd.concat([f[f.q_prior == "Uniform"], declining], ignore_index=True)
    comparison["prior_q_ge_90_pct"] = comparison.q_prior.map({"Uniform": 10, "Density 2(1-q)": 1})
    columns = {
        "high_q_given_evidence_pct": "posterior_q_ge_90_pct",
        "inside_quiet_given_evidence_pct": "posterior_inside_pct",
        "high_q_given_evidence_pct_mc_se": "se_q_ge_90_pp",
        "inside_quiet_given_evidence_pct_mc_se": "se_inside_pp",
    }
    selected = comparison[["shape", "mu0_prior", "q_prior", "prior_q_ge_90_pct", *columns]]
    write(selected.rename(columns=columns), out, "declining_q_prior")


def speeds(work: Path, out: Path) -> None:
    """Combine fixed-speed and marginal estimates across the benchmark shapes."""
    directory = stage(work, "hanson_speed")
    invoke(directory, "analyze_speed.py", "--from-nodes")
    invoke(directory, "qv_calculate.py")
    invoke(directory, "marginal_speed.py")
    all_rows = []
    for r in json.loads((directory / "all-speeds.json").read_text(encoding="utf-8")):
        if r["v"] in (0.1, 0.5, 0.9, "uniform"):
            all_rows.append(
                ["hanson", PRIOR_NAMES[r["mu0_prior"]], r["q_prior"], str(r["v"]), 100 * r["P90"]]
            )
    # The Hanson speed table reuses the more finely sampled fixed-v=.5 benchmark.
    fixed = pd.read_csv(out / "fixed_headlines.csv")
    for row in all_rows:
        if row[3] == "0.5":
            match = fixed[
                (fixed["shape"] == "hanson")
                & (fixed.mu0_prior == row[1])
                & (fixed.q_prior == row[2])
                & (fixed.p == "uniform")
            ]
            row[-1] = match.q_ge_90_percent.item()
    cook = stage(work, "cook_speed", unpack=True)
    invoke(cook, "posterior.py")
    for prior, qp, *values in pd.read_csv(cook / "Cook-speed-posterior.csv").itertuples(
        index=False, name=None
    ):
        all_rows.extend(
            ["cook", prior, qp, s, v] for s, v in zip(("0.1", "0.5", "0.9", "uniform"), values, strict=True)
        )
    independent = pd.read_csv(out / "speed_comparison.csv")
    # Use one estimate for the same Olson posterior wherever it is quoted.
    # The fixed-speed grid is integrated directly at 0.5c; the original full
    # moments integrate uniform v. Other speeds use the independent sampler.
    olson = independent[independent["shape"] == "olson"].copy()
    full = pd.read_csv(out / "full_headlines.csv")
    fixed_olson = fixed[(fixed["shape"] == "olson") & (fixed.p == "uniform")]
    full_olson = full[full["shape"] == "olson"]
    keys = ["mu0_prior", "q_prior"]
    for mode, source, column in (
        ("0.5", fixed_olson, "q_ge_90_percent"),
        ("uniform", full_olson, "high_q_given_evidence_pct"),
    ):
        selected = olson.speed == mode
        lookup = source.set_index(keys)[column]
        olson.loc[selected, "q_ge_90_percent"] = lookup.loc[
            pd.MultiIndex.from_frame(olson.loc[selected, keys])
        ].to_numpy()
    all_rows.extend(olson.to_numpy().tolist())
    primary = pd.DataFrame(all_rows, columns=independent.columns)
    write(primary, out, "benchmark_speed")
    selection_keys = ["shape", "mu0_prior", "q_prior", "speed"]
    paired = primary.merge(
        independent, on=selection_keys, validate="one_to_one", suffixes=("_primary", "_spatial")
    )
    sources = {"hanson": "original/hanson_speed", "cook": "original/cook_speed"}
    paired["primary_source"] = paired["shape"].map(sources).fillna("analysis/spatial.py")
    fixed_mask = paired["shape"].isin(["hanson", "olson"]) & paired.speed.eq("0.5")
    paired.loc[fixed_mask, "primary_source"] = "fixed_headlines.csv"
    paired.loc[paired["shape"].eq("olson") & paired.speed.eq("uniform"), "primary_source"] = (
        "full_headlines.csv"
    )
    paired["separate_estimate"] = paired.primary_source.ne("analysis/spatial.py")
    paired["difference_percentage_points"] = paired.q_ge_90_percent_primary - paired.q_ge_90_percent_spatial
    write(paired, out, "speed_estimators")
    result = read(directory / "qv_posterior_results.json")
    grid = []
    for r in result["records"]:
        for j, vs in enumerate(r["joint_probabilities"]):
            for i, prob in enumerate(vs):
                qlo, qhi = (0.0, 0.0) if i == 0 else result["q_edges"][i - 1 : i + 1]
                grid.append(
                    [
                        PRIOR_NAMES[r["mu0_prior"]],
                        r["q_prior"],
                        j / 10,
                        (j + 1) / 10,
                        i == 0,
                        qlo,
                        qhi,
                        100 * prob,
                    ]
                )
    write(
        pd.DataFrame(
            grid,
            columns=[
                "mu0_prior",
                "q_prior",
                "v_lower",
                "v_upper",
                "q_atom",
                "q_lower",
                "q_upper",
                "posterior_percent",
            ],
        ),
        out,
        "hanson_q_speed_joint",
    )
    shutil.copyfile(directory / "speed_posterior_summary.csv", out / "hanson_marginal_speed.csv")


def outcomes(work: Path, out: Path) -> None:
    """Combine the Hanson calculation, the 64-scramble Olson sample and the Cook full outcomes."""
    for name in ("hanson_speed", "hanson_tables"):
        if not (work / name).is_dir():
            stage(work, name)
    path = stage(work, "hanson_outcomes")
    invoke(path, "calculate_outcomes.py")
    invoke(path, "derive_four_outcomes.py")
    native = pd.read_csv(path / "four_outcome_probabilities.csv")
    den = pd.read_csv(path / "outcome_probabilities.csv")
    rows: list[list[object]] = []
    for row in native.to_dict("records"):
        prior = PRIOR_NAMES[row["mu0_prior"]]
        # The archived integrator includes e from the all-grabby reference normalization.
        total = (
            den[(den.mu0_prior == row["mu0_prior"]) & (den.q_prior == row["q_prior"])].evidence.item() / np.e
        )
        zero, _, no_other = exact_evidence(prior)
        inside = row["P_quiet_territory"]
        explanations = (inside, 1 - inside - zero / total, (zero - no_other) / total, no_other / total)
        own = (
            row["P_intrinsic_inside_quiet"],
            row["P_prevented_by_quiet"],
            row["P_intrinsic_outside_quiet"],
            row["P_initiates_expansion"],
        )
        for fig, values in enumerate((explanations, own), 1):
            rows.extend(["hanson", prior, row["q_prior"], fig, i + 1, 100 * v] for i, v in enumerate(values))
    cols = ["shape", "mu0_prior", "q_prior", "figure", "category", "posterior_percent"]
    frames = [pd.DataFrame(rows, columns=cols)]
    frames.append(olson_outcomes(ROOT / "data/eight_shapes"))
    frames.append(pd.read_csv(out / "cook_full_outcomes.csv"))
    write(pd.concat(frames, ignore_index=True), out, "benchmark_outcomes")
