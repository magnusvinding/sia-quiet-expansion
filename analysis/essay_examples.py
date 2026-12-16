"""Reproduce the worked examples in the essay from the numerical tables and dot counts."""

import argparse
import csv
import sys
from collections.abc import Iterator
from math import e, isclose, isfinite
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, TextIO, cast

import numpy as np
import pandas as pd
from scipy.stats import binom

if not TYPE_CHECKING and __spec__ is None:  # Also support python analysis/essay_examples.py
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .common import MAIN, PRIORS, ROOT, exact_evidence, geometry
from .result_tables import read_table

# SSA figure. Each region has matching observers and a broader reference class.
H1_MATCHES, H1_OBSERVERS = 6, 12
H2_MATCHES, H2_OBSERVERS = 2, 2


class DotCounts(NamedTuple):
    """Black dots in the FNC figure and the subset inside quiet territory."""

    matches: int
    inside: int


SCENARIO_A = DotCounts(matches=12, inside=9)
SCENARIO_B = DotCounts(matches=4, inside=1)


class HansonResults(NamedTuple):
    empty_probability: float
    weight_ratio: float
    odds_multipliers: dict[str, float]


Results = Path | dict[str, pd.DataFrame]
ExpansionRow = tuple[str, str, str, float, float, float, float]


class Examples(NamedTuple):
    density: float
    hanson: HansonResults
    expansion: list[ExpansionRow]
    regions: list[tuple[str, tuple[float, float, float]]]
    fnc: tuple[float, float, float]


def input_table(results: Results, name: str) -> pd.DataFrame:
    """Use the verifier's validated tables or read a standalone results directory."""
    if isinstance(results, dict):
        return results[name]
    return read_table(results / f"{name}.csv")


def positive_weight(table: pd.DataFrame, key: tuple[float, float] | tuple[str, str, str]) -> float:
    """Some rows allow only an upper bound. These examples need positive point estimates."""
    weight = float(table.at[key, "relative_weight"])
    if not isfinite(weight) or weight <= 0:
        row = ", ".join(f"{k}={v}" for k, v in zip(table.index.names, key, strict=True))
        raise ValueError(f"Expected a finite positive relative weight for {row}")
    return weight


def hanson_examples(results: Results) -> HansonResults:
    """Fixed speed v = 0.5. Each ratio uses weights with the same normalization."""
    quiet = input_table(results, "hanson_point_weights").set_index(["mu", "q"])
    intrinsic = input_table(results, "intrinsic_surface").set_index(["mu0", "intrinsic_nonexpansion"])
    # At p = 1 the relative weight is e * mu * P(empty skies).
    empty = positive_weight(quiet, (1e10, 0.99999)) / (e * 1e10)
    ratio = positive_weight(quiet, (1e4, 0.999)) / positive_weight(intrinsic, (1e4, 0.999))
    paths = input_table(results, "path_weights")
    weights = paths.set_index(["shape", "mu0_prior", "available_paths"])
    odds = {}
    for prior in PRIORS:
        both = positive_weight(weights, ("hanson", prior, "both"))
        p_only = positive_weight(weights, ("hanson", prior, "p_only"))
        odds[prior] = both / p_only
    return HansonResults(empty, ratio, odds)


def expansion_outcomes(results: Results) -> Iterator[ExpansionRow]:
    """SIA posteriors in percent, with uniform priors on p and v."""
    table = input_table(results, "benchmark_outcomes")
    own = table[(table.figure == 2) & (table.q_prior == "A")]
    pct = own.pivot(index=["shape", "mu0_prior"], columns="category", values="posterior_percent")
    for prior in PRIORS:
        # At q = 0, empty skies imply no expansionist can have blocked us.
        evidence, launch, _ = exact_evidence(prior)
        baseline = 100 * launch / evidence
        yield prior, "q = 0", "all", baseline, baseline, 0.0, 0.0
        for shape in MAIN:
            cells = cast("pd.Series[float]", pct.loc[(shape, prior), [1, 2, 3, 4]])
            if not cells.between(0, 100).all() or not isclose(sum(cells), 100, rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"Invalid expansion outcome percentages for {shape}, {prior}")
            intrinsic_inside, prevented, _, launched = cells
            would = prevented + launched
            if would == 0:
                raise ValueError(f"Cannot condition on zero probability of expansion for {shape}, {prior}")
            inside = intrinsic_inside + prevented
            yield prior, "A", shape, would, launched, inside, 100 * prevented / would


def h1_posteriors(n: int, *, equal_shares: bool = False) -> tuple[float, float, float]:
    """P(our region is H1) under narrow SSA, broad SSA and SIA."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("The region count must be a positive integer")
    if equal_shares and n % 2:
        raise ValueError("An exact 50/50 split requires an even region count")
    # k counts H1 regions. Independent draws allow even the all-H1 and all-H2 cases.
    k = np.array([n // 2]) if equal_shares else np.arange(n + 1)
    probability = np.ones(1) if equal_shares else binom.pmf(k, n, 0.5)
    h1_matches = H1_MATCHES * k
    matches = h1_matches + H2_MATCHES * (n - k)
    observers = H1_OBSERVERS * k + H2_OBSERVERS * (n - k)

    def posterior(divisor: float | np.ndarray) -> float:
        # Average the joint and marginal likelihoods separately before conditioning.
        return float((probability @ (h1_matches / divisor)) / (probability @ (matches / divisor)))

    return posterior(matches), posterior(observers), posterior(1)


def fnc_example(
    epsilon: float = 1.0, *, a: DotCounts = SCENARIO_A, b: DotCounts = SCENARIO_B
) -> tuple[float, float, float]:
    """Return odds multiplier and inside probabilities for A and B.

    Use unit weights for SIA. Under the rare-match FNC approximation each
    count gets the same small factor epsilon, which cancels in all three ratios.
    """
    if not 0 < epsilon <= 1:
        raise ValueError("The common match factor must be in (0, 1]")
    for counts in (a, b):
        if counts.matches <= 0 or not 0 <= counts.inside <= counts.matches:
            raise ValueError("Each scenario needs matches and a valid subset inside quiet territory")
    weight_a, weight_b = epsilon * a.matches, epsilon * b.matches
    return weight_a / weight_b, epsilon * a.inside / weight_a, epsilon * b.inside / weight_b


def calculate(results: Results) -> Examples:
    """Finish all calculations before writing either output format."""
    regions = [
        ("One world, rival hypotheses", h1_posteriors(1)),
        ("Equal volume shares", h1_posteriors(2, equal_shares=True)),
    ]
    regions.extend((f"Independent regions, n = {n}", h1_posteriors(n)) for n in (2, 10, 100, 1000))
    return Examples(
        geometry.stellar_density(),
        hanson_examples(results),
        list(expansion_outcomes(results)),
        regions,
        fnc_example(),
    )


def write_csv(examples: Examples, stream: TextIO) -> None:
    """One unrounded number per row. All probabilities use the same scale."""
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["example", "case", "quantity", "unit", "value"])
    writer.writerow(["stellar_density", "common", "stellar_mass_density", "MW_per_Gly3", examples.density])
    h = examples.hanson
    writer.writerow(["Hanson", "mu=1e10, q=0.99999", "empty_skies", "percent", 100 * h.empty_probability])
    writer.writerow(
        ["Hanson", "mu0=10000, 99.9% non-grabby", "quiet_over_intrinsic", "ratio", h.weight_ratio]
    )
    for prior, factor in h.odds_multipliers.items():
        writer.writerow(["Hanson", prior, "uniform_q_over_q_zero", "ratio", factor])
    for prior, q, shape, *values in examples.expansion:
        names = ("would_expand", "expand", "inside", "inside_given_would_expand")
        for name, value in zip(names, values, strict=True):
            writer.writerow(["expansion", f"{shape}, {prior}, {q}", name, "percent", value])
    for case, region_values in examples.regions:
        for name, value in zip(("SSA_matches", "SSA_all", "SIA"), region_values, strict=True):
            writer.writerow(["H1", case, name, "percent", 100 * value])
    odds, inside_a, inside_b = examples.fnc
    writer.writerow(["SIA_FNC", "A over B", "odds_multiplier", "ratio", odds])
    writer.writerow(["SIA_FNC", "A", "inside", "percent", 100 * inside_a])
    writer.writerow(["SIA_FNC", "B", "inside", "percent", 100 * inside_b])


def print_examples(examples: Examples) -> None:
    """Print the worked examples at the precision used for readers."""
    print(f"Milky Way stellar masses per comoving Gly^3 = {examples.density:,.4f}")
    h = examples.hanson
    print("\nHanson, v = 0.5")
    print(f"At mu = 10^10 and q = 99.999%, {h.empty_probability:.4%} of potential observers see empty skies.")
    print(
        f"At mu0 = 10,000 and 99.9% non-grabby, the 3D quiet/intrinsic weight ratio is {h.weight_ratio:,.2f}."
    )
    print("SIA odds multiplier for uniform q versus q = 0, with uniform p")
    for prior, factor in h.odds_multipliers.items():
        print(f"{prior:12} {factor:,.3f}")

    print("\nSIA doomsday comparison with uniform p and v")
    print("'Would expand' assumes no interference. 'Inside' means inside quiet territory.")
    print(
        "mu0 prior     q prior   Shape     P(would expand)   P(expand)   P(inside)   P(inside | would expand)"
    )
    for prior, q, shape, would, launches, inside, conditional in examples.expansion:
        print(
            f"{prior:14}{q:10}{shape:8}{would:16.4f}% {launches:10.4f}% {inside:10.4f}% {conditional:25.4f}%"
        )

    print("\nProbability of H1                  SSA (matches)     SSA (all)           SIA")
    for case, (narrow, broad, sia) in examples.regions:
        print(f"{case:34}{narrow:14.4%}{broad:14.4%}{sia:14.4%}")

    odds, inside_a, inside_b = examples.fnc
    print(f"\nSIA and approximate FNC. Odds multiplier for A over B = {odds:g}")
    print(f"Inside quiet territory in A = {inside_a:.0%}, in B = {inside_b:.0%}")


def main() -> None:
    """Calculate the examples and choose between formatted text and unrounded CSV."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "results",
        nargs="?",
        type=Path,
        default=ROOT / "replication_results",
        help="directory of tables written by reproduce.py",
    )
    cli.add_argument("--csv", action="store_true", help="print unrounded values as a single CSV table")
    args = cli.parse_args()
    if not args.results.exists():
        cli.error(f"Results directory does not exist: {args.results}")
    if not args.results.is_dir():
        cli.error(f"Expected a directory, got a file: {args.results}")
    try:
        examples = calculate(args.results)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        cli.error(f"Cannot read the results in {args.results}: {error}")
    if args.csv:
        write_csv(examples, sys.stdout)
    else:
        print_examples(examples)


if __name__ == "__main__":
    main()
