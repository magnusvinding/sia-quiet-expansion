"""Reproduce the worked examples in the essay from the numerical tables and dot counts."""
import argparse
from math import e, isclose
from pathlib import Path

import numpy as np
from scipy.stats import binom

from common import MAIN, PRIORS, RHO, ROOT, exact_evidence
from result_tables import read_table


def stellar_density():
    """Convert solar masses per Mpc^3 to Milky Way equivalents per Gly^3."""
    seconds_per_gyr = 365.25 * 86400 * 1e9
    km_per_mpc = 3.0856775814913673e19
    mpc_per_gly = 299792.458 * seconds_per_gyr / km_per_mpc
    density = (3e8 / 5e10) * mpc_per_gly**3
    if not isclose(density, RHO, rel_tol=1e-12):
        raise ValueError("The stellar mass conversion disagrees with model/geometry.py")
    return density


def hanson_examples(results):
    """Fixed speed v = 0.5. Each ratio uses weights with the same normalization."""
    quiet = read_table(results / "hanson_point_weights.csv").set_index(["mu", "q"])
    intrinsic = read_table(results / "intrinsic_surface.csv").set_index(["mu0", "intrinsic_nonexpansion"])
    # At p = 1 the relative weight is e * mu * P(empty skies).
    weight = quiet.at[(1e10, .99999), "relative_weight"]
    ratio = quiet.at[(1e4, .999), "relative_weight"] / intrinsic.at[(1e4, .999), "relative_weight"]
    print("\nHanson, v = 0.5")
    print(f"At mu = 10^10 and q = 99.999%, {weight / (e * 1e10):.4%} of potential observers see empty skies.")
    print(f"At mu0 = 10,000 and 99.9% non-grabby, the 3D quiet/intrinsic weight ratio is {ratio:,.2f}.")

    paths = read_table(results / "path_weights.csv")
    weights = paths.set_index(["shape", "mu0_prior", "available_paths"]).relative_weight
    print("SIA odds multiplier for uniform q versus q = 0, with uniform p")
    for prior in PRIORS:
        factor = weights["hanson", prior, "both"] / weights["hanson", prior, "p_only"]
        print(f"{prior:12} {factor:,.3f}")


def expansion_outcomes(results):
    """SIA posteriors in percent, with uniform priors on p and v."""
    table = read_table(results / "benchmark_outcomes.csv")
    own = table[(table.figure == 2) & (table.q_prior == "A")]
    pct = own.pivot(index=["shape", "mu0_prior"], columns="category", values="posterior_percent")
    for prior in PRIORS:
        # At q = 0, empty skies imply no expansionist can have blocked us.
        evidence, launch, _ = exact_evidence(prior)
        baseline = 100 * launch / evidence
        yield prior, "q = 0", "all", baseline, baseline, 0., 0.
        for shape in MAIN:
            # Category 3 is intrinsic non-expansion outside quiet territory.
            intrinsic_inside, prevented, launched = pct.loc[(shape, prior), [1, 2, 4]]
            would = prevented + launched
            inside = intrinsic_inside + prevented
            yield prior, "A", shape, would, launched, inside, 100 * prevented / would


def h1_posteriors(n, *, equal_shares=False):
    """P(our region is H1) under narrow SSA, broad SSA and SIA."""
    if n < 1 or (equal_shares and n % 2):
        raise ValueError("The region count must be positive. An exact 50/50 split requires an even count.")
    # k counts H1 regions. Independent draws allow even the all-H1 and all-H2 cases.
    k = np.array([n // 2]) if equal_shares else np.arange(n + 1)
    probability = np.ones(1) if equal_shares else binom.pmf(k, n, .5)
    h1_matches = 6 * k
    matches = h1_matches + 2 * (n - k)
    observers = 12 * k + 2 * (n - k)

    def posterior(divisor):
        # Average the joint and marginal likelihoods separately before conditioning.
        return (probability @ (h1_matches / divisor)) / (probability @ (matches / divisor))

    return posterior(matches), posterior(observers), posterior(1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", nargs="?", type=Path, default=ROOT / "replication_results",
                     help="directory of tables written by reproduce.py")
    results = cli.parse_args().results
    print(f"Milky Way stellar masses per comoving Gly^3 = {stellar_density():,.4f}")
    hanson_examples(results)

    print("\nSIA doomsday comparison with uniform p and v")
    print("'Would expand' assumes no interference. 'Inside' means inside quiet territory.")
    print("mu0 prior     q prior   Shape     P(would expand)   P(expand)   P(inside)   P(inside | would expand)")
    for prior, q, shape, would, launches, inside, conditional in expansion_outcomes(results):
        print(f"{prior:14}{q:10}{shape:8}{would:16.4f}% {launches:10.4f}% "
              f"{inside:10.4f}% {conditional:25.4f}%")

    print("\nProbability of H1                  SSA (matches)     SSA (all)           SIA")
    cases = [("One world, rival hypotheses", h1_posteriors(1)),
             ("Equal volume shares", h1_posteriors(2, equal_shares=True))]
    cases.extend((f"Independent regions, n = {n}", h1_posteriors(n)) for n in (2, 10, 100, 1000))
    for case, (narrow, broad, sia) in cases:
        print(f"{case:34}{narrow:14.4%}{broad:14.4%}{sia:14.4%}")

    # In the rare-match approximation, FNC multiplies every count by the same epsilon.
    a, b = 12, 4
    inside_a, inside_b = 9, 1
    print(f"\nSIA and approximate FNC. Odds multiplier for A over B = {a / b:g}")
    print(f"Inside quiet territory in A = {inside_a / a:.0%}, in B = {inside_b / b:.0%}")


if __name__ == "__main__":
    main()
