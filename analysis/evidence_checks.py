"""Cross-check SIA evidence and absolute frequencies from the cone geometry."""

import json
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_simpson
from scipy.interpolate import PchipInterpolator

from .ancillary import PLANETS_PER_MW
from .common import MAIN, PRIORS, ROOT, cosmology, launch_geometry, prior_density, prior_tail
from .fixed import quadrature

Result = Callable[[str], pd.DataFrame]
Check = Callable[..., None]


def jensen_bounds(y: np.ndarray, dy: np.ndarray, mean: np.ndarray, prior: str) -> tuple[float, float]:
    """Bound the uniform-q evidence relative to q=0 for p=1 and for uniform p."""
    # Averaging q**K over uniform q gives 1/(K+1), convex in K.
    # Integrate its lower bound using the same positive prior measure as the atom.
    mu = 10.0**y
    floor = 1 / (1 + mean)
    atom = np.exp(-mu)
    fixed = dy * mu * (y >= -1) * prior_density(y, prior)
    uniform = dy * mu * prior_tail(y, prior)
    return float((fixed @ floor) / (fixed @ atom)), float((uniform @ floor) / (uniform @ atom))


def check_front_distances(result: Result, check: Check) -> None:
    """Integrate 1/a in cosmic time independently of the conformal-time subtraction."""
    table = result("front_distance_example").sort_values(["speed_over_c", "age_Gyr"])
    scale, time, _ = cosmology(32769)
    dates = np.linspace(5.0, time[-1], 1001)
    if not (
        np.array_equal(table.speed_over_c, np.repeat([0.5, 1.0], 501))
        and np.allclose(table.age_Gyr, np.tile(dates[::2], 2), rtol=0, atol=1e-9)
    ):
        raise ValueError("Unexpected launch date, speed or age grid in front_distance_example")
    integrand = 1 / PchipInterpolator(time, scale)(dates)
    comoving = cumulative_simpson(integrand, x=dates, initial=0)
    for name, distance in (("comoving_radius_Gly", comoving), ("static_radius_Gly", dates - 5.0)):
        check(
            f"front_distance_example.{name} vs cosmic time",
            table[name],
            table.speed_over_c * np.tile(distance[::2], 2),
            1e-8,
            "Gly",
            "analytic",
            table.set_index(["age_Gyr", "speed_over_c"]).index,
        )


def check_evidence(result: Result, check: Check) -> None:
    """Check absolute rates and bound the quiet-component odds without sampled launch counts."""
    paths = result("path_weights").set_index(["shape", "mu0_prior", "available_paths"]).relative_weight
    counts = result("hanson_launch_statistics")
    y, dy = quadrature()
    mu = 10.0**y
    rates = {}
    for shape in MAIN:
        # Include the 12 reported Hanson nodes in the same geometry calculation.
        nodes = np.r_[mu, counts.mu.to_numpy()] if shape == "hanson" else mu
        rates[shape], mean = launch_geometry(shape, nodes)
        if shape == "hanson":
            check(
                "hanson_launch_statistics.expected_K vs geometry",
                counts.expected_K / mean[len(mu) :] - 1,
                0,
                1e-8,
                "relative",
                "analytic",
                counts.mu,
            )
        for prior in PRIORS:
            fixed, uniform = jensen_bounds(y, dy, mean[: len(mu)], prior)
            for label, quiet, grabby, lower in (
                ("1", "q_only", "neither", fixed),
                ("uniform", "both", "p_only", uniform),
            ):
                denominator = paths.get((shape, prior, grabby), np.nan)
                if not denominator > 0:
                    raise ValueError(f"Invalid path weight for {shape}, {prior}, {grabby}")
                odds = paths.get((shape, prior, quiet), np.nan) / denominator
                check(
                    f"Quiet odds vs Jensen lower bound / {shape} / {prior} / p={label}",
                    odds,
                    np.maximum(odds, lower),
                    1e-8 * lower,
                    "odds multiplier",
                    "analytic",
                )

    # The export uses Simpson integration in cosmic time. Here the normalization
    # comes from conformal-time cell moments and the stellar-mass conversion.
    planets = result("planet_frequencies").set_index(["shape", "mu0"])
    grid = pd.MultiIndex.from_product([MAIN, (10.0 ** np.arange(1, 14)).tolist()], names=["shape", "mu0"])
    if not planets.index.sort_values().equals(grid.sort_values()):
        raise ValueError("Missing or repeated shape and abundance in the planet frequencies")
    per_mw = np.array([rates[shape] * m for shape, m in planets.index])
    for name, expected in (
        ("civs_per_MW", per_mw),
        ("civs_per_planet", per_mw / PLANETS_PER_MW),
        ("planets_per_civilization", PLANETS_PER_MW / per_mw),
    ):
        check(
            f"planet_frequencies.{name} vs geometry",
            planets[name] / expected - 1,
            0,
            1e-8,
            "relative",
            "analytic",
            planets.index,
        )

    # Change variables to mu = p mu0. The SIA factor cancels the Jacobian,
    # leaving exp(-mu) P(mu0 >= mu/a) dmu for the event p <= a when q = 0.
    intrinsic = result("intrinsic_only_posterior").set_index("mu0_prior").reindex(PRIORS)
    weight = dy * mu * np.exp(-mu)
    expected_pct = [
        100 * (weight @ prior_tail(y + 1, prior)) / (weight @ prior_tail(y, prior)) for prior in PRIORS
    ]
    check(
        "intrinsic_only_posterior via launch abundance",
        intrinsic["p_at_most_0.1_given_q_zero_percent"],
        expected_pct,
        1e-9,
        "percentage points",
        "unbinned prior integration",
        PRIORS,
    )


def check_matched_fractions(result: Result, check: Check) -> None:
    """Verify matched 1-p and q weights under log-uniform abundance, keyed by fraction."""
    path = ROOT / "original/hanson_tables/q_vs_intrinsic.json"
    archived = pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))["rows"]).set_index("fraction")
    table = result("matched_fraction_weights").set_index("fraction")
    if not table.index.sort_values().equals(archived.index.sort_values()):
        raise ValueError("Missing or invalid matched_fraction_weights fraction")
    table = table.reindex(archived.index)
    # Integrate the intrinsic alternative directly instead of using the closed-form integral.
    y, dy = quadrature()
    mu = 10.0 ** y[y >= -1]
    weight = dy[y >= -1] * mu
    p = 1 - table.index.to_numpy()
    intrinsic = (weight @ np.exp(-mu[:, None] * p)) / (weight @ np.exp(-mu))
    for name, expected, kind in (
        ("intrinsic_weight", intrinsic, "unbinned prior integration"),
        ("quiet_weight", archived.quiet_weight, "original histories"),
        ("ratio", archived.quiet_weight / intrinsic, "table consistency"),
    ):
        check(
            f"matched_fraction_weights.{name}",
            table[name] / expected - 1,
            0,
            1e-9,
            "relative",
            kind,
            table.index,
        )
    check(
        "Matched fraction quadrature convergence",
        table.quadrature_relative_change,
        0,
        1e-8,
        "relative",
        "analytic",
        table.index,
    )
