"""Model curves, unsuppressed planet frequencies, prior odds, and the simulation example."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad, simpson
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar

from .common import (
    BY_KEY,
    INTRINSIC_ABUNDANCES,
    MAIN,
    PRIORS,
    Q_EDGES,
    Q_PRIORS,
    RHO,
    ROOT,
    SHAPES,
    cosmology,
    exact_evidence,
    prior_density,
    raw,
)
from .eight_shapes import olson_moments

PLANETS_PER_MW = 1.0e11


def calculate(output: Path) -> None:
    """Write the distance, emergence, planet-frequency, prior and simulation-example tables."""
    output.mkdir(parents=True, exist_ok=True)
    a, t, eta = cosmology(65537)
    today = t[-1]
    exp_date = PchipInterpolator(t, eta)
    # The dashed comparison curves hold the scale factor fixed at one.
    launch = 5.0
    dates = np.linspace(launch, today, 501)
    light_distance = exp_date(dates) - exp_date(launch)
    fronts = [
        (date, speed, speed * radius, speed * (date - launch))
        for speed in (0.5, 1.0)
        for date, radius in zip(dates, light_distance, strict=True)
    ]
    pd.DataFrame(
        fronts, columns=["age_Gyr", "speed_over_c", "comoving_radius_Gly", "static_radius_Gly"]
    ).to_csv(output / "front_distance_example.csv", index=False)
    cosmic = np.linspace(0, 30, 1501)
    curves: list[tuple[str, float, float]] = []
    scales = []
    planets = []
    for shape in SHAPES:
        spec = BY_KEY[shape]
        grid = np.linspace(spec.start, today, 32769)
        h_today = raw(today, spec)[0]
        rate = raw(grid, spec) / h_today
        r = eta[-1] - exp_date(grid)
        S = simpson((4 * np.pi / 3) * rate * r**3, x=grid)
        H = simpson(rate, x=grid)
        curves.extend(zip([shape] * len(cosmic), cosmic, raw(cosmic, spec) / h_today, strict=True))
        peak = None
        if spec.family in ("cook", "olson"):
            peak = minimize_scalar(
                lambda x, shape, rate: -raw(x, shape)[0] / rate,
                args=(spec, h_today),
                bounds=(spec.start, 55),
                method="bounded",
            )
        scales.append(
            [shape, today, S, H, None if peak is None else peak.x, None if peak is None else -peak.fun]
        )
        if shape in MAIN:
            for logm in range(1, 14):
                mu0 = 10.0**logm
                civ = mu0 * H / (S * RHO)
                planets.append((shape, mu0, civ, PLANETS_PER_MW / civ, civ / PLANETS_PER_MW))
    pd.DataFrame(curves, columns=["shape", "time_Gyr", "emergence_rate_relative_to_today"]).to_csv(
        output / "emergence_shapes.csv", index=False
    )
    pd.DataFrame(
        scales,
        columns=["shape", "today_Gyr", "mu0_per_A_Gly3_Gyr", "integral_h_Gyr", "peak_Gyr", "peak_over_today"],
    ).to_csv(output / "shape_constants.csv", index=False)
    pd.DataFrame(
        planets, columns=["shape", "mu0", "civs_per_MW", "planets_per_civilization", "civs_per_planet"]
    ).to_csv(output / "planet_frequencies.csv", index=False)

    # Use the same Olson evidence for both bar charts, the occupancy table and Appendix A.
    components = pd.read_csv(ROOT / "data" / "paper_shape_evidence.csv")
    olson = dict(zip(PRIORS, olson_moments(ROOT / "data/eight_shapes"), strict=True))
    inside = []
    sim = []
    for row in components.to_dict("records"):
        if row["shape"] == "olson":
            prior = row["mu0_prior"]
            empty, _, outside = olson[prior][:3]
            row.update(
                uniform_empty=empty,
                uniform_outside=outside,
                uniform_inside=empty - outside,
                atom_empty=exact_evidence(prior)[0],
            )
        for name, eps in Q_PRIORS.items():
            total = eps * row["uniform_empty"] + (1 - eps) * row["atom_empty"]
            inside.append((row["shape"], row["mu0_prior"], name, 100 * eps * row["uniform_inside"] / total))
        if row["shape"] in MAIN:
            runs = 999
            total = runs * row["atom_empty"] + row["uniform_empty"]
            sim.append(
                (
                    row["shape"],
                    row["mu0_prior"],
                    runs,
                    1,
                    row["uniform_empty"] / row["atom_empty"],
                    100 * row["uniform_inside"] / total,
                )
            )
    pd.DataFrame(inside, columns=["shape", "mu0_prior", "q_prior", "inside_percent"]).to_csv(
        output / "eight_shape_occupancy.csv", index=False
    )
    pd.DataFrame(
        sim,
        columns=[
            "shape",
            "mu0_prior",
            "grabby_runs",
            "quiet_allowed_runs",
            "matching_observers_per_quiet_allowed_run_relative_to_grabby",
            "inside_percent",
        ],
    ).to_csv(output / "simulation_allocation.csv", index=False)

    prior_probs = np.array([0.1, 0.4, 0.5])
    matching_observers = np.array([100, 10, 4])
    weights = prior_probs * matching_observers
    pd.DataFrame(
        {
            "hypothesis": ["A", "B", "C"],
            "prior": prior_probs,
            "matching_observers": matching_observers,
            "unnormalized": weights,
            "posterior_percent": 100 * weights / weights.sum(),
        }
    ).to_csv(output / "sia_example.csv", index=False)

    def evidence(prior: str, pmax: float) -> float:
        return quad(lambda x: float(prior_density(x, prior)) * (-np.expm1(-pmax * 10.0**x)), -1, 10)[0]

    priors = [(prior, 100 * evidence(prior, 0.1) / evidence(prior, 1.0)) for prior in PRIORS]
    pd.DataFrame(priors, columns=["mu0_prior", "p_at_most_0.1_given_q_zero_percent"]).to_csv(
        output / "intrinsic_only_posterior.csv", index=False
    )
    # Natural log retained when the positive weight is too small to represent.
    rows = []
    for mu0 in INTRINSIC_ABUNDANCES:
        for f in Q_EDGES:
            p = 1 - f
            logw = 1 + np.log(mu0) - p * mu0
            rows.append((mu0, p, f, logw, np.exp(logw)))
    pd.DataFrame(
        rows, columns=["mu0", "p", "intrinsic_nonexpansion", "ln_relative_weight", "relative_weight"]
    ).to_csv(output / "intrinsic_surface.csv", index=False)


def model_diagnostics(output: Path) -> None:
    """Export the ancillary quantities quoted in the text using the same inputs."""
    from .common import shapes

    archive = ROOT / "original"
    constants = pd.read_csv(output / "shape_constants.csv").set_index("shape")
    today = constants.at["cook", "today_Gyr"]
    # Cook's rescaled logistic has a midpoint before saturation. Its value there
    # is 0.5 / 0.99, reported as approximately 0.5 in the text.
    midpoint = brentq(lambda t: float(shapes.cook_habitability(t)) - 0.5 / shapes.HABIT_ANCHOR, 0, today)
    rows = [
        ("stellar_mass_density", "common", RHO),
        (
            "Olson/Hanson cone integrals",
            "benchmark",
            constants.at["olson", "mu0_per_A_Gly3_Gyr"] / constants.at["hanson", "mu0_per_A_Gly3_Gyr"],
        ),
        ("additional_delay", "cook", shapes.EXTRA_WAIT),
        ("maximum_lifetime", "cook", shapes.MAX_LIFETIME),
        ("habitability_reference_midpoint", "cook", midpoint),
        ("habitability_at_midpoint", "cook", shapes.cook_habitability(midpoint)),
        ("habitability_at_zero", "cook", shapes.cook_habitability(0)),
        ("habitability_today", "cook", shapes.cook_habitability(today)),
    ]
    with np.load(archive / "hanson_grid/launch_histograms.npz") as h:
        nodes = {k.partition("_half")[0] for k in h.files if k.endswith("_half0")}
        rows.append(("grid_nodes", "hanson", len(nodes)))
    with np.load(archive / "cook_grid/results/posterior_kernels.npz") as c:
        rows.append(("grid_nodes", "cook", len(np.unique(c["x"]))))
    olson = pd.read_csv(archive / "olson_grid/results/launch_diagnostics.csv")
    rows.append(("grid_nodes", "olson", olson.mu.nunique()))
    pd.DataFrame(rows, columns=["statistic", "context", "value"]).to_csv(
        output / "model_diagnostics.csv", index=False
    )
