"""Structural checks for the scientific CSVs, including tables with censored estimates."""

import csv
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from .common import INTRINSIC_ABUNDANCES, MAIN, ROOT
from .joint_bins import Q_BINS, Y_EDGES, check_mu_resolution, cook_panel
from .rare import SMALL_Q_ABUNDANCES, SMALL_Q_EDGES

# These are prescribed intervals. Near q=1 even a small relative tolerance
# on an endpoint can hide a substantial change in the width of the bin.
BIN_GRIDS: dict[tuple[str, ...], set[tuple[object, ...]]] = {
    ("q_atom", "q_lower", "q_upper"): set(Q_BINS),
    ("q_min", "q_max"): set(pairwise(SMALL_Q_EDGES)),
    ("q_bin", "q_lo", "q_hi"): {("zero_atom" if atom else "continuous", lo, hi) for atom, lo, hi in Q_BINS},
    ("modal_q_low", "modal_q_high"): {(lo, hi) for _, lo, hi in Q_BINS},
    ("intrinsic_lower", "intrinsic_upper"): set(pairwise(Y_EDGES["intrinsic"])),
    ("log10_mu_lower", "log10_mu_upper"): set(pairwise(Y_EDGES["log10_mu"])),
    ("log10_mu_lo", "log10_mu_hi"): set(pairwise(Y_EDGES["log10_mu"])),
    ("v_lower", "v_upper"): set(pairwise(Y_EDGES["v"])),
}
EXACT_COORDINATES = {"q", "fraction", "intrinsic_nonexpansion"} | {
    column for columns in BIN_GRIDS for column in columns[-2:] if not column.startswith("log10_mu_")
}

# Keep the schema independent of both regenerated and published CSVs.
COLUMNS = json.loads(Path(__file__).with_name("table_columns.json").read_text(encoding="utf-8"))
TYPES = {
    "integer": pd.api.types.is_integer_dtype,
    "number": lambda values: pd.api.types.is_float_dtype(values) or pd.api.types.is_integer_dtype(values),
    "boolean": pd.api.types.is_bool_dtype,
    "text": pd.api.types.is_string_dtype,
}

# Counts are for the complete published grids. Keys identify a cell independently
# of row order, including the separate atom and continuous bin starting at q=0.
PRIOR = "shape mu0_prior q_prior"
OUTCOME = PRIOR + " figure category"
SPEED = PRIOR + " speed"
LAYOUT = {
    "alternative_q_prior": (6, PRIOR),
    "benchmark_outcomes": (192, OUTCOME),
    "benchmark_speed": (96, SPEED),
    "conditional_territories": (64, "shape mu0_prior metric"),
    "cook_fixed_p1": (8, "mu_prior q_prior"),
    "cook_launch_statistics": (53, "mu"),
    "cook_p1_joint": (968, "mu_prior q_prior log10_mu_lo q_bin q_lo"),
    "cook_point_weights": (689, "mu q"),
    "decision_dates": (30, PRIOR + " date_Gyr"),
    "decision_dates_dense": (1194, "shape mu0_prior date_Gyr"),
    "declining_q_prior": (12, PRIOR),
    "eight_shape_occupancy": (64, PRIOR),
    "eight_shape_occupancy_independent": (64, PRIOR),
    "eight_shape_territories": (64, "shape mu0_prior metric"),
    "emergence_prior_bins": (22, "mu_prior log10_mu_lower"),
    "emergence_shapes": (12008, "shape time_Gyr"),
    "fixed_headlines": (48, PRIOR + " p"),
    "fixed_q_intrinsic_joint": (2640, PRIOR + " intrinsic_lower q_atom q_lower"),
    "fixed_q_mu_joint": (2904, PRIOR + " log10_mu_lower q_atom q_lower"),
    "front_distance_example": (1002, "age_Gyr speed_over_c"),
    "full_headlines": (30, PRIOR),
    "hanson_fixed_occupancy": (35, "mu q"),
    "hanson_high_abundance_occupancy_bound": (7, "mu q_min"),
    "hanson_launch_statistics": (12, "mu"),
    "hanson_marginal_speed": (8, "mu0_prior q_prior"),
    "hanson_point_weights": (144, "mu q"),
    "hanson_q_speed_joint": (880, "mu0_prior q_prior v_lower q_atom q_lower"),
    "hanson_small_q_checks": (21, "mu q_min"),
    "hanson_weight_bounds": (9, "mu"),
    "inside_by_shape": (64, PRIOR),
    "intrinsic_only_posterior": (2, "mu0_prior"),
    "intrinsic_surface": (132, "mu0 p"),
    "matched_fraction_weights": (10, "fraction"),
    "model_diagnostics": (11, "statistic context"),
    "olson_point_weights": (530, "mu q"),
    "outcomes": (512, OUTCOME),
    "path_weights": (24, "shape mu0_prior available_paths"),
    "planet_frequencies": (39, "shape mu0"),
    "quiet_prior_bins": (44, "q_prior q_atom q_lower"),
    "shape_constants": (8, "shape"),
    "sia_example": (3, "hypothesis"),
    "simulation_allocation": (6, "shape mu0_prior"),
    "speed_above_half": (64, PRIOR),
    "speed_comparison": (136, SPEED),
    "speed_estimators": (96, SPEED),
    "speed_q_joint": (7040, PRIOR + " v_lower q_atom q_lower"),
    "ssa_comparison": (6, "shape q_prior"),
}
for shape in MAIN:
    LAYOUT[shape + "_conditional_full"] = (16, "shape mu0_prior panel")
    LAYOUT[shape + "_full_outcomes"] = (64, OUTCOME)

# Some rows report a bound or use an analytic endpoint instead of a point
# estimate and standard error. Power-law shapes have no finite peak.
OPTIONAL = {
    "fixed_q_mu_joint": {"posterior_percent"},
    "cook_p1_joint": {"posterior_probability"},
    "shape_constants": {"peak_Gyr", "peak_over_today"},
    "hanson_fixed_occupancy": {"ln_outside_probability_or_upper"},
    "hanson_point_weights": {
        "log_relative_weight",
        "relative_weight",
        "SE",
        "upper_estimate",
        "q_aux",
        "ESS",
        "samples",
    },
    "olson_point_weights": {"weight", "mc_standard_error", "log_weight", "probability_empty"},
    "cook_point_weights": {
        "relative_SIA_weight",
        "log10_relative_weight",
        "empty_sky_probability",
        "relative_weight_inside",
        "conditional_quiet_probability",
        "relative_MC_SE",
        "relative_inside_weight_interval_low_using_estimated_W",
        "relative_inside_weight_interval_high_using_estimated_W",
    },
}


def read_table(path: Path) -> pd.DataFrame:
    """Check the complete schema, row count and key constraints for a scientific CSV."""
    count, key = LAYOUT[path.stem]
    with path.open(encoding="utf-8", newline="") as handle:
        rows = csv.reader(handle, strict=True)
        header = next(rows, [])
        if not header or not all(header) or len(set(header)) != len(header):
            raise ValueError("missing or duplicate column names")
        schema = COLUMNS[path.stem]
        if header != list(schema):
            raise ValueError(f"column names or order differ. Expected {', '.join(schema)}")
        for line, row in enumerate(rows, 2):
            if len(row) != len(header):
                raise ValueError(f"wrong number of fields on line {line}")
    # Preserve one-ULP differences in prescribed coordinates while retaining
    # the usual parsing of numerical estimates.
    converters = {name: float for name in header if name in EXACT_COORDINATES}
    if path.stem == "intrinsic_surface":
        # Here p is the computed complement. In fixed_headlines it can also be "uniform".
        converters.update(mu0=float, p=float)
    table = pd.read_csv(path, converters=converters)
    if len(table) != count:
        raise ValueError(f"expected {count} rows, found {len(table)}")
    if table.duplicated(key.split()).any():
        raise ValueError(f"duplicate rows for key {key}")
    required = table.columns.difference(list(OPTIONAL.get(path.stem, set())))
    missing = table[required].isna().any()
    if missing.any():
        raise ValueError(f"missing values in {', '.join(missing.index[missing])}")
    for col, expected in schema.items():
        if not TYPES[expected](table[col]):
            raise ValueError(f"expected {expected} values in {col}")
    if path.stem == "intrinsic_surface":
        fraction = table["intrinsic_nonexpansion"]
        # With one row per (mu0, p), the required row count fills the whole grid.
        if not table["mu0"].isin(INTRINSIC_ABUNDANCES).all():
            raise ValueError("Invalid mu0 abundance in intrinsic_surface")
        if not (fraction.isin(Y_EDGES["intrinsic"]).all() and np.array_equal(table["p"], 1 - fraction)):
            raise ValueError("Invalid intrinsic_nonexpansion grid or inconsistent p")
    if path.stem == "hanson_small_q_checks" and not table["mu"].isin(SMALL_Q_ABUNDANCES).all():
        raise ValueError("Invalid mu abundance in hanson_small_q_checks")
    for columns, allowed in BIN_GRIDS.items():
        # The high-abundance bound has q_min alone, with no upper endpoint.
        if all(column in table for column in columns):
            bins = table[list(columns)].itertuples(index=False, name=None)
            for line, interval in enumerate(bins, 2):
                if interval not in allowed:
                    raise ValueError(f"invalid bin for {', '.join(columns)} on line {line}: {interval}")
    for col in table.select_dtypes(include="number"):
        values = table[col].to_numpy()
        if path.stem == "cook_point_weights" and col in (
            "log10_relative_inside_weight_lower_bound",
            "log10_relative_inside_weight_upper_bound",
        ):
            # log10(0) is a valid bound for a zero inside weight.
            values = values[~((values == -np.inf) & (table.q.to_numpy() == 0))]
        if np.isinf(values).any():
            raise ValueError(f"infinite value in {col}")
    if path.stem == "fixed_q_mu_joint":
        check_mu_resolution(table)
    if path.stem == "cook_p1_joint":
        check_mu_resolution(cook_panel(table))
    if path.stem == "speed_q_joint" and (table.mc_se_percentage_points < 0).any():
        raise ValueError("mc_se_percentage_points must be nonnegative")
    if path.stem == "cook_point_weights":
        se = table["relative_MC_SE"]
        bounds = table["weight_status"] == "bounded below reporting threshold"
        if not (se.isna().equals(bounds) and table["relative_SIA_weight"].isna().equals(bounds)):
            raise ValueError(
                "the weight and relative_MC_SE must be blank exactly where only bounds are reported"
            )
        if (se < 0).any() or (se[table["weight_method"] == "exact"] != 0).any():
            raise ValueError("relative_MC_SE must be nonnegative and zero for exact weights")
    return table


def check_result_files(out: Path) -> dict[str, pd.DataFrame]:
    """Load all expected tables and report any validation failures together."""
    inventory = ROOT / "analysis" / "scientific_outputs.txt"
    names = inventory.read_text(encoding="utf-8").splitlines()
    if COLUMNS.keys() != LAYOUT.keys() or sorted(names) != sorted(name + ".csv" for name in LAYOUT):
        raise ValueError("The scientific output inventory and table layouts disagree")
    problems = []
    tables = {}
    for name in names:
        path = out / name
        if not path.is_file():
            problems.append(f"{name} (missing)")
            continue
        try:
            tables[path.stem] = read_table(path)
        except (ValueError, KeyError, csv.Error) as error:
            problems.append(f"{name} ({error})")
    if problems:
        raise SystemExit(f"Incomplete scientific results in {out}:\n  " + "\n  ".join(problems))
    print(f"Checked row counts and unique keys for all {len(names)} scientific CSVs.", flush=True)
    return tables
