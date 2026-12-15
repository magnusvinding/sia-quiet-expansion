"""Map joint posterior CSV rows to percentages in the essay's bin order.

Rows index the second variable. The first column holds the atom at q = 0,
separate from the positive interval that also has lower edge zero.
"""

import numpy as np
import pandas as pd

from .common import Q_EDGES

SKEPTICAL = {"A": "Skeptical", "B": "Very skeptical", "C": "Extremely skeptical"}
Y_EDGES = {"log10_mu": np.arange(-1, 11), "intrinsic": Q_EDGES, "v": np.arange(11) / 10}
Q_BINS = [(True, 0.0, 0.0)] + [(False, lo, hi) for lo, hi in zip(Q_EDGES[:-1], Q_EDGES[1:], strict=True)]
INTERVAL_LABELS = [f"{100 * lo:.7g}%" for lo in Q_EDGES[:-1]]
Q_LABELS = ["0 (atom)", "0+", *INTERVAL_LABELS[1:]]


# Inclusive lower log10(mu) by the upper edge of each positive q bin.
# The first bin can miss rare histories. The next three start at the
# earliest decade sensitive to the interpolation floor in any shape.
UNRESOLVED_FROM = {0.1: 1, 0.5: 3, 0.9: 4, 0.99: 8}


def unresolved_mu_bins(rows: pd.DataFrame) -> "pd.Series[bool]":
    """Identify unreportable cells using their coordinates, regardless of the computed weight."""
    threshold = rows.q_upper.map(UNRESOLVED_FROM)
    return (~rows.q_atom) & (rows.log10_mu_lower >= threshold)


def cook_panel(table: pd.DataFrame) -> pd.DataFrame:
    """Map the independent Cook export to the same units and coordinates as the fixed table."""
    panel = table.rename(
        columns={
            "mu_prior": "mu0_prior",
            "q_lo": "q_lower",
            "q_hi": "q_upper",
            "log10_mu_lo": "log10_mu_lower",
            "log10_mu_hi": "log10_mu_upper",
        }
    )
    panel["q_atom"] = panel.q_bin == "zero_atom"
    panel["posterior_percent"] = 100 * panel.posterior_probability
    return panel


def check_mu_resolution(rows: pd.DataFrame) -> None:
    """Require exactly the prescribed unresolved cells to have blank percentages."""
    expected = unresolved_mu_bins(rows)
    if not (rows.unresolved.eq(expected).all() and rows.posterior_percent.isna().eq(expected).all()):
        raise ValueError("Invalid unresolved flags or missing percentages in the fixed q and mu table")


def panel_heights(
    table: pd.DataFrame, shape: str, variable: str, prior: str, q_prior: str, maximum: float
) -> np.ndarray:
    """Match both edges of each bin so CSV row order cannot alter the figure."""
    rows = table.loc[(table.mu0_prior == prior) & (table.q_prior == q_prior)]
    if variable != "v":  # The speed table contains Hanson only.
        rows = rows.loc[rows["shape"] == shape]
    y = Y_EDGES[variable]
    keys = [variable + "_lower", variable + "_upper", "q_atom", "q_lower", "q_upper"]
    expected = pd.MultiIndex.from_tuples(
        [(lo, hi, *q) for lo, hi in zip(y[:-1], y[1:], strict=True) for q in Q_BINS], names=keys
    )
    if variable == "log10_mu":
        check_mu_resolution(rows)
    values = rows.set_index(keys, verify_integrity=True).posterior_percent
    panel = f"{shape.title()} {variable}, {prior}, q prior {q_prior}"
    if len(values) != len(expected) or not expected.isin(values.index).all():
        raise ValueError(f"{panel}: missing or unexpected bins")
    heights = values.loc[expected].to_numpy(dtype=float).reshape(len(y) - 1, len(Q_BINS))
    # Keep unresolved bars missing. The omitted quadrature mass is below
    # one millionth of a percentage point in every fixed-abundance panel.
    visible = heights[~np.isnan(heights)] if variable == "log10_mu" else heights
    tolerance = 1e-6 if variable == "log10_mu" else 1e-8
    if (
        not np.isfinite(visible).all()
        or visible.min() < 0
        or not 100 - tolerance <= visible.sum() <= 100 + 1e-8
    ):
        raise ValueError(f"{panel}: expected nonnegative percentages summing to 100")
    if visible.max() > maximum:
        raise ValueError(f"{panel}: a bar exceeds the essay's vertical scale")
    if q_prior == "Uniform" and np.any(heights[:, 0] != 0):
        raise ValueError(f"{panel}: uniform q cannot have an atom at zero")
    return heights
