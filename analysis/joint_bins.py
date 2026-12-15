"""Map joint posterior CSV rows to percentages in the essay's bin order.

Rows index the second variable. The first column holds the atom at q = 0,
separate from the positive interval that also has lower edge zero.
"""

import numpy as np
import pandas as pd

from .common import Q_EDGES


SKEPTICAL = {"A": "Skeptical", "B": "Very skeptical", "C": "Extremely skeptical"}
Y_EDGES = {"log10_mu": np.arange(-1, 11), "intrinsic": Q_EDGES, "v": np.arange(11) / 10}
INTERVAL_LABELS = [f"{100 * lo:.7g}%" for lo in Q_EDGES[:-1]]
Q_LABELS = ["0 (atom)", "0+", *INTERVAL_LABELS[1:]]


def panel_heights(
    table: pd.DataFrame, shape: str, variable: str, prior: str, q_prior: str, maximum: float
) -> np.ndarray:
    """Match both edges of each bin so CSV row order cannot alter the figure."""
    rows = table.loc[(table.mu0_prior == prior) & (table.q_prior == q_prior)]
    if variable != "v":  # The speed table contains Hanson only.
        rows = rows.loc[rows["shape"] == shape]
    y = Y_EDGES[variable]
    q_bins = [(True, 0.0, 0.0)] + [(False, lo, hi) for lo, hi in zip(Q_EDGES[:-1], Q_EDGES[1:], strict=True)]
    keys = [variable + "_lower", variable + "_upper", "q_atom", "q_lower", "q_upper"]
    expected = pd.MultiIndex.from_tuples(
        [(lo, hi, *q) for lo, hi in zip(y[:-1], y[1:], strict=True) for q in q_bins], names=keys
    )
    values = rows.set_index(keys, verify_integrity=True).posterior_percent
    panel = f"{shape.title()} {variable}, {prior}, q prior {q_prior}"
    if len(values) != len(expected) or not expected.isin(values.index).all():
        raise ValueError(f"{panel}: missing or unexpected bins")
    heights = values.loc[expected].to_numpy(dtype=float).reshape(len(y) - 1, len(q_bins))
    if (
        not np.isfinite(heights).all()
        or heights.min() < 0
        or not np.isclose(heights.sum(), 100, rtol=0, atol=1e-8)
    ):
        raise ValueError(f"{panel}: expected nonnegative percentages summing to 100")
    if heights.max() > maximum:
        raise ValueError(f"{panel}: a bar exceeds the essay's vertical scale")
    if q_prior == "Uniform" and np.any(heights[:, 0] != 0):
        raise ValueError(f"{panel}: uniform q cannot have an atom at zero")
    return heights
