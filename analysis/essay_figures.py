"""Draw the ten full-posterior figures from the selected replication tables.

    python analysis/essay_figures.py                      # reads replication_results/
    python analysis/essay_figures.py reproduced --out figs
    python analysis/essay_figures.py --publication        # original PDF-to-PNG pipeline

All positions use unrounded estimates. SIMULATIONS.md describes the one row drawn
from the eight-shape evidence instead of the separate benchmark run.
"""

import argparse
from math import ceil, floor, log10
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.style
import numpy as np
import pandas as pd

if not TYPE_CHECKING and __spec__ is None:
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .common import MAIN, PRIORS, Q_PRIORS, exact_evidence
from .paths import PUBLISHED, ROOT, figure_directory
from .posterior_canvas import Canvas, PublicationCanvas, width

BarLabels = list[list[str]]
MedianLabels = dict[tuple[int, str], str]
TerritoryLabels = dict[tuple[str, str, str], str]
PRIOR_LABELS = ("Log-uniform prior over μ₀", "Soft-cutoff prior over μ₀")
NOTE, MUTED, DIV, GRID = "#425565", "#566775", "#d7dfe3", "#dde3e7"
BLUE, ORANGE = "#2979d6", "#ef672d"
PALETTE = (BLUE, ORANGE)
WHITE = "#ffffff"


def style() -> dict[str, object]:
    """Use unhinted text and the same glyph spacing as the print version."""
    return {"text.hinting": "no_hinting", "text.kerning_factor": 6, "text.usetex": False}


# Four explanations for empty skies and four possible outcomes for our civilization.
EXPLANATIONS = (
    "Inside quiet-expansionist territory",
    "Quiet expansion in our past light cone, not yet here",
    "Other civilizations in our past light cone, none expanded",
    "No other civilization in our past light cone",
)
OUTCOMES = (
    ("Intrinsic", "non-expansion"),
    ("Expansion", "prevented"),
    ("Intrinsic", "non-expansion"),
    ("We expand",),
)
EXPLANATION_COLORS = (BLUE, ORANGE, "#18ac7a", "#eca100")
OUTCOME_COLORS = ("#6da7ec", "#1c5cab", "#a09e96", "#4f4d48")
# Column centers stay fixed independent of the width of their text or color keys.
RULE_WIDTH, RULE_GAP = 72, 21
CENTERS = tuple(393 + i * (RULE_WIDTH + RULE_GAP) for i in range(4))
ROW_STEP = 28.9  # 85% of the original 34-point rows
GROUP_STEP = 3 * ROW_STEP + 66


def percent_label(w: float) -> str:
    """One decimal for large shares, with extra precision near zero and certainty."""
    if 99.95 <= w < 100:
        digits = 2
        while f"{w:.{digits}f}" == f"{100:.{digits}f}":
            digits += 1
        return f"{w:.{digits}f}%"
    if w >= 0.95:
        return f"{w:.1f}%"
    if 0 < w < 0.00005:
        return "<0.0001%"
    if w < 0.001:
        return f"{w:.4f}%"
    return f"{w:.2g}%"


def olson_explanation_shares(evidence: pd.DataFrame) -> np.ndarray:
    """Partition log-uniform prior B using the evidence behind eight_shape_occupancy.csv."""
    prior = "Log-uniform"
    row = evidence.loc[(evidence["shape"] == "olson") & (evidence.mu0_prior == prior)]
    if len(row) != 1:
        raise ValueError("Expected one log-uniform Olson evidence row")
    uniform, outside, inside, atom = row[
        ["uniform_empty", "uniform_outside", "uniform_inside", "atom_empty"]
    ].to_numpy(dtype=float)[0]
    eps = Q_PRIORS["B"]
    total = eps * uniform + (1 - eps) * atom
    # The all-grabby and no-other-civilization terms do not depend on q.
    no_other = exact_evidence(prior)[2]
    masses = np.array([eps * inside, eps * (outside - atom), atom - no_other, no_other])
    if not (total > 0 and (masses >= 0).all() and np.isclose(masses.sum(), total, rtol=1e-12, atol=0)):
        raise ValueError("Invalid Olson evidence partition")
    return 100 * masses / total


def figure_outcomes(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Use the more precise estimate for the published row. Retain custom simulation results."""

    def prior_b(table: pd.DataFrame) -> pd.DataFrame:
        mask = (
            (table["shape"] == "olson")
            & (table.figure == 1)
            & (table.mu0_prior == "Log-uniform")
            & (table.q_prior == "B")
        )
        return table.loc[mask].sort_values("category")

    selected = prior_b(outcomes)
    reference = prior_b(pd.read_csv(PUBLISHED / "benchmark_outcomes.csv"))
    if list(selected.category) != [1, 2, 3, 4] or not np.allclose(
        selected.posterior_percent, reference.posterior_percent, rtol=1e-12, atol=1e-12
    ):
        return outcomes
    result = outcomes.copy()
    result.loc[selected.index, "posterior_percent"] = olson_explanation_shares(
        pd.read_csv(ROOT / "data" / "paper_shape_evidence.csv")
    )
    return result


def outcome_rows(outcomes: pd.DataFrame, shape: str, figure: int) -> list[tuple[str, np.ndarray]]:
    """Return four shares per row for each of the eight prior combinations, in plotting order."""
    rows = []
    for prior in PRIORS:
        for q in Q_PRIORS:
            cell = outcomes[
                (outcomes["shape"] == shape)
                & (outcomes.figure == figure)
                & (outcomes.mu0_prior == prior)
                & (outcomes.q_prior == q)
            ].sort_values("category")
            if list(cell.category) != [1, 2, 3, 4]:
                raise ValueError(f"Expected four categories for {shape}, figure {figure}, {prior}, {q}")
            percent = cell.posterior_percent.to_numpy(dtype=float)
            if (
                not np.isfinite(percent).all()
                or (percent < 0).any()
                or not np.isclose(percent.sum(), 100, rtol=0, atol=1e-8)
            ):
                raise ValueError(
                    f"Expected nonnegative shares summing to 100 for {shape}, figure {figure}, {prior}, {q}"
                )
            rows.append(("Uniform q" if q == "Uniform" else f"Prior {q}", percent))
    return rows


def bar_headings(c: Canvas, expansion: bool) -> None:
    if expansion:
        for i, title in ((0, "Inside quiet territory"), (2, "Outside quiet territory")):
            left, right = CENTERS[i] - RULE_WIDTH / 2, CENTERS[i + 1] + RULE_WIDTH / 2
            c.label((left + right) / 2, 24, title, "bold", 13, align="center")
            c.line(left, 31, right, 31, 0.92, DIV)
        for center, parts in zip(CENTERS, OUTCOMES, strict=True):
            for i, part in enumerate(parts):
                c.label(center, 57.5 + 15 * (i - (len(parts) - 1) / 2), part, size=12.5, align="center")
    else:
        for i, label in enumerate(EXPLANATIONS):
            x, y = 11 + 345 * (i // 2), 27 + 24 * (i % 2)
            c.rect(x, y - 10, 10, 10, EXPLANATION_COLORS[i])
            c.label(x + 18, y, label, spacing=-0.3)
        headings = ("Inside", "Not here yet", "No expansion", "No others")
        for center, title in zip(CENTERS, headings, strict=True):
            c.label(center, 87, title, size=12, align="center")


def stacked_bars(
    rows: list[tuple[str, np.ndarray]], path: Path, expansion: bool, canvas: type[Canvas]
) -> BarLabels:
    """Two four-row groups, each with a key over four numeric columns."""
    c = canvas(720, 354 if expansion else 375)
    colors = OUTCOME_COLORS if expansion else EXPLANATION_COLORS
    bar_headings(c, expansion)
    drawn = []
    for group, title in enumerate(PRIOR_LABELS):
        first = (100 if expansion else 121) + GROUP_STEP * group
        heading = first - 31 if group else (59 if expansion else 88)
        c.label(11, heading, title, "bold", 14.4)
        for center, color in zip(CENTERS, colors, strict=True):
            c.rect(center - RULE_WIDTH / 2, first - 26, RULE_WIDTH, 4 if expansion else 3.8, color)
        for index, (name, shares) in enumerate(rows[group * 4 : group * 4 + 4]):
            y = first + ROW_STEP * index
            c.label(11, y, name, size=13.8, color=NOTE)
            labels = [percent_label(p) for p in shares]
            left = 95.0
            for j, (center, color) in enumerate(zip(CENTERS, colors, strict=True)):
                # Slightly overlap adjacent segments to avoid hairlines at their boundaries.
                right = 95 + 2.53 * sum(shares[: j + 1])
                c.rect(left, y - 12, right - left + (0.015 if j < 3 else 0), 14.3, color)
                left = right
                if expansion:
                    c.label(center, y, labels[j], size=14.65, align="center")
                else:
                    c.label(center + RULE_WIDTH / 2, y, labels[j], size=14.65, align="right")
            if index < 3:
                c.line(11, y + 9.6, 709, y + 9.6, 0.8, "#ebeef1")
            drawn.append(labels)
    c.save(path)
    return drawn


def explanations(outcomes: pd.DataFrame, shape: str, path: Path, canvas: type[Canvas] = Canvas) -> BarLabels:
    """Draw the posterior shares of the four explanations of empty skies."""
    table = figure_outcomes(outcomes) if shape == "olson" else outcomes
    return stacked_bars(outcome_rows(table, shape, 1), path, False, canvas)


def own_outcomes(outcomes: pd.DataFrame, shape: str, path: Path, canvas: type[Canvas] = Canvas) -> BarLabels:
    """Draw the four possible expansion outcomes for our civilization."""
    return stacked_bars(outcome_rows(outcomes, shape, 2), path, True, canvas)


# Conditional medians and 5th–95th percentiles inside quiet territory, in row order.
PANELS = (
    ("Civilizations reaching our stage to date", "per Milky Way stellar mass"),
    ("Quiet expansion origins in our past light cone", ""),
    ("Median launch date in our past light cone", "(Gyr after the Big Bang)"),
    ("Age of the expansion that enveloped us", "(Gyr)"),
    ("Stellar mass per territory", "(Milky Way equivalents)"),
    ("Time since our location was enveloped", "(Gyr)"),
    ("Civilizations reaching our stage to date", "per quiet territory"),
    ("Distance to the expansion’s origin", "(million light-years, today’s distances)"),
)
LOG_PANELS = {1, 2, 5, 7, 8}
HEADING = 13.3
MEDIAN_SIZE = 0.9 * HEADING
# Published axis windows (log10 for counts and distances, linear for dates).
LIMITS = {
    "hanson": [
        (-2.16, 3.55),
        (2.53, 5.71),
        (5.30, 8.07),
        (6.39, 8.75),
        (3.34, 5.99),
        (5.36, 8.57),
        (3.29, 7.88),
        (1.93, 3.33),
    ],
    "olson": [
        (-1.85, 2.77),
        (3.46, 5.07),
        (5.64, 7.86),
        (6.28, 8.80),
        (3.84, 5.21),
        (5.80, 8.30),
        (2.84, 7.63),
        (1.93, 3.30),
    ],
    "cook": [
        (-2.61, 3.31),
        (2.32, 5.98),
        (4.94, 7.90),
        (6.68, 8.93),
        (3.16, 6.25),
        (5.43, 8.87),
        (3.04, 7.63),
        (1.86, 3.40),
    ],
}


def key(c: Canvas, intervals: bool) -> None:
    for i, (color, name) in enumerate(zip(PALETTE, PRIOR_LABELS, strict=True)):
        start = 11 + 262 * i
        if intervals:
            c.line(start, 15, start + 22, 15, 2.9, color, True)
            c.dot(start + 11, 15, 4.2, color)
        else:
            c.dot(start + 6, 15, 4.7, color)
        c.label(start + (30 if intervals else 21), 20, name, "scale", 13.4)


def tick(exponent: int) -> str:
    superscript = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
    return {0: "1", 1: "10"}.get(exponent, "10" + str(exponent).translate(superscript))


def median_heading(c: Canvas, panel: int, cx: float, y: float) -> None:
    """Center the complete heading, including units when they share the first line."""
    title, rest = PANELS[panel - 1]
    if panel in (2, 4):
        y += 8
    if panel in (4, 5, 6):
        label_width = c.text_width(title + " ", "medium", HEADING)
        start = cx - (label_width + c.text_width(rest, "regular", 12.5)) / 2
        c.label(start, y, title, "medium", HEADING)
        c.label(start + label_width, y, rest, size=12.5, color=NOTE)
    else:
        c.label(cx, y, title, "medium", HEADING, align="center")
        if panel in (1, 7):
            c.label(cx, y + 16, rest, "medium", HEADING, align="center")
        elif rest:
            c.label(cx, y + 16, rest, size=12.5, color=NOTE, align="center")


def median_label(x: float) -> str:
    """Two significant figures; one decimal below ten."""
    size = abs(x)
    if size >= 1e6:
        return f"{x / 1e6:.1f} million"
    if size >= 100:
        return f"{float(f'{x:.2g}'):,.0f}"
    if size >= 10:
        return f"{x:.0f}"
    if size >= 1:
        return f"{x:.1f}"
    return f"{x:.2g}"


def axis_window(
    bounds: tuple[float, float], labels: list[tuple[float, float]], span: float
) -> tuple[float, float]:
    """Widen a published axis if different input values or their labels would be clipped.

    Each constraint gives a position in axis units and space in points needed
    to its left (negative) or right (positive). Recompute padding after widening.
    """
    lo, hi = bounds
    for _ in range(50):
        scale = (hi - lo) / span
        edges = [x + pad * scale for x, pad in labels]
        if min(edges) >= lo - 1e-10 and max(edges) <= hi + 1e-10:
            return lo, hi
        lo, hi = min(lo, min(edges)), max(hi, max(edges))
    raise ValueError("The labels are too wide for this panel")


def conditional_panel(c: Canvas, shape: str, panel: int, table: pd.DataFrame, drawn: MedianLabels) -> None:
    ix = panel - 1
    x = 11 + 364 * (ix % 2)
    title_y = 53 + 154 * (ix // 2) - (16 if panel > 6 else 0)
    y = title_y - (16 if panel in (5, 6) else 0)
    median_heading(c, panel, x + 166, title_y)
    left, span = x + 7, 318
    logged = panel in LOG_PANELS
    data = []
    edges = []
    for prior in PRIORS:
        row = table[(table.mu0_prior == prior) & (table.panel == panel)]
        if len(row) != 1:
            raise ValueError(f"Expected one row for panel {panel}, {prior}")
        values = tuple(float(row[k].iloc[0]) for k in ("p05", "median", "p95"))
        data.append(values)
        label = median_label(values[1])
        drawn[panel, prior] = label
        a, b, d = (log10(v) if logged else v for v in values)
        half = width(label, "bold", MEDIAN_SIZE) / 2
        edges.extend([(a, -1.5), (b, -half), (b, half), (d, 1.5)])
    lo, hi = axis_window(LIMITS[shape][ix], edges, span)

    def position(v: float) -> float:
        return left + span * (v - lo) / (hi - lo)

    c.line(left, y + 100, left + span, y + 100, 0.85, DIV)
    factor = 1 if logged else 2
    for k in range(ceil(lo * factor), floor(hi * factor) + 1):
        tx = position(k / factor)
        c.line(tx, y + 29, tx, y + 103, 0.8, GRID)
        c.label(tx, y + 116, tick(k) if logged else f"{k / 2:.1f}", "scale", 11.7, MUTED, "center")

    # Retain data-coordinate artists for Matplotlib users and for interval checks.
    first, step = y + 52, 34
    if not isinstance(c, PublicationCanvas):
        ax = c.figure.add_axes((left / c.w, 1 - (first + step) / c.h, span / c.w, step / c.h), zorder=2.5)
        ax.set_axis_off()
        if logged:
            ax.set_xscale("log")
            ax.set_xlim(10**lo, 10**hi)
        else:
            ax.set_xlim(lo, hi)
        ax.set_ylim(1, 0)
    for i, (prior, color) in enumerate(zip(PRIORS, PALETTE, strict=True)):
        low, md, high = data[i]
        mid = position(log10(md) if logged else md)
        yy = first + step * i
        if isinstance(c, PublicationCanvas):
            a, b = [position(log10(v) if logged else v) for v in (low, high)]
            c.line(a, yy, b, yy, 2.85, color, True)
            c.dot(mid, yy, 5.35, WHITE)
            c.dot(mid, yy, 3.96, color)
        else:
            ax.plot(
                [low, high], [i, i], color=color, lw=2.85, solid_capstyle="round", clip_on=False, label=prior
            )
            ax.plot([md], [i], "o", ms=9.31, color=color, mec=WHITE, mew=1.39, clip_on=False)
        text = drawn[panel, prior]
        length = width(text, "bold", MEDIAN_SIZE)
        c.rect(mid - length / 2 - 2, yy - 22.5, length + 4, 16, WHITE)
        c.label(mid, yy - 10, text, "bold", MEDIAN_SIZE, align="center")


def medians(table: pd.DataFrame, path: Path, canvas: type[Canvas] = Canvas) -> MedianLabels:
    """Plot all eight conditional distributions on their own scales."""
    values = table[["p05", "median", "p95"]].to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (np.diff(values, axis=1) < 0).any()
        or (table.panel.isin(LOG_PANELS) & (table.p05 <= 0)).any()
    ):
        raise ValueError(f"Invalid conditional percentiles for {path.name}")
    (shape,) = table["shape"].unique()
    c = canvas(720, 632)
    key(c, True)
    drawn: MedianLabels = {}
    for panel in range(1, 9):
        conditional_panel(c, shape, panel, table, drawn)
    c.save(path)
    return drawn


SHAPE_ROWS = (
    ("cook1", "Cook, 1 step"),
    ("cook", "Cook, 2 steps"),
    ("hanson", "Hanson et al., 6 steps"),
    ("cook4", "Cook, 4 steps"),
    ("olson", "Olson"),
    ("hanson12", "Hanson et al., 12 steps"),
    ("hanson_undelayed", "Hanson et al., no delay"),
    ("cook_unadjusted", "Cook, no delay"),
)
METRICS = (
    ("stellar_mass_MW", ("Stellar mass per quiet territory", "(Milky Way equivalents)"), (3.18, 7.19)),
    ("distance_Mly", PANELS[7], (2.18, 3.55)),
    ("civs_per_MW", PANELS[0], (-0.85, 4.44)),
    ("civs_per_quiet_territory", PANELS[6], (3.24, 9.81)),
)
ROW = "#f5f8fa"
PAIR_SIZE = 13.4 * 0.9


def territory_label(x: float) -> str:
    """Two significant figures, with millions as M; one decimal below ten."""
    rounded = float(f"{x:.2g}")
    if rounded >= 1e6:
        millions = rounded / 1e6
        return f"{millions:.1f}M" if millions < 10 else f"{millions:,.0f}M"
    if rounded >= 10:
        return f"{rounded:,.0f}"
    return f"{x:.1f}"


def territories(table: pd.DataFrame, path: Path, canvas: type[Canvas] = Canvas) -> TerritoryLabels:
    """Compare two posterior medians per shape, always on the same baseline."""
    values = table.set_index(["metric", "shape", "mu0_prior"], verify_integrity=True)["median"]
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Territory medians must be finite and positive on logarithmic axes")
    drawn: TerritoryLabels = {}
    c = canvas(828, 652)
    key(c, False)
    for row in (0, 1):
        y = 58 + 308 * row
        c.label(11, y + 17, "Emergence shape", "bold", 13, NOTE)
        for i, (_, name) in enumerate(SHAPE_ROWS):
            yy = y + 46 + 28 * i
            if i % 2 == 0:
                # The white gutter separates the independent scales.
                c.rect(9, yy - 13, 470, 26, ROW)
                c.rect(499, yy - 13, 318, 26, ROW)
            c.label(11, yy + 4.5, name, size=12.9)
    for j, (metric, (title, subtitle), bounds) in enumerate(METRICS):
        y = 58 + 308 * (j // 2)
        left, span = 161 + 341 * (j % 2), 315
        center = left + span / 2
        c.label(center, y, title, "bold", 13.4, align="center")
        if j >= 2:
            c.label(center, y + 17, subtitle, "bold", 13.4, align="center")
        else:
            c.label(center, y + 17, subtitle, size=12.5, color=NOTE, align="center")
        pairs = []
        edges = []
        for shape, _ in SHAPE_ROWS:
            pair = []
            for prior, color in zip(PRIORS, PALETTE, strict=True):
                value = float(values[metric, shape, prior])
                label = territory_label(value)
                drawn[metric, shape, prior] = label
                pair.append((log10(value), label, color))
            pair.sort()
            for sign, (v, label, _) in zip((-1, 1), pair, strict=True):
                edges.append((v, sign * (8 + width(label, "bold", PAIR_SIZE))))
            pairs.append(pair)
        lo, hi = axis_window(bounds, edges, span)
        for k in range(ceil(lo), floor(hi) + 1):
            tx = left + (k - lo) * span / (hi - lo)
            c.line(tx, y + 31, tx, y + 258, 0.85, "#dce5eb")
            c.label(tx, y + 273, tick(k), "scale", 12, MUTED, "center")
        c.line(left, y + 256, left + span, y + 256, 0.9, DIV)
        for i, pair in enumerate(pairs):
            yy = y + 46 + 28 * i
            bg = ROW if i % 2 == 0 else WHITE
            xs = [left + (v - lo) * span / (hi - lo) for v, _, _ in pair]
            c.line(xs[0], yy, xs[1], yy, 1.8, "#acbbc5", True)
            for side, x, (_, label, color) in zip((-1, 1), xs, pair, strict=True):
                if xs[1] - xs[0] >= 10:
                    c.dot(x, yy, 5.2, WHITE)
                c.dot(x, yy, 4.05, color)
                length = width(label, "bold", PAIR_SIZE)
                start = x - 8 - length if side < 0 else x + 8
                c.rect(start - 1, yy - 8.5, length + 2, 17, bg)
                c.label(start, yy + PAIR_SIZE * 0.354, label, "bold", PAIR_SIZE)
    c.save(path)
    return drawn


def render(
    results: str | Path, figdir: str | Path | None = None, *, publication: bool = False
) -> dict[str, BarLabels | MedianLabels | TerritoryLabels]:
    """Draw the ten figures and return every printed estimate keyed by file name."""
    results = Path(results)
    figdir = figure_directory(results, Path(figdir) if figdir else None)
    figdir.mkdir(parents=True, exist_ok=True)
    canvas = PublicationCanvas if publication else Canvas
    outcomes = pd.read_csv(results / "benchmark_outcomes.csv")
    labels: dict[str, BarLabels | MedianLabels | TerritoryLabels] = {}
    with mpl.style.context("default"), mpl.rc_context(style()):
        for shape in MAIN:
            for tag, draw in (("explanations", explanations), ("expansion_outcomes", own_outcomes)):
                name = f"{shape}_{tag}.png"
                labels[name] = draw(outcomes, shape, figdir / name, canvas)
            table = pd.read_csv(results / f"{shape}_conditional_full.csv")
            if not table["shape"].eq(shape).all():
                raise ValueError(f"Unexpected shape in {shape}_conditional_full.csv")
            name = f"{shape}_conditional_medians.png"
            labels[name] = medians(table, figdir / name, canvas)
        table = pd.read_csv(results / "eight_shape_territories.csv")
        name = "eight_shape_territory_medians.png"
        labels[name] = territories(table, figdir / name, canvas)
    return labels


def main() -> None:
    """Read the selected results and write all ten full-posterior figures."""
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument(
        "results",
        nargs="?",
        type=Path,
        default=PUBLISHED,
        help="directory holding the result CSVs",
    )
    cli.add_argument(
        "--out", type=Path, help="PNG directory (default: figures/ alongside verification reports)"
    )
    cli.add_argument(
        "--publication", action="store_true", help="use ReportLab and pdftocairo for the original PNGs"
    )
    args = cli.parse_args()
    try:
        figdir = figure_directory(args.results, args.out)
    except ValueError as error:
        cli.error(str(error))
    try:
        labels = render(args.results, figdir, publication=args.publication)
    except ModuleNotFoundError as error:
        if not args.publication or error.name != "reportlab":
            raise
        cli.error("--publication requires ReportLab. See the rendering instructions in SIMULATIONS.md.")
    print(f"Drew {len(labels)} figures in {figdir}.")


if __name__ == "__main__":
    main()
