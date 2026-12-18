"""Draw ten figures summarizing the full SIA posterior from the result tables.

For Hanson, Olson and Cook, draw the four explanations for empty skies, the outcomes for
our civilization, and the medians with 5th–95th percentile ranges inside quiet territory.
The last figure compares territory medians across eight shapes. The CSVs supply all
plotted values. Only the printed labels are rounded.

    python analysis/essay_figures.py                      # reads replication_results/
    python analysis/essay_figures.py reproduced --out figs

The script uses Inter if installed. Font and Matplotlib versions can affect text placement.
"""

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, NullFormatter

if not TYPE_CHECKING and __spec__ is None:
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .paths import PUBLISHED, figure_directory

BarLabels = list[list[str]]
MedianLabels = dict[tuple[int, str], str]
TerritoryLabels = dict[tuple[str, str, str], str]

MAIN = ("hanson", "olson", "cook")
PRIORS = ("Log-uniform", "Soft cutoff")
PRIOR_LABELS = {"Log-uniform": "Log-uniform prior over μ₀", "Soft cutoff": "Soft-cutoff prior over μ₀"}
Q_PRIORS = ("Uniform", "A", "B", "C")

SURF = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
STYLE = {
    # The essay's figures were drawn with these two settings, which differ from Matplotlib's defaults.
    "figure.dpi": 200,
    "text.hinting": "no_hinting",
    "font.size": 10,
    "text.color": INK,
    "axes.facecolor": SURF,
    "figure.facecolor": SURF,
    "savefig.facecolor": SURF,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
}


def style() -> dict[str, object]:
    """The figures' settings, with Inter when it is installed."""
    if any(f.name == "Inter" for f in font_manager.fontManager.ttflist):
        return {**STYLE, "font.family": ["Inter"]}
    return dict(STYLE)


# ---------------------------------------------------------------- stacked bars: explanations and outcomes

EXPLANATIONS = (
    "Inside quiet-expansionist territory",
    "Quiet expansion in our past light cone, not yet here",
    "Other civilizations in our past light cone, none expanded",
    "No other civilization in our past light cone",
)
OUTCOMES = (
    "Inside quiet territory, intrinsic non-expansion",
    "Inside quiet territory, expansion prevented",
    "Outside quiet territory, intrinsic non-expansion",
    "Outside quiet territory, initiates expansion",
)


def percent_in_bar(w: float) -> str:
    """Show enough decimals to distinguish a nearly certain outcome from certainty."""
    if 99.95 <= w < 100:  # would round to "100.0%" although some posterior mass is elsewhere
        d = 2
        while f"{w:.{d}f}" == f"{100:.{d}f}":
            d += 1
        return f"{w:.{d}f}%"
    return (f"{w:.1f}%" if w > 99.5 else f"{w:.0f}%") if w >= 9.95 else f"{w:.1f}%"


def percent_beside_bar(w: float) -> str:
    """Format small percentages for labels outside the stacked bars."""
    if w >= 0.95:
        return f"{w:.1f}%"
    if 0 < w < 0.00005:
        return "<0.0001%"
    t = f"{w:.2g}"
    if "e" in t or len(t.split(".")[-1]) > 4:
        t = f"{w:.4f}".rstrip("0")
    return t + "%"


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


def raster_figure(width: float, height: float) -> Figure:
    """Measure labels on the same raster canvas used for PNG output."""
    fig = Figure(figsize=(width, height))
    FigureCanvasAgg(fig)
    return fig


def stacked_bars(
    rows: list[tuple[str, np.ndarray]],
    names: tuple[str, ...],
    colors: list[str],
    text_colors: list[str],
    path: Path,
) -> BarLabels:
    """Horizontal 100% bars in two groups of four. Each segment's percentage is printed inside it
    where the text fits, and otherwise in a key to the right of the bar, in segment order.
    Returns the labels as drawn, four per row."""
    fig = raster_figure(11, 4.9)
    ax = fig.subplots()
    fig.subplots_adjust(left=0.077, right=0.79, top=0.862, bottom=0.135)
    ypos = []
    y = 0.0
    for k in range(len(rows)):
        if k == 4:
            y += 1.0
        ypos.append(y)
        y += 1
    ax.set_ylim(ypos[-1] + 0.55, ypos[0] - 1.05)
    ax.set_xlim(0, 100)
    fig.canvas.draw()
    to_data = ax.transData.inverted()

    def width(text: Text) -> float:
        box = text.get_window_extent()
        return to_data.transform((box.x1, 0))[0] - to_data.transform((box.x0, 0))[0]

    drawn = []
    for yy, (_, percent) in zip(ypos, rows, strict=True):
        left = 0.0
        beside = []
        labels = [percent_in_bar(w) for w in percent]
        for j, w in enumerate(percent):
            if w > 0:
                ax.barh(yy, w, left=left, height=0.56, color=colors[j], lw=0, zorder=3)
            t = ax.text(
                left + 0.9,
                yy,
                labels[j],
                va="center",
                ha="left",
                color=text_colors[j],
                fontsize=9.5,
                fontweight="semibold",
                zorder=4,
            )
            if width(t) + 1.5 > w:
                t.remove()
                beside.append((j, w))
            left += w
        x = 101.3
        for j, w in beside:
            ax.plot(
                [x + 0.45], [yy], marker="s", ms=6.5, color=colors[j], mec="none", clip_on=False, zorder=5
            )
            t = ax.text(
                x + 1.5,
                yy,
                percent_beside_bar(w),
                va="center",
                ha="left",
                color=INK2,
                fontsize=9,
                clip_on=False,
            )
            labels[j] = percent_beside_bar(w)
            x += 1.5 + width(t) + 1.3
        drawn.append(labels)
    ax.set_yticks(ypos)
    ax.set_yticklabels([label for label, _ in rows], fontsize=10)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for first, prior in zip((0, 4), PRIORS, strict=True):
        ax.text(
            0,
            ypos[first] - 0.62,
            PRIOR_LABELS[prior],
            fontsize=10,
            fontweight="semibold",
            color=INK,
            va="bottom",
            ha="left",
        )
    ax.set_xlabel("Share of SIA posterior probability")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(
        handles,
        names,
        loc="upper left",
        bbox_to_anchor=(ax.get_position().x0, 0.985),
        ncol=2,
        fontsize=9.5,
        handlelength=1.0,
        handleheight=1.0,
        columnspacing=2.0,
        borderpad=0,
        borderaxespad=0,
    )
    fig.savefig(path, dpi=200)
    return drawn


def explanations(outcomes: pd.DataFrame, shape: str, path: Path) -> BarLabels:
    """Draw the posterior shares of the four explanations of empty skies."""
    return stacked_bars(
        outcome_rows(outcomes, shape, 1),
        EXPLANATIONS,
        [BLUE, ORANGE, AQUA, YELLOW],
        ["#ffffff", "#ffffff", "#ffffff", INK],
        path,
    )


def own_outcomes(outcomes: pd.DataFrame, shape: str, path: Path) -> BarLabels:
    """Draw the four possible expansion outcomes for our civilization."""
    return stacked_bars(
        outcome_rows(outcomes, shape, 2),
        OUTCOMES,
        ["#6da7ec", "#1c5cab", "#a09e96", ORANGE],
        [INK, "#ffffff", INK, "#ffffff"],
        path,
    )


# Medians and 5–95% ranges inside quiet territory

# Panel titles in drawing order, left column first, with their table numbers.
PANELS = (
    ("Civilizations at our stage arisen per Milky Way stellar mass to date", 1),
    ("Median launch date in our past light cone (Gyr after Big Bang)", 3),
    ("Stellar mass per territory (Milky Way equivalents)", 5),
    ("Civilizations at our stage arisen per quiet territory to date", 7),
    ("Quiet expansion origins in our past light cone", 2),
    ("Age of the expansion that enveloped us (Gyr)", 4),
    ("Time since our location was enveloped (Gyr)", 6),
    ("Distance to its origin (million light-years, comoving)", 8),
)
LOG_PANELS = {1, 2, 5, 7, 8}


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


def medians(table: pd.DataFrame, path: Path) -> MedianLabels:
    """One panel per quantity: the 5-95% range as a line, the median as a dot with its value above.
    Returns the printed labels by (panel, prior)."""
    values = table[["p05", "median", "p95"]].to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (np.diff(values, axis=1) < 0).any()
        or (table.panel.isin(LOG_PANELS) & (table.p05 <= 0)).any()
    ):
        raise ValueError(f"Invalid conditional percentiles for {path.name}")
    fig = raster_figure(12, 6.7)
    axes = fig.subplots(4, 2)
    drawn = {}
    for ax, (title, panel) in zip(axes.T.ravel(), PANELS, strict=True):
        for yy, (prior, color) in enumerate(zip(PRIORS, (BLUE, ORANGE), strict=True)):
            row = table[(table.mu0_prior == prior) & (table.panel == panel)]
            if len(row) != 1:
                raise ValueError(f"Expected one row for panel {panel}, {prior}")
            lo, md, hi = (float(row[c].iloc[0]) for c in ("p05", "median", "p95"))
            ax.plot([lo, hi], [yy, yy], color=color, lw=3, solid_capstyle="round", zorder=3, label=prior)
            ax.plot([md], [yy], "o", ms=9, color=color, mec=SURF, mew=2, zorder=4)
            ax.annotate(
                median_label(md),
                (md, yy),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=9.5,
                color=INK,
                fontweight="semibold",
            )
            drawn[(panel, prior)] = median_label(md)
        if panel in LOG_PANELS:
            ax.set_xscale("log")
        ax.set_ylim(1.6, -0.75)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.set_title(title, fontsize=10)
        ax.margins(x=0.12)
        if panel in LOG_PANELS:
            # Label powers of ten only, and keep at least two of them in view.
            ax.xaxis.set_minor_formatter(NullFormatter())
            lo, hi = ax.get_xlim()
            l0, l1 = np.log10(lo), np.log10(hi)
            if np.floor(l1) - np.ceil(l0) + 1 < 2:
                down = l0 - (np.floor(l0) - np.log10(1.12))
                up = (np.ceil(l1) + np.log10(1.12)) - l1
                if down <= up:
                    ax.set_xlim(10 ** np.floor(l0) / 1.12, hi)
                else:
                    ax.set_xlim(lo, 10 ** np.ceil(l1) * 1.12)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.03, right=0.985, top=0.885, bottom=0.05, hspace=0.95, wspace=0.07)
    fig.legend(
        handles,
        [PRIOR_LABELS[x] for x in labels],
        loc="upper left",
        bbox_to_anchor=(axes[0, 0].get_position().x0, 0.985),
        ncol=2,
        fontsize=10,
        handlelength=1.6,
        borderpad=0,
        borderaxespad=0,
    )
    fig.savefig(path, dpi=200)
    return drawn


# ---------------------------------------------------------------- territory medians across eight shapes

# Row order and labels of the essay's figure. The three benchmark shapes are set in bold.
SHAPE_ROWS = (
    ("cook1", "Cook, 1 step", False),
    ("cook", "Cook, 2 steps", True),
    ("hanson", "Hanson et al., 6 steps", True),
    ("cook4", "Cook, 4 steps", False),
    ("olson", "Olson", True),
    ("hanson12", "Hanson et al., 12 steps", False),
    ("hanson_undelayed", "Hanson et al., no delay", False),
    ("cook_unadjusted", "Cook, no delay", False),
)
METRICS = (
    ("stellar_mass_MW", "Stellar mass per quiet territory (Milky Way equivalents)"),
    ("distance_Mly", "Distance to origin (million light-years)"),
    ("civs_per_MW", "Civilizations at our stage arisen per Milky Way stellar mass to date"),
    ("civs_per_quiet_territory", "Civilizations at our stage arisen per quiet territory to date"),
)
OFFSET = 9.5  # points between a dot's centre and its label
EDGE = 7.0  # points kept free between a label and the panel edge
LABEL_SIZE = 9.5
CAP = 0.727  # cap height of Inter in em: labels are centred on the dots by their digits


def territory_label(x: float) -> str:
    """Two significant figures, with millions as M; one decimal below ten."""
    rounded = float(f"{x:.2g}")
    if rounded >= 1e6:
        millions = rounded / 1e6
        return f"{millions:.1f}M" if millions < 10 else f"{millions:,.0f}M"
    if rounded >= 10:
        return f"{rounded:,.0f}"
    return f"{x:.1f}"


def territories(table: pd.DataFrame, path: Path) -> TerritoryLabels:
    """One panel per quantity and one row per shape: the two medians as dots joined by a thin line,
    each with its value beside it. Returns the printed labels by (metric, shape, prior)."""
    medians_by_key = table.set_index(["metric", "shape", "mu0_prior"], verify_integrity=True)["median"]
    if not np.isfinite(medians_by_key).all() or (medians_by_key <= 0).any():
        raise ValueError("Territory medians must be finite and positive on logarithmic axes")
    fig = raster_figure(12, 6.9)
    axes = fig.subplots(2, 2)
    fig.canvas.draw()

    def text_width(text: str, size: float = LABEL_SIZE, weight: str = "semibold") -> float:
        t = fig.text(0, 0, text, fontsize=size, fontweight=weight)
        w = t.get_window_extent().width * 72 / fig.dpi
        t.remove()
        return w

    # Reserve room for the row names in both columns. DejaVu Sans is wider than Inter.
    row_width = max(text_width(name, 10, "semibold" if bold else "regular") for _, name, bold in SHAPE_ROWS)
    left = max(0.148, (row_width + 12 + EDGE) / (fig.get_figwidth() * 72))
    right = 0.988
    gap = max(0.47, 2 * left / (right - 2 * left))  # wspace is measured in axes widths
    fig.subplots_adjust(left=left, right=right, top=0.868, bottom=0.052, hspace=0.33, wspace=gap)

    def limits(ax: Axes, pairs: list[tuple[tuple[float, str], tuple[float, str]]]) -> tuple[float, float]:
        """Log-axis limits such that every label fits inside the panel."""
        W = ax.get_position().width * fig.get_figwidth() * 72
        left = [(np.log10(min(a, b)), text_width(sa if a < b else sb)) for (a, sa), (b, sb) in pairs]
        right = [(np.log10(max(a, b)), text_width(sb if a < b else sa)) for (a, sa), (b, sb) in pairs]
        L = min(x for x, _ in left)
        R = max(x for x, _ in right)
        for _ in range(60):
            s = W / (R - L)
            L = min(x - (w + OFFSET + EDGE) / s for x, w in left)
            R = max(x + (w + OFFSET + EDGE) / s for x, w in right)
        return L, R

    drawn = {}
    row_labels = []
    n = len(SHAPE_ROWS)
    for ax, (metric, _) in zip(axes.ravel(), METRICS, strict=True):
        pairs = []
        for shape, _, _ in SHAPE_ROWS:
            a, b = (float(medians_by_key[(metric, shape, prior)]) for prior in PRIORS)
            pairs.append(((a, territory_label(a)), (b, territory_label(b))))
            drawn[(metric, shape, PRIORS[0])], drawn[(metric, shape, PRIORS[1])] = (
                territory_label(a),
                territory_label(b),
            )
        ax.set_xscale("log")
        L, R = limits(ax, pairs)
        if np.floor(R) - np.ceil(L) < 1:  # fewer than two decade ticks: reach the nearer one
            left_tick, right_tick = np.ceil(L) - 1, np.floor(R) + 1
            if L - left_tick <= right_tick - R:
                L = left_tick - 0.03
            else:
                R = right_tick + 0.03
        ax.set_xlim(10**L, 10**R)
        for i, ((a, sa), (b, sb)) in enumerate(pairs):
            ax.plot([a, b], [i, i], color=AXIS, lw=1.6, solid_capstyle="round", zorder=2)
            for x, color in ((b, ORANGE), (a, BLUE)):  # blue on top where the two touch
                ax.plot([x], [i], "o", ms=9, color=color, mec=SURF, mew=2, zorder=4 if color == BLUE else 3)
            left_label, right_label = ((a, sa), (b, sb)) if a < b else ((b, sb), (a, sa))
            for side, (x, text) in ((-1, left_label), (1, right_label)):
                ax.annotate(
                    text,
                    (x, i),
                    xytext=(side * OFFSET, -CAP * LABEL_SIZE / 2),
                    textcoords="offset points",
                    ha="right" if side < 0 else "left",
                    va="baseline",
                    fontsize=LABEL_SIZE,
                    color=INK,
                    fontweight="semibold",
                    zorder=5,
                )
        ax.set_ylim(n - 0.45, -0.6)
        ax.set_yticks([])
        row_labels.append(
            [
                ax.annotate(
                    name,
                    (0, i),
                    xycoords=ax.get_yaxis_transform(),
                    xytext=(-12, -CAP * 10 / 2),
                    textcoords="offset points",
                    ha="right",
                    va="baseline",
                    fontsize=10,
                    color=INK,
                    fontweight="semibold" if bold else "regular",
                )
                for i, (_, name, bold) in enumerate(SHAPE_ROWS)
            ]
        )
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
    fig.canvas.draw()
    x_left = []
    for ax, labels, (_, title) in zip(
        axes.ravel(), row_labels, METRICS, strict=True
    ):  # headings start at the row labels' left edge
        x0 = min(label.get_window_extent().x0 for label in labels)
        xf = fig.transFigure.inverted().transform((x0, 0))[0]
        fig.text(
            xf,
            ax.get_position().y1 + 0.020,
            title,
            fontsize=10,
            fontweight="semibold",
            color=INK,
            ha="left",
            va="bottom",
        )
        x_left.append(xf)
    handles = [Line2D([], [], marker="o", ls="", ms=9, color=c, mec=SURF, mew=2) for c in (BLUE, ORANGE)]
    fig.legend(
        handles,
        [PRIOR_LABELS[p] for p in PRIORS],
        loc="upper left",
        bbox_to_anchor=(x_left[0] - 0.004, 0.982),
        ncol=2,
        fontsize=10,
        handlelength=1.0,
        handletextpad=0.5,
        columnspacing=2.2,
        borderpad=0,
        borderaxespad=0,
    )
    fig.savefig(path, dpi=200)
    return drawn


# ---------------------------------------------------------------- all ten figures


def render(
    results: str | Path, figdir: str | Path | None = None
) -> dict[str, BarLabels | MedianLabels | TerritoryLabels]:
    """Draw the ten figures from the CSVs in `results`. Returns every printed label by file name."""
    results = Path(results)
    figdir = figure_directory(results, Path(figdir) if figdir else None)
    figdir.mkdir(parents=True, exist_ok=True)
    settings = style()
    if "font.family" not in settings:
        print("Inter is not installed. Drawing with Matplotlib's default font.", flush=True)
    outcomes = pd.read_csv(results / "benchmark_outcomes.csv")
    labels: dict[str, BarLabels | MedianLabels | TerritoryLabels] = {}
    with plt.style.context("default"), plt.rc_context(settings):
        for shape in MAIN:
            labels[f"{shape}_explanations.png"] = explanations(
                outcomes, shape, figdir / f"{shape}_explanations.png"
            )
            labels[f"{shape}_expansion_outcomes.png"] = own_outcomes(
                outcomes, shape, figdir / f"{shape}_expansion_outcomes.png"
            )
            table = pd.read_csv(results / f"{shape}_conditional_full.csv")
            if not table["shape"].eq(shape).all():
                raise ValueError(f"Unexpected shape in {shape}_conditional_full.csv")
            labels[f"{shape}_conditional_medians.png"] = medians(
                table, figdir / f"{shape}_conditional_medians.png"
            )
        table = pd.read_csv(results / "eight_shape_territories.csv")
        labels["eight_shape_territory_medians.png"] = territories(
            table, figdir / "eight_shape_territory_medians.png"
        )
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
    args = cli.parse_args()
    try:
        figdir = figure_directory(args.results, args.out)
    except ValueError as error:
        cli.error(str(error))
    labels = render(args.results, figdir)
    print(f"Drew {len(labels)} figures in {figdir}.")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
