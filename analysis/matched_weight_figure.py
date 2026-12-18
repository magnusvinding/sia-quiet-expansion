"""Draw the SIA weights of quiet expansion and intrinsic non-expansion at matched fractions.

The essay shows this figure in “Varying p and comparing the separate influences of q and p”.
The weights come from matched_fraction_weights.csv. They are averaged over a log-uniform prior
on μ₀ and scaled to 1 at 0%. The curves between the markers are monotone (PCHIP) interpolations.

    python analysis/matched_weight_figure.py              # reads replication_results/
    python analysis/matched_weight_figure.py reproduced --out figs

With Matplotlib 3.11.2 and the Liberation Sans files in analysis/fonts/, the PNG matches the essay
image pixel for pixel. Matplotlib 3.10.8 draws the same curves and shifts some text by a few pixels.
"""

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from scipy.interpolate import PchipInterpolator

if not TYPE_CHECKING and __spec__ is None:
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .paths import PUBLISHED, figure_directory

FONTS = Path(__file__).resolve().parent / "fonts"
WIDTH, HEIGHT, DPI = 2000, 1080, 200
BLUE, ORANGE = "#3d78b8", "#cf7f3e"
INK, FRAME, GRID = "#222222", "#444444", "#d9d9d9"
STYLE = {
    "font.family": "Liberation Sans",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans",
    "mathtext.cal": "Liberation Sans",
}
# 100% lies infinitely far along a scale that gives each additional nine the same width. The figure
# places it one step after 99.9999%, behind an axis break.
END = 7.0


def as_printed(weight: float) -> float:
    """Round as in the essay, which moves no marker by more than about 0.1 pixels."""
    if weight >= 1e5:
        return float(f"{weight:.2e}")
    return round(weight, 2 if weight < 100 else 1 if weight < 1000 else 0)


def scientific(weight: float) -> str:
    mantissa, exponent = f"{weight:.2e}".split("e")
    return f"{mantissa}×10$^{{{int(exponent)}}}$"


def draw(fig: Figure, table: pd.DataFrame) -> None:
    table = table.sort_values("fraction")
    if table.fraction.iloc[0] != 0 or table.fraction.iloc[-1] != 1:
        raise ValueError("The matched fractions must run from 0 to 1")
    x = np.append(-np.log10(1 - table.fraction.to_numpy()[:-1]), END)
    quiet = np.array([as_printed(w) for w in table.quiet_weight])
    intrinsic = np.array([as_printed(w) for w in table.intrinsic_weight])
    last = x[-2]
    grid = np.linspace(0, last, 600)
    quiet_curve, intrinsic_curve = (
        10 ** PchipInterpolator(x[:-1], np.log10(w[:-1]))(grid) for w in (quiet, intrinsic)
    )

    ax = fig.add_axes((0.0903849284, 0.1347741649, 0.8769868806, 0.8374480573))
    ax.fill_between(grid, intrinsic_curve, quiet_curve, color=BLUE, alpha=0.18, lw=0)
    ax.plot(grid, quiet_curve, color=BLUE, lw=2.6, zorder=3)
    ax.plot(grid, intrinsic_curve, color=ORANGE, lw=2.6, zorder=3)

    # The last interval is not to scale, so its lines are dashed.
    ax.fill_between(x[-2:], intrinsic[-2:], quiet[-2:], color=BLUE, alpha=0.08, lw=0)
    for weights, color in ((quiet, BLUE), (intrinsic, ORANGE)):
        ax.plot(x[-2:], weights[-2:], color=color, lw=2, ls=(0, (3, 2.5)), zorder=3)
    for weights, color in ((quiet, BLUE), (intrinsic, ORANGE)):
        ax.scatter(x, weights, color=color, s=26, zorder=4, edgecolors="white", linewidths=1.2)

    ax.set_yscale("log")
    ax.set_ylim(0.5, 4e10)
    ax.set_yticks(
        [1, 1e2, 1e4, 1e6, 1e8, 1e10],
        ["1", "10$^2$", "10$^4$", "10$^6$", "10$^8$", "10$^{10}$"],
    )
    ax.minorticks_off()
    ax.set_xlim(-0.05, END + 0.05)
    ax.set_xticks(
        np.arange(8),
        ["0%", "90%", "99%", "99.9%", "99.99%", "99.999%", "99.9999%", "100%"],
        va="baseline",
    )
    ax.tick_params(axis="both", labelsize=13, colors=INK, length=0, pad=7)
    ax.tick_params(axis="x", pad=16.464)
    ax.grid(True, color=GRID, lw=0.8)
    ax.spines[:].set(color=FRAME, linewidth=1)

    # Axis break between 99.9999% and 100%
    below = ax.get_xaxis_transform()
    middle = (last + END) / 2
    for shift in (-0.045, 0.045):
        ax.plot(
            [middle + shift - 0.035, middle + shift + 0.035],
            [-0.018, 0.018],
            transform=below,
            color=FRAME,
            lw=1.2,
            clip_on=False,
            zorder=6,
        )
    ax.plot(
        [middle - 0.045, middle + 0.045],
        [0, 0],
        transform=below,
        color="white",
        lw=2.5,
        clip_on=False,
        zorder=5,
    )

    # Compare the two weights at 99.999%.
    i = int(np.flatnonzero(np.isclose(table.fraction, 0.99999, rtol=0, atol=1e-9))[0])
    ratio = float(table.quiet_weight.iloc[i] / table.intrinsic_weight.iloc[i])
    ax.annotate(
        "",
        xy=(x[i], quiet[i] / 1.6),
        xytext=(x[i], intrinsic[i] * 1.6),
        arrowprops={
            "arrowstyle": "<|-|>",
            "color": "#333333",
            "lw": 1.3,
            "mutation_scale": 12,
            "shrinkA": 0,
            "shrinkB": 0,
        },
        zorder=5,
    )

    def label(x_data: float, baseline: float, text: str, size: float, ha: str) -> None:
        """Place text by its baseline, in pixels above the bottom of the PNG."""
        x_figure = fig.transFigure.inverted().transform(ax.transData.transform((x_data, 1)))[0]
        fig.text(x_figure, baseline / HEIGHT, text, fontsize=size, color=INK, ha=ha, va="baseline")

    label(x[i] + 0.1, 768.1465, f"{round(ratio, -2):,.0f}×", 11.5, "left")
    label(x[i] + 0.1, 734.5221, "higher", 11.5, "left")
    label(x[i] - 0.12, 943.3261, scientific(quiet[i]), 12.5, "right")
    label(x[i] + 0.1, 544.4448, scientific(intrinsic[i]), 12.5, "left")
    label(END / 2, 39, "Value of $q$ or $1 - p$", 15, "center")
    ax.set_ylabel("Relative SIA weight", fontsize=15, color=INK, labelpad=8)

    # Drawing the legend by hand keeps its size the same across Matplotlib versions.
    left, bottom, right, top = 198.8254, 893.3333, 843.9365, 1031.9444
    fig.add_artist(
        FancyBboxPatch(
            (left / WIDTH, bottom / HEIGHT),
            (right - left) / WIDTH,
            (top - bottom) / HEIGHT,
            transform=fig.transFigure,
            boxstyle="round,pad=0,rounding_size=0.003611",
            mutation_aspect=WIDTH / HEIGHT,
            facecolor="white",
            edgecolor="#cccccc",
            alpha=0.95,
            linewidth=1,
            snap=True,
        )
    )
    for y, baseline, color, text in (
        (992.3056, 979.6667, BLUE, "Quiet expansion ($q$)"),
        (939.25, 926.6111, ORANGE, "Intrinsic non-expansion ($1 - p$)"),
    ):
        ends = [224.1032 / WIDTH, 310.7699 / WIDTH]
        fig.add_artist(
            Line2D(ends, [y / HEIGHT] * 2, color=color, lw=2.6, transform=fig.transFigure, zorder=6)
        )
        fig.text(339.6587 / WIDTH, baseline / HEIGHT, text, fontsize=13, color="black", zorder=6)


def render(results: Path, figdir: Path | None = None) -> None:
    """Save the figure from the CSV in `results`."""
    figdir = figure_directory(results, figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    for font in FONTS.glob("LiberationSans-*.ttf"):
        font_manager.fontManager.addfont(font)
    table = pd.read_csv(results / "matched_fraction_weights.csv")
    with plt.style.context("default"), plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI)
        try:
            draw(fig, table)
            fig.savefig(figdir / "matched_fraction_weights.png", dpi=DPI, facecolor="white")
        finally:
            plt.close(fig)


def main() -> None:
    """Read the selected results and write the PNG."""
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("results", nargs="?", type=Path, default=PUBLISHED, help="result CSV directory")
    cli.add_argument("--out", type=Path, help="PNG directory (default: figures/ alongside the reports)")
    args = cli.parse_args()
    try:
        figdir = figure_directory(args.results, args.out)
    except ValueError as error:
        cli.error(str(error))
    render(args.results, figdir)
    print(f"Saved matched_fraction_weights.png in {figdir}.")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
