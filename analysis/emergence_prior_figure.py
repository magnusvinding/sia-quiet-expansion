"""Draw both priors over μ₀ alongside the implied frequency of civilizations per planet.

The essay shows this figure in “Are the upper tails of our priors over μ₀ and q too high?”.
The priors come from analysis/common.py. The frequencies along the top come from
planet_frequencies.csv, which assumes 100 billion planets per Milky Way stellar mass.

    python analysis/emergence_prior_figure.py              # reads replication_results/
    python analysis/emergence_prior_figure.py reproduced --out figs

With Matplotlib 3.11.2 and the Fira Sans files in analysis/fonts/, the PNG matches the essay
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
from matplotlib.patches import Rectangle

if not TYPE_CHECKING and __spec__ is None:
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .common import PRIORS, prior_density
from .paths import PUBLISHED, figure_directory

FONTS = Path(__file__).resolve().parent / "fonts"
WIDTH, HEIGHT, DPI = 2800, 1460, 200
INK, MUTED, GRID, GUIDE, MARKER = "#1d2329", "#5b6470", "#e3e7ec", "#7d8794", "#6f8fb1"
SOFT, SOFT_FILL = "#c26a28", "#f5e2d1"
UNIFORM, UNIFORM_FILL = "#3569a8", "#c3d3e6"
STYLE = {
    "font.family": "Fira Sans",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Fira Sans",
    "mathtext.it": "Fira Sans:italic",
    "mathtext.bf": "Fira Sans",
    "mathtext.cal": "Fira Sans",
    "axes.unicode_minus": False,
}
# Positions on the horizontal axis are values of log₁₀ μ₀.
LOWER, CUTOFF, UPPER = -1, 7, 10
TOP = 13.6  # upper end of the dashed lines, in percent
# Labels above the plot, with the baseline of each line in pixels above the bottom of the PNG.
UNITS = {
    1: ("quadrillion", (1269.4187, 1192.8249)),
    4: ("trillion", (1269.4187, 1192.8249)),
    7: ("billion", (1343.4187, 1266.8249, 1191.1530)),
    10: ("million", (1269.4187, 1192.8249)),
    13: ("thousand", (1269.4187, 1193.5905)),
}


def planets_per_civilization(table: pd.DataFrame, log_mu: int) -> str:
    """Range from Hanson et al.’s shape to Olson’s, in the unit used for this value of μ₀."""
    scale = 10.0 ** (16 - log_mu)
    rows = table[np.isclose(np.log10(table.mu0), log_mu)].set_index("shape").planets_per_civilization
    return f"1 per {rows['hanson'] / scale:.0f}–{rows['olson'] / scale:.0f}"


def draw(fig: Figure, table: pd.DataFrame) -> None:
    ax = fig.add_axes((0.075, 0.2015, 0.9, 0.5918))
    x = np.linspace(LOWER, UPPER, 2000)
    soft = 100 * np.asarray(prior_density(x, PRIORS[1]))
    uniform = 100 / (UPPER - LOWER)

    # The log-uniform fill lies underneath and shows only where that prior is the higher of the two.
    ax.fill_between([LOWER, UPPER], 0, uniform, color=UNIFORM_FILL, lw=0, zorder=1.5)
    ax.fill_between(x, 0, soft, color=SOFT_FILL, lw=0, zorder=2)
    ax.plot(x, soft, color=SOFT, lw=2.4, zorder=3.2, solid_capstyle="round")
    ax.plot([LOWER, LOWER], [0, soft[0]], color=SOFT, lw=2.4, zorder=3.2)
    ax.plot(
        [LOWER, UPPER, UPPER],
        [uniform, uniform, 0],
        color=UNIFORM,
        lw=2.4,
        zorder=3.4,
        solid_joinstyle="miter",
    )

    ax.set_xlim(LOWER - 0.25, 14.05)
    ax.set_ylim(0, 14.2)
    ax.set_xticks(
        np.arange(LOWER, 14),
        ["0.1", "1", "10"] + [f"$10^{{{k}}}$" for k in range(2, 14)],
        fontsize=15,
        color=INK,
        va="baseline",
    )
    ax.tick_params(axis="x", length=7, width=1.2, color=INK, pad=22.025)
    levels = [0, 2.5, 5, 7.5, 10, 12.5]
    ax.set_yticks(levels, [f"{level:g}%" for level in levels], fontsize=12.5, color=MUTED)
    ax.tick_params(axis="y", length=0, pad=6)
    for level in levels[1:]:
        ax.axhline(level, color=GRID, lw=0.9, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set(color=INK, linewidth=1.4)
    ax.annotate(
        "",
        xy=(1.025, 0),
        xytext=(1, 0),
        xycoords="axes fraction",
        annotation_clip=False,
        arrowprops={
            "arrowstyle": "-|>",
            "color": INK,
            "lw": 1.4,
            "mutation_scale": 18,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )
    ax.set_ylabel(r"Prior probability per unit of $\log_{10}\,\mu_0$", fontsize=13, color=MUTED, labelpad=10)

    def label(log_mu: float, baseline: float, text: str, size: float) -> None:
        """Center text on a value of log₁₀ μ₀, with its baseline in pixels above the bottom of the PNG."""
        x_figure = fig.transFigure.inverted().transform(ax.transData.transform((log_mu, 0)))[0]
        fig.text(x_figure, baseline / HEIGHT, text, fontsize=size, color=INK, ha="center", va="baseline")

    # The dashed lines leave gaps for the two annotations.
    def dashed(log_mu: int, start: float, end: float, zorder: float = 4) -> None:
        ax.vlines(log_mu, start, end, colors=GUIDE, linestyles=(0, (4, 3)), linewidth=1.2, zorder=zorder)

    dashed(13, 0, TOP, zorder=1)
    for log_mu, below, above in ((CUTOFF, 10.195045, 12.712421), (UPPER, 11.345471, 12.712421)):
        dashed(log_mu, 0, below)
        dashed(log_mu, above, TOP)
    half = 100 * float(prior_density(CUTOFF, PRIORS[1]))
    ax.plot([CUTOFF], [half], "o", ms=8, color=SOFT, mec="white", mew=2, zorder=5)
    label(CUTOFF, 1009.2591, "Soft cutoff: prior", 14)
    label(CUTOFF, 950.9257, "density halved", 14)
    label(UPPER, 1013.0881, "Model upper bound", 14)

    for log_mu, (unit, baselines) in UNITS.items():
        ax.plot([log_mu], [TOP + 0.05], marker="v", ms=15, color=MARKER, clip_on=False, zorder=6)
        lines = [planets_per_civilization(table, log_mu), f"{unit} planets"]
        if log_mu == CUTOFF:
            lines.append("(~1 per Milky Way)")
        for line, baseline in zip(lines, baselines, strict=True):
            label(log_mu, baseline, line, 18.5)

    fig.text(
        0.525,
        127.6344 / HEIGHT,
        r"Expected would-be civilizations in past light cone, $\mu_0$",
        fontsize=16,
        color=INK,
        ha="center",
        va="baseline",
    )
    for left, color, fill, text in (
        (173.90625, SOFT, SOFT_FILL, "Soft-cutoff prior: 12.5% per tenfold interval up to ~10⁴"),
        (
            1344.130208,
            UNIFORM,
            UNIFORM_FILL,
            f"Log-uniform prior: {uniform:.2f}% (1/11) per tenfold interval from 0.1 to 10¹⁰",
        ),
    ):
        fig.add_artist(
            Rectangle(
                (left / WIDTH, 39.297778 / HEIGHT),
                85.555556 / WIDTH,
                34.805556 / HEIGHT,
                facecolor=fill,
                edgecolor="none",
                transform=fig.transFigure,
            )
        )
        fig.add_artist(
            Line2D(
                [left / WIDTH, (left + 85.555556) / WIDTH],
                [58.742222 / HEIGHT] * 2,
                color=color,
                lw=2.4,
                transform=fig.transFigure,
            )
        )
        fig.text((left + 116.666667) / WIDTH, 43.381 / HEIGHT, text, fontsize=14, color=INK)


def render(results: Path, figdir: Path | None = None) -> None:
    """Save the figure, reading the planetary frequencies from `results`."""
    figdir = figure_directory(results, figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    for font in FONTS.glob("FiraSans-*.ttf"):
        font_manager.fontManager.addfont(font)
    table = pd.read_csv(results / "planet_frequencies.csv")
    with plt.style.context("default"), plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI)
        try:
            draw(fig, table)
            fig.savefig(figdir / "emergence_priors.png", dpi=DPI, facecolor="white")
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
    print(f"Saved emergence_priors.png in {figdir}.")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
