"""Draw the emergence rate in Hanson et al.’s shape, and Olson’s shape alongside it.

The essay shows the first figure in “Hanson et al.’s shape” and the second in “Olson’s shape”.
The curves use the functions in model/shapes.py that also produce emergence_shapes.csv.
analysis/emergence_figures.py draws Cook’s shape alongside both.

    python analysis/hanson_olson_shape_figures.py --out figs

Use Matplotlib 3.11.2 to reproduce the bundled Hanson PNG pixel for pixel. The pinned
Matplotlib 3.10.8 draws the same curves but positions some text and math symbols differently.
"""

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

if not TYPE_CHECKING and __spec__ is None:
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .common import shapes
from .paths import output_directory

DEFAULT_OUT = Path("reproduced/figures")
INK, GRAY, SPINE, GUIDE, BLUE = "#30363d", "#7a7f87", "#8a9096", "#c9c9c9", "#3a7ca0"
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"}
END = 15.0
XLABEL = "Time since the Big Bang (billion years)"
YLABEL = "Emergence rate relative to today, $h(t)$"
# Present cosmic age in Gyr, as rounded in each of the original figures
TODAY_HANSON, TODAY_OLSON = 13.8, 13.7908


def relative_rate(shape: str, time: np.ndarray, today: float) -> np.ndarray:
    return shapes.raw(time, shapes.BY_KEY[shape]) / shapes.raw(today, shapes.BY_KEY[shape])


def frame(ax: Axes, today: float, width: float) -> None:
    """Set the ticks, spines and horizontal range shared by both figures."""
    ax.set_xlim(0, END + 0.25)
    ax.set_xticks([0, 5, 10, today, END], ["0", "5", "10", "13.8", "15"])
    ax.set_yticks([0, 1], ["0", "1"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set(color=SPINE, linewidth=width)


def hanson(fig: Figure) -> None:
    today, start = TODAY_HANSON, shapes.BY_KEY["hanson"].start
    time = np.linspace(0, END, 2000)
    rate = relative_rate("hanson", time, today)
    ax = fig.add_axes((0.12, 0.18, 0.84, 0.73))
    frame(ax, today, 1.1)
    ax.set_ylim(0, rate[-1] * 1.03)
    for x, y in (([0, today], [1, 1]), ([today, today], [0, 1])):
        ax.plot(x, y, color=GUIDE, lw=1.2, dashes=(3, 4), zorder=1)
    ax.plot(time, rate, color=BLUE, lw=4.5, solid_capstyle="round", zorder=3, clip_on=False)
    ax.plot([today], [1], "o", color=BLUE, ms=10, zorder=4, clip_on=False)

    ax.tick_params(axis="both", labelsize=16, colors=INK, length=7, width=1.1, pad=8)
    ax.tick_params(axis="x", direction="inout", length=10)
    ax.set_ylabel(YLABEL, fontsize=17, color=INK, labelpad=26)
    below = ax.get_xaxis_transform()
    ax.text(0.5, -0.154, XLABEL, ha="center", fontsize=17, color=INK, transform=ax.transAxes)
    ax.text(today, -0.154, "Today", ha="center", fontsize=14, color=GRAY, transform=below)
    ax.plot([start, start], [0.029, 0.113], color=GUIDE, lw=1.2, zorder=1, transform=below)
    ax.text(
        start,
        0.1587943,
        "Earliest possible emergence",
        ha="center",
        fontsize=15,
        color=GRAY,
        transform=below,
    )
    # Center the formula and its smaller domain label together on the 2400 × 1400 canvas.
    width, height = ax.bbox.width, ax.bbox.height
    formula_y = 0.7384736
    ax.text(
        0.5 - 108 / width,
        formula_y,
        r"$h(t) = \left(\frac{t-5}{t_0-5}\right)^{5}$",
        ha="center",
        fontsize=25,
        color=INK,
        transform=ax.transAxes,
    )
    ax.text(
        0.5 + 262 / width,
        formula_y + 6.5 / height,
        rf"$(t \geq {start:g})$",
        ha="center",
        fontsize=17.5,
        color=INK,
        transform=ax.transAxes,
    )


def olson(fig: Figure) -> None:
    today = TODAY_OLSON
    time = np.linspace(0, END, 15001)
    ax = fig.add_axes((0.12, 0.18, 0.8404, 0.7307))
    frame(ax, today, 1.2)
    ax.set_ylim(0, 1.95)
    for x, y in (([0, today], [1, 1]), ([today, today], [0, 1])):
        ax.plot(x, y, color=GUIDE, lw=1.5, ls=(0, (2.4, 3.1)), zorder=1)
    (solid,) = ax.plot(
        time,
        relative_rate("olson", time, today),
        color=BLUE,
        lw=4.3,
        solid_capstyle="round",
        clip_on=False,
        zorder=3,
        label="Olson’s shape",
    )
    (dotted,) = ax.plot(
        time,
        relative_rate("hanson", time, today),
        color=GRAY,
        lw=3.4,
        ls=(0, (0.05, 2.0)),
        dash_capstyle="round",
        clip_on=False,
        zorder=2,
        label="Hanson et al.’s shape",
    )
    ax.plot([today], [1], "o", color=BLUE, ms=10.4, clip_on=False, zorder=4)

    ax.tick_params(axis="x", direction="inout", length=9.7, width=1.2, labelsize=17, pad=8.2, colors=INK)
    ax.tick_params(axis="y", direction="out", length=6.1, width=1.2, labelsize=17, pad=8, colors=INK)
    ax.set_xlabel(XLABEL, fontsize=17, color=INK, labelpad=13.5)
    ax.set_ylabel(YLABEL, fontsize=17, color=INK, labelpad=26)
    ax.text(today, -0.244, "Today", fontsize=14, color=GRAY, ha="center", va="top")
    ax.legend(
        handles=[solid, dotted],
        loc="upper left",
        bbox_to_anchor=(0.03, 0.98),
        frameon=False,
        fontsize=16,
        labelcolor=INK,
        handlelength=2.6,
        handletextpad=0.8,
        labelspacing=0.8,
    )


def render(figdir: Path) -> None:
    """Save both figures as PNGs."""
    figdir = output_directory(figdir, "*.png")
    figdir.mkdir(parents=True, exist_ok=True)
    for name, draw, style in (
        ("hanson_shape", hanson, {**STYLE, "text.hinting": "none"}),
        ("olson_and_hanson_shapes", olson, STYLE),
    ):
        with plt.style.context("default"), plt.rc_context(style):
            fig = plt.figure(figsize=(12, 7), dpi=200)
            try:
                draw(fig)
                fig.savefig(figdir / f"{name}.png", dpi=200, facecolor="white")
            finally:
                plt.close(fig)


def main() -> None:
    """Write both PNGs."""
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("--out", type=Path, default=DEFAULT_OUT, help="PNG output directory")
    args = cli.parse_args()
    try:
        render(args.out)
    except ValueError as error:
        cli.error(str(error))
    print(f"Saved hanson_shape.png and olson_and_hanson_shapes.png in {args.out}.")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
