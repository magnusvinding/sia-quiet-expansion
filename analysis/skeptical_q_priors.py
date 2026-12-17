"""Draw the three skeptical priors over the quiet fraction q.

Run python analysis/skeptical_q_priors.py to save the PNG and SVG in reproduced/figures/.
"""

import argparse
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.textpath import TextToPath
from matplotlib.ticker import NullLocator

if not TYPE_CHECKING and __spec__ is None:
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .common import Q_PRIORS
from .joint_bins import SKEPTICAL
from .paths import output_directory
from .quiet_fraction_priors import one_in

# Layout coordinates in typographic points, measured from the top left.
SIZE = (15.0, 7.2)
WIDTH, HEIGHT = SIZE[0] * 72, SIZE[1] * 72
INK, HEAD, NOTE = "#17191b", "#203746", "#5e6770"
BLUE = "#2d6d9f"
STYLE = {
    "font.family": "DejaVu Sans",
    "text.color": INK,
    "svg.fonttype": "path",
    "svg.hashsalt": "quiet-fraction-skeptical-priors",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#aab2b9",
    "xtick.color": "#42484e",
    "ytick.color": "#42484e",
    "xtick.labelsize": 15.5,
    "ytick.labelsize": 15.5,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 8.5,
    "ytick.major.pad": 12,
}
METADATA = {
    "Title": "Three skeptical priors over the quiet fraction q",
    "Description": (
        "Priors A, B and C assign 99%, 99.9% and 99.99% respectively to q = 0. "
        "Each spreads its remaining probability uniformly over positive q up to 100%. "
        "The prior probabilities of q ≥ 90% are 1 in 1,000, 1 in 10,000 and 1 in 100,000."
    ),
}


def table_rows() -> list[list[str]]:
    """For t > 0, the uniform component gives P(q ≥ t) = P(q > 0) (1 − t)."""
    masses = [Fraction(str(Q_PRIORS[key])) for key in SKEPTICAL]
    if any(p.numerator != 1 for p in masses):
        raise ValueError("The 1-in-N labels require integer reciprocals for P(q > 0).")
    rows = [
        ["0% (all grabby)"] + [f"{float(100 * (1 - p)):g}%" for p in masses],
        ["> 0%"] + [one_in(p.denominator) for p in masses],
    ]
    for k in range(1, 8):
        # A threshold of k nines leaves 1/10**k of the continuous mass.
        threshold = f"{100 - 100 / 10**k:.5f}".rstrip("0").rstrip(".")
        rows.append([f"≥ {threshold}%"] + [one_in(p.denominator * 10**k) for p in masses])
    return rows


def draw(fig: Figure) -> None:
    """Show the atom at zero in the table and only the positive-q densities on the plot."""

    def text(
        x: float,
        y: float,
        label: str,
        size: float = 17.5,
        color: str = INK,
        *,
        align: str = "center",
        weight: str = "normal",
    ) -> None:
        fig.text(
            x / WIDTH,
            1 - y / HEIGHT,
            label,
            fontsize=size,
            ha=align,
            va="center",
            color=color,
            fontweight=weight,
        )

    # Equally spaced heading centers, with values aligned to each heading's left edge.
    starts = [24.0]
    text(starts[0], 42.55, "Quiet fraction q", 17.5, HEAD, align="left")
    font = FontProperties(family="DejaVu Sans", size=16.75, weight="bold")
    measure = TextToPath()
    for i, (key, name) in enumerate(SKEPTICAL.items()):
        center = 248.4 + i * 210.6
        label = f"{key}: {name}"
        width, _, _ = measure.get_text_width_height_descent(label, font, ismath=False)
        starts.append(center - width / 2)
        text(center, 42.55, label, font.get_size_in_points(), HEAD, weight="bold")

    rows = table_rows()
    first, last = 68.73, 494.51
    step = (last - first) / len(rows)
    for j in range(len(rows) + 1):
        y = first + step * j
        fig.add_artist(
            Line2D(
                [18 / WIDTH, 781.2 / WIDTH],
                [1 - y / HEIGHT] * 2,
                transform=fig.transFigure,
                lw=0.8 if j <= 1 else 0.75,
                color="#ccd0d3" if j <= 1 else "#e7e9eb",
            )
        )
        if j < len(rows):
            for x, label in zip(starts, rows[j], strict=True):
                text(x, y + step / 2, label, align="left")

    x0, x1 = 870, WIDTH - 40
    y0, y1 = 90.65, 427.0
    ax = fig.add_axes((x0 / WIDTH, y0 / HEIGHT, (x1 - x0) / WIDTH, (y1 - y0) / HEIGHT))
    text((x0 + x1) / 2, 42.55, "Prior density for q > 0", 18, HEAD)
    text((x0 + x1) / 2, 68, "(log scale)", 15.5, NOTE)
    ax.set_xlim(0, 1)
    ax.set_yscale("log")
    ax.set_ylim(10**-4.6, 10**0.6)
    ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ticks = [1, 0.1, 0.01, 0.001, 0.0001]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("q", fontsize=17, labelpad=11)

    ax.axhline(0.1, color="#e8ecef", lw=0.75, zorder=-1)
    ax.axhline(1, color="#838d97", lw=1.6, dashes=(4, 3))
    ax.text(0.973, 1.42, "Uniform prior", ha="right", va="bottom", fontsize=15.5, color=NOTE)
    for key in SKEPTICAL:
        density = Q_PRIORS[key]
        ax.axhline(density, lw=2.8, color=BLUE)
        ax.plot(0, density, marker="o", ms=9, mfc="white", mec=BLUE, mew=2.2, clip_on=False, zorder=6)
        ax.text(0.973, 1.42 * density, f"Prior {key}", ha="right", va="bottom", fontsize=15.5, color=NOTE)


def render(figdir: Path) -> None:
    """Save both the essay PNG and the vector version."""
    figdir = output_directory(figdir, "skeptical_q_priors.*")
    figdir.mkdir(parents=True, exist_ok=True)
    with plt.style.context("default"), plt.rc_context(STYLE):
        fig = Figure(figsize=SIZE, dpi=220)
        draw(fig)
        fig.savefig(figdir / "skeptical_q_priors.png", dpi=220, metadata=METADATA)
        fig.savefig(figdir / "skeptical_q_priors.svg", metadata=METADATA | {"Date": None})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Draw the three skeptical priors over q.")
    cli.add_argument("--out", type=Path, default=Path("reproduced/figures"), help="PNG and SVG directory")
    try:
        render(cli.parse_args().out)
    except ValueError as error:
        cli.error(str(error))
