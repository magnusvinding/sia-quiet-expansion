"""Tail probabilities and densities for uniform and linearly declining priors on q."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .paths import output_directory

# Coordinates in the 220 dpi PNG, measured from the top left.
WIDTH, HEIGHT = 3344, 1584
TITLE, TEXT, CURVE, GRAY = "#203746", "#17191b", "#2d6d9f", "#5e6770"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.weight": "regular",
    "svg.fonttype": "path",
    "svg.hashsalt": "prior-q-declining-1",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": "#aab2b9",
    "xtick.color": "#42484e",
    "ytick.color": "#42484e",
    "axes.linewidth": 0.8,
    "lines.solid_capstyle": "butt",
    "lines.dash_capstyle": "butt",
    "figure.dpi": 220,
}
METADATA = {
    "Title": "Uniform and declining priors over the quiet fraction q",
    "Description": (
        "The uniform prior has density 1 and the declining prior has density 2(1 − q) over [0,1]. "
        "For each additional nine, the uniform prior probability drops tenfold and the declining "
        "prior probability drops a hundredfold."
    ),
}


def one_in(n: int) -> str:
    for unit, name in [(10**12, "trillion"), (10**9, "billion"), (10**6, "million")]:
        if n >= unit and n % unit == 0:
            return f"1 in {n // unit:,} {name}"
    return f"1 in {n:,}"


def draw(fig: Figure) -> None:
    def rule(y: float, color: str, width: float) -> None:
        fig.add_artist(
            Line2D(
                [67 / WIDTH, 1638 / WIDTH],
                [1 - y / HEIGHT] * 2,
                color=color,
                lw=width,
                transform=fig.transFigure,
            )
        )

    def row(y: float, labels: tuple[str, str, str], size: float, color: str, *, first_x: int = 121) -> None:
        for x, label in zip((first_x, 560, 1149), labels, strict=True):
            fig.text(
                x / WIDTH,
                1 - y / HEIGHT,
                label,
                fontsize=size,
                ha="left",
                va="center",
                color=color,
            )

    # The q glyph has a narrower left bearing than ≥. Align their visible edges.
    row(130, ("q", "Uniform prior", "Declining prior"), 18, TITLE, first_x=123)
    rule(210, "#ccd0d3", 0.8)
    # Above 1 - 1/n the tail areas are 1/n and 1/n² respectively.
    denominators = (2, 10, 100, 1000, 10000, 100000, 1000000)
    for i, n in enumerate(denominators):
        threshold = f"{100 * (1 - 1 / n):.4f}".rstrip("0").rstrip(".")
        y = 210 + (i + 0.5) * (1511 - 210) / len(denominators)
        row(y, (f"≥ {threshold}%", one_in(n), one_in(n**2)), 17.5, TEXT)
        rule(210 + (i + 1) * (1511 - 210) / len(denominators), "#e7e9eb", 0.75)

    fig.text(
        2649.5 / WIDTH, 1 - 130 / HEIGHT, "Prior density", fontsize=18, ha="center", va="center", color=TITLE
    )
    ax = fig.add_axes((2040 / WIDTH, 1 - 1307 / HEIGHT, 1219 / WIDTH, 1086 / HEIGHT))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 2.16)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", length=0, labelsize=15.5, pad=8.5)
    ax.set_xticks(np.arange(6) / 5, ["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_yticks([0, 0.5, 1, 1.5, 2], ["0", "0.5", "1", "1.5", "2"])
    ax.set_ylabel("Probability per unit of q", fontsize=16.5, labelpad=13)
    ax.yaxis.set_label_coords((1791 - 2040) / 1219, 0.5)
    ax.set_xlabel("q", fontsize=17, labelpad=18)
    ax.xaxis.set_label_coords(0.5, -0.106)
    for y in (0.5, 1.5, 2):
        ax.axhline(y, color="#e8ecef", linewidth=0.75, zorder=0.5)
    ax.fill_between([0, 1], [2, 0], color=CURVE, alpha=0.14, linewidth=0, zorder=1)
    ax.plot([0, 1], [1, 1], color="#838d97", lw=1.6, linestyle=(0, (4, 3)), zorder=2)
    ax.plot([0, 1], [2, 0], color=CURVE, lw=2.8, zorder=4)
    ax.text(0.957, 1.07, "Uniform prior", ha="right", va="bottom", fontsize=15.5, color=GRAY)
    ax.text(0.35, 1.78, "Declining prior", ha="center", va="center", fontsize=15.5, color=GRAY)
    ax.text(0.35, 1.60, "2(1 − q)", ha="center", va="center", fontsize=15.5, color=GRAY)


def render(figdir: Path) -> None:
    """Save both the essay PNG and the vector version."""
    figdir = output_directory(figdir, "quiet_fraction_priors.*")
    figdir.mkdir(parents=True, exist_ok=True)
    with plt.style.context("default"), plt.rc_context(STYLE):
        fig = plt.figure(figsize=(15.2, 7.2))
        try:
            draw(fig)
            fig.savefig(figdir / "quiet_fraction_priors.png", dpi=220, metadata=METADATA)
            fig.savefig(figdir / "quiet_fraction_priors.svg", metadata=METADATA | {"Date": None})
        finally:
            plt.close(fig)
