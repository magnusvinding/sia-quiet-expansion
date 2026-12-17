"""Essay figures for the three emergence rates and the soft-cutoff prior on μ."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .common import PRIORS, prior_density
from .paths import output_directory


def emergence_shapes(fig: Figure, out: Path) -> None:
    rates = pd.read_csv(out / "emergence_shapes.csv")
    constants = pd.read_csv(out / "shape_constants.csv")
    today = float(constants.loc[constants["shape"] == "hanson", "today_Gyr"].item())
    ink, blue, gray = "#30363d", "#3a7ca0", "#7a7f87"
    ax = fig.add_axes((0.12, 0.18, 0.8415, 0.732))
    ax.set(xlim=(0, 15.27), ylim=(0, 1.95))
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set(color="#8a9096", linewidth=1.1)
    ax.set_xticks([0, 5, 10, today, 15], ["0", "5", "10", f"{today:.1f}", "15"])
    ax.set_yticks([0, 1])
    ax.tick_params(colors=ink, labelsize=17.25, width=1.2, length=5.8, pad=8)
    ax.tick_params(axis="x", direction="inout", length=8.6, pad=8.5)
    ax.set_ylabel("Emergence rate relative to today, $h(t)$", fontsize=16.9, color=ink, labelpad=25)
    ax.set_xlabel("Time since the Big Bang (billion years)", fontsize=17, color=ink, labelpad=14)
    ax.text(
        today,
        -0.14,
        "Today",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="center",
        fontsize=14,
        color=gray,
    )
    ax.plot([0, today, today], [1, 1, 0], color="#c9c9c9", lw=1.5, ls=(0, (2.7, 2.7)), zorder=0)
    # The grid samples the curves every 0.02 Gyr. Mark their exact common normalization separately.
    for shape, label, color in (
        ("cook", "Cook’s shape", blue),
        ("olson", "Olson’s shape", "#c9742f"),
        ("hanson", "Hanson et al.’s shape", gray),
    ):
        data = rates[(rates["shape"] == shape) & (rates.time_Gyr <= 15)].sort_values("time_Gyr")
        solid = shape == "cook"
        ax.plot(
            data.time_Gyr,
            data.emergence_rate_relative_to_today,
            label=label,
            color=color,
            lw=4.3 if solid else 3.15,
            ls="-" if solid else (0, (0.01, 2.24)),
            dash_capstyle="round",
            solid_capstyle="round",
            clip_on=False,
            zorder=3 if solid else 2,
        )
    ax.scatter([today], [1], color=blue, s=210, lw=0, zorder=4)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.05, 0.939),
        frameon=False,
        labelcolor=ink,
        borderaxespad=0,
        borderpad=0,
        handlelength=2.6,
        handletextpad=0.8,
        labelspacing=0.84,
        fontsize=16,
    )


def soft_cutoff_prior(fig: Figure, out: Path) -> None:
    bins = pd.read_csv(out / "emergence_prior_bins.csv")
    prior = PRIORS[1]
    bins = bins[bins.mu_prior == prior].set_index("log10_mu_lower").sort_index()
    title, ink, blue = "#203746", "#17191b", "#2d6d9f"

    def rule(y: float, color: str, width: float) -> None:
        fig.add_artist(Line2D([0.02, 0.49], [y, y], color=color, lw=width, transform=fig.transFigure))

    def power(k: int) -> str:
        return f"10$^{{{k}}}$"

    # Align the visible left edges of μ, 0 and 1 despite their different side bearings.
    interval_x = 0.0905
    fig.text(interval_x + 0.0004, 0.917, "μ", ha="left", va="center", fontsize=18, color=title)
    fig.text(0.2435, 0.917, "Prior probability", va="center", fontsize=18, color=title)
    rule(0.8675, "#ccd0d3", 0.8)
    # The first five tenfold intervals have the same probability to two decimal places.
    early = {f"{p:.2f}%" for p in bins.loc[list(range(-1, 4)), "prior_percent"]}
    if len(early) != 1:
        raise ValueError("The first five prior masses can no longer share a table row")
    rows = [(f"0.1–{power(4)}", f"{early.pop()} (per tenfold interval)")]
    for k in range(4, 10):
        rows.append((f"{power(k)}–{power(k + 1)}", f"{bins.at[k, 'prior_percent']:.2f}%"))
    step = (0.8675 - 0.046) / len(rows)
    for i, (interval, mass) in enumerate(rows):
        y = 0.8675 - (i + 0.5) * step
        x = interval_x + (0.0007 if i == 0 else 0)
        fig.text(x, y, interval, ha="left", va="center", fontsize=17.5, color=ink)
        fig.text(0.2435, y, mass, va="center", fontsize=17.5, color=ink)
        rule(y - step / 2, "#e7e9eb", 0.75)

    fig.text(0.7925, 0.917, "Prior density", ha="center", va="center", fontsize=18, color=title)
    ax = fig.add_axes((0.61, 0.175, 0.3645, 0.6855))
    ax.set(xlim=(-1, 10), ylim=(0, 13.5))
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#aab2b9")
    ax.tick_params(length=0, labelsize=15.5, pad=8.5, colors="#42484e")
    ax.set_xticks([-1, 1, 3, 5, 7, 10], ["0.1", "10", power(3), power(5), power(7), power(10)])
    ticks = np.arange(0, 13, 2.5)
    ax.set_yticks(ticks, [f"{t:g}%" for t in ticks])
    ax.set_xlabel("μ", fontsize=17, labelpad=16, color=ink)
    ax.set_ylabel(r"Probability per unit of $\log_{10}$ μ", fontsize=16.5, labelpad=14, color=ink)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e8ecef", linewidth=0.75)
    x = np.linspace(-1, 10, 1101)
    density = 100 * prior_density(x, prior)
    cutoff = float(100 * prior_density(7, prior))
    ax.fill_between(x, density, color=blue, alpha=0.14, linewidth=0)
    ax.plot(x, density, color=blue, lw=2.8)
    ax.vlines(7, 0, cutoff, color="#838d97", lw=1.1, ls=(0, (4, 4)))
    ax.scatter([7], [cutoff], s=40, lw=0, color=blue, zorder=3)
    ax.annotate(
        "Soft cutoff", (7, cutoff), xytext=(10, 9), textcoords="offset points", fontsize=15.5, color="#5e6770"
    )


def render(out: Path, figdir: Path) -> None:
    for name, draw, size, dpi in (
        ("emergence_shapes", emergence_shapes, (12, 7), 200),
        ("soft_cutoff_prior", soft_cutoff_prior, (15.2, 7.2), 220),
    ):
        figdir = output_directory(figdir, f"{name}.*")
        figdir.mkdir(parents=True, exist_ok=True)
        with plt.style.context("default"), plt.rc_context({"svg.hashsalt": name, "path.simplify": False}):
            fig = plt.figure(figsize=size, dpi=dpi)
            try:
                draw(fig, out)
                fig.savefig(figdir / f"{name}.png")
                fig.savefig(figdir / f"{name}.svg", metadata={"Date": None})
            finally:
                plt.close(fig)
