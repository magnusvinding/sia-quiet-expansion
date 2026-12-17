"""Draw figures from the regenerated tables. Plot inputs are available as CSV."""

from pathlib import Path

import pandas as pd

from .common import MAIN, PRIORS
from .paths import figure_directory


def render(out: Path, figdir: Path | None = None) -> None:
    """Render the replay figures from a validated result directory."""
    import matplotlib

    matplotlib.use("Agg")
    from . import (
        emergence_figures,
        emergence_prior_figure,
        essay_figures,
        hanson_figures,
        hanson_olson_shape_figures,
        matched_weight_figure,
        olson_cook_figures,
        quiet_fraction_priors,
        skeptical_q_priors,
    )

    figdir = figure_directory(out, figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    hanson_figures.render(out, figdir)
    olson_cook_figures.render(out, figdir)
    essay_figures.render(out, figdir)
    decision_dates(out, figdir)
    skeptical_q_priors.render(figdir)
    quiet_fraction_priors.render(figdir)
    emergence_figures.render(out, figdir)
    hanson_olson_shape_figures.render(figdir)
    matched_weight_figure.render(out, figdir)
    emergence_prior_figure.render(out, figdir)


def decision_dates(out: Path, figdir: Path) -> None:
    """Draw the decision-date comparison without changing the caller’s plot settings."""
    import matplotlib.pyplot as plt
    from matplotlib.layout_engine import ConstrainedLayoutEngine
    from matplotlib.textpath import TextToPath
    from matplotlib.ticker import PercentFormatter
    from matplotlib.transforms import offset_copy

    colors = ("#2869a6", "#c35a22", "#387958")
    names = ("Hanson et al.", "Olson", "Cook")
    dates = pd.read_csv(out / "decision_dates_dense.csv")
    today = dates.date_Gyr.max()
    years = range(5, 14)
    date_label = f"{today:.2f}"
    titles = ("Log-uniform prior over μ₀", "Soft-cutoff prior over μ₀")
    settings = {
        "font.family": "DejaVu Sans",
        "font.size": 11.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.95,
        "axes.edgecolor": "#20272d",
        "xtick.color": "#20272d",
        "ytick.color": "#20272d",
        "axes.labelcolor": "#171d25",
        "text.color": "#11171d",
        "axes.titlesize": 13.6,
        "axes.labelsize": 11.5,
        "path.simplify": False,
    }
    with plt.rc_context(settings):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.12), sharex=True, sharey=True, layout="constrained")
        try:
            layout = fig.get_layout_engine()
            if isinstance(layout, ConstrainedLayoutEngine):
                layout.set(w_pad=0.09, h_pad=0.08, wspace=0.052)
            for ax, prior, title in zip(axes, PRIORS, titles, strict=True):
                for shape, name, color in zip(MAIN, names, colors, strict=True):
                    d = dates[(dates["shape"] == shape) & (dates.mu0_prior == prior)].sort_values("date_Gyr")
                    if len(d) != 199 or d.date_Gyr.nunique() != 199:
                        raise ValueError(f"Expected 199 decision dates for {shape} and {prior}")
                    ax.plot(
                        d.date_Gyr,
                        d.posterior_percent,
                        label=name,
                        color=color,
                        linewidth=2.15,
                        solid_capstyle="round",
                        solid_joinstyle="round",
                    )
                ax.set_title(title, pad=9)
                ax.set_ylim(0, 53)
                # The axis starts at 5 Gyr. The first estimate stays at 5.1 Gyr.
                ax.set_xlim(5, today)
                ax.set_xticks([*years, today], [str(year) for year in years] + [date_label])
                ticks = range(0, 51, 10)
                ax.set_yticks(ticks)
                ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
                ax.set_xlabel("Cosmic age (Gyr)", labelpad=7)
                ax.tick_params(direction="out", length=3.4, pad=4, width=0.9)
                # Center the integer part of the last label on its tick, just like 10 through 13.
                label = ax.get_xticklabels()[-1]
                suffix = date_label[date_label.index(".") :]
                width, _, _ = TextToPath().get_text_width_height_descent(
                    suffix, label.get_fontproperties(), ismath=False
                )
                label.set_transform(offset_copy(label.get_transform(), fig, x=width / 2, units="points"))
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="#dfe3e6", linewidth=0.75)
                # A uniform prior over q gives 10% probability to q ≥ 90%.
                baseline = ax.get_ygridlines()[ticks.index(10)]
                baseline.set(color="#94a1ac", linestyle=(0, (4, 3)), linewidth=0.9)
                ax.text(
                    0.98,
                    11.3,
                    "Prior probability",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="bottom",
                    fontsize=10.6,
                    color="#52616d",
                )
            axes[1].tick_params(axis="y", labelleft=True)
            axes[0].set_ylabel("Probability that q ≥ 90%", labelpad=8)
            # Match the order of the rising curves from left to right.
            hanson, olson, cook = axes[0].lines
            axes[0].legend(
                handles=[cook, hanson, olson],
                loc="center",
                bbox_to_anchor=(0.5, 5),
                bbox_transform=axes[0].get_yaxis_transform(),
                ncols=3,
                frameon=False,
                handlelength=1.9,
                handletextpad=0.5,
                columnspacing=1.7,
            )
            fig.savefig(figdir / "decision_dates.png", dpi=320, facecolor="white")
        finally:
            plt.close(fig)
