"""Draw figures from the regenerated tables. Plot inputs are available as CSV."""

from pathlib import Path

import pandas as pd

from .common import MAIN, PRIORS
from .paths import figure_directory


def render(out: Path, figdir: Path | None = None) -> None:
    """Render the replay figures from a validated result directory."""
    import matplotlib

    matplotlib.use("Agg")
    from . import emergence_figures, essay_figures, hanson_figures, olson_cook_figures, quiet_fraction_priors

    figdir = figure_directory(out, figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    hanson_figures.render(out, figdir)
    olson_cook_figures.render(out, figdir)
    essay_figures.render(out, figdir)
    decision_dates(out, figdir)
    quiet_fraction_priors.render(figdir)
    emergence_figures.render(out, figdir)


def decision_dates(out: Path, figdir: Path) -> None:
    """Draw the decision-date comparison without changing the caller’s plot settings."""
    import matplotlib.pyplot as plt
    from matplotlib.layout_engine import ConstrainedLayoutEngine
    from matplotlib.ticker import PercentFormatter

    colors = ("#2869a6", "#c35a22", "#387958")
    names = ("Hanson et al.", "Olson", "Cook")
    dates = pd.read_csv(out / "decision_dates_dense.csv")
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
                ax.set_xlim(5.1 - 0.11, 13.98)
                ax.set_xticks(
                    [5.1, 6, 8, 10, 12, dates.date_Gyr.max()], ["5.1", "6", "8", "10", "12", "13.79"]
                )
                ax.set_yticks(range(0, 51, 10))
                ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
                ax.set_xlabel("Cosmic age (Gyr)", labelpad=7)
                ax.tick_params(direction="out", length=3.4, pad=4, width=0.9)
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="#dfe3e6", linewidth=0.75)
            axes[0].set_ylabel("Probability that q ≥ 90%", labelpad=8)
            axes[1].legend(
                loc="lower right",
                frameon=True,
                framealpha=1,
                facecolor="white",
                edgecolor="none",
                borderaxespad=0.7,
                handlelength=2.3,
                handletextpad=0.7,
                labelspacing=0.55,
                fontsize=11.2,
            )
            fig.savefig(figdir / "decision_dates.png", dpi=320, facecolor="white")
        finally:
            plt.close(fig)
