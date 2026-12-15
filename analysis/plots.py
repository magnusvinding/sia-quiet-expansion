"""Draw figures from the regenerated tables. Plot inputs are available as CSV."""

from pathlib import Path

import pandas as pd

from .common import MAIN, PRIORS
from .paths import figure_directory


def render(out: Path, figdir: Path | None = None) -> None:
    """Render the 19 replay figures from a validated result directory."""
    import matplotlib

    matplotlib.use("Agg")
    from . import essay_figures, hanson_figures, olson_cook_figures

    figdir = figure_directory(out, figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    hanson_figures.render(out, figdir)
    olson_cook_figures.render(out, figdir)
    essay_figures.render(out, figdir)
    decision_dates(out, figdir)


def decision_dates(out: Path, figdir: Path) -> None:
    """Draw the decision-date comparison without changing the caller’s plot settings."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    colors = ("#2869a6", "#c35a22", "#387958")
    names = ("Hanson et al.", "Olson", "Cook")
    dates = pd.read_csv(out / "decision_dates.csv")
    settings = {"axes.spines.top": False, "axes.spines.right": False, "font.size": 10}
    with plt.rc_context(settings):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharex=True, sharey=True, layout="constrained")
        try:
            fig.suptitle("Quiet expansion given empty skies and an independent launch")
            for ax, prior in zip(axes, PRIORS, strict=True):
                for shape, name, color in zip(MAIN, names, colors, strict=True):
                    d = dates[(dates["shape"] == shape) & (dates.mu0_prior == prior)].sort_values("date_Gyr")
                    ax.plot(d.date_Gyr, d.posterior_percent, "o-", label=name, color=color, markersize=4)
                ax.set(
                    title=prior,
                    xlabel="Cosmic age (Gyr)",
                    ylim=(0, 54),
                    xticks=[5.5, 6, 8, 10, 13.79],
                    xticklabels=["5.5", "6", "8", "10", "13.79"],
                )
                ax.yaxis.set_major_formatter(PercentFormatter(100))
                ax.grid(axis="y", alpha=0.2)
            axes[0].set_ylabel("Probability that q ≥ 90%")
            axes[1].legend(loc="lower right", frameon=False)
            fig.savefig(figdir / "decision_dates.png", dpi=160)
        finally:
            plt.close(fig)
