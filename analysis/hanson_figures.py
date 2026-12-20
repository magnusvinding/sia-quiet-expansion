"""Render the six Hanson joint posterior figures from the three result CSVs.

Each bar is a posterior percentage for a pair of bins. Positions are categorical,
including separate columns for q = 0 and the first positive interval when the
prior has a point mass. The axis limits and panel layouts follow the essay.
"""

from dataclasses import replace
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D

from .common import PRIORS
from .figure_style import style_axis
from .joint_bins import INTERVAL_LABELS, Q_LABELS, SKEPTICAL, panel_heights
from .joint_layout import Layout

Z_MAX = {"log10_mu": 60, "intrinsic": 25, "v": 20}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "mathtext.fontset": "dejavusans",
    "text.color": "#203746",
    "axes.labelcolor": "#203746",
    "axes.linewidth": 0.8,
    "xtick.color": "#596b79",
    "ytick.color": "#596b79",
    "savefig.facecolor": "white",
}


Panel = tuple[str, str, str]
LAYOUTS = {
    "log10_mu": Layout(
        4279, 4064, 190, 2048, 1945.125, (-64.5, 853.6), (-380.6, 396.6), 408.4, (-271, 852), (241, 817)
    ),
    "intrinsic": Layout(
        4560, 4203, 190, 2118, 1945.125, (-36.8, 807.7), (-360.8, 377), 381.7, (-286, 819), (250, 780)
    ),
    "v": Layout(
        3963, 3645, 180, 1837, 1718.1, (-61.3, 818.3), (-362.8, 379), 389.5, (-267, 817), (224, 792)
    ),
}


def _axes(ax: Axes3D, variable: str, uniform: bool) -> None:
    """Set the orthographic view, bin labels and common scale within each figure."""
    ax.view_init(elev=26, azim=-135)
    ax.set_proj_type("ortho")
    aspect = (1.72, 1.35, 1.25) if variable == "intrinsic" else (1.72, 1.18, 1.2)
    ax.set_box_aspect(aspect, zoom=0.95)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.963, 0.976, 0.985, 1.0))
        axis.line.set_color("#9bafbc")
        # mplot3d uses per-axis settings for grid lines and tick lengths.
        style_axis(axis, grid_color="#d6e0e7", width=0.8, outward=0.16)
    # Grid ticks stay at the bin centres. Panel.labels adds the lettering.
    xlabels = INTERVAL_LABELS if uniform else Q_LABELS
    n_y = 11 if variable == "log10_mu" else 10
    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_xlim(-0.55, len(xlabels) - 0.45)
    ax.set_yticks(np.arange(n_y))
    ax.set_ylim(-0.55, n_y - 0.45)
    ax.set_zlim(0, Z_MAX[variable])
    ax.set_zticks(np.arange(0, 61, 10) if variable == "log10_mu" else np.arange(5, Z_MAX[variable] + 1, 5))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_ticklabels([])
    ax.grid(True)


def _bars(ax: Axes3D, heights: np.ndarray, maximum: float) -> None:
    """Draw positive posterior percentages, leaving unresolved bins blank."""
    # Draw the farthest cells first. The default 3D order can hide short bars.
    y, x = np.indices(heights.shape)
    x, y = x.ravel(), y.ravel()
    azimuth = np.deg2rad(ax.azim)
    sx, sy = ax.get_box_aspect()[:2] / [np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim())]
    depth = -x * sx * np.cos(azimuth) - y * sy * np.sin(azimuth)
    colors = plt.get_cmap("viridis")(Normalize(0, maximum)(heights.ravel()))
    for layer, i in enumerate(np.argsort(-depth, kind="stable"), start=10):
        height = heights.flat[i]
        if height > 0:
            ax.bar3d(
                x[i] - 0.285,
                y[i] - 0.295,
                0,
                0.57,
                0.59,
                height,
                color=colors[i],
                shade=height > 1e-100,
                edgecolor="#47616e",
                linewidth=0.32,
                alpha=1,
                zsort="average",
                zorder=layer,
            )


def _draw(path: Path, table: pd.DataFrame, variable: str, panels: list[Panel]) -> None:
    """Render the requested priors in two columns, centring a lone third panel."""
    layout = LAYOUTS[variable]
    if len(panels) == 2:
        layout = replace(layout, height=2085)
    fig = layout.figure()
    try:
        for i, (prior, q_prior, title) in enumerate(panels):
            panel = layout.panel(fig, i, len(panels))
            heights = panel_heights(table, "hanson", variable, prior, q_prior, Z_MAX[variable])
            uniform = q_prior == "Uniform"
            if uniform:
                heights = heights[:, 1:]  # Hanson omits the empty atom column.
            ax = cast(Axes3D, fig.add_axes((0, 0, 1, 1), projection="3d", computed_zorder=False))
            _axes(ax, variable, uniform)
            _bars(ax, heights, Z_MAX[variable])
            panel.align(ax)
            panel.labels(title, variable, Z_MAX[variable], atom=not uniform, hanson=True)
        fig.savefig(path, dpi=layout.dpi)
    finally:
        plt.close(fig)


def render(out: Path, figdir: Path) -> None:
    """Draw all six charts using the CSVs in the selected results directory."""
    mu = pd.read_csv(out / "fixed_q_mu_joint.csv", float_precision="round_trip")
    intrinsic = pd.read_csv(out / "fixed_q_intrinsic_joint.csv", float_precision="round_trip")
    speed = pd.read_csv(out / "hanson_q_speed_joint.csv", float_precision="round_trip")

    with plt.style.context("default"), plt.rc_context(STYLE):
        for prior, suffix in zip(PRIORS, ("log_uniform", "soft_cutoff"), strict=True):
            panels = [(prior, q, f"{q}: {name}") for q, name in SKEPTICAL.items()]
            _draw(figdir / f"hanson_q_mu_{suffix}.png", mu, "log10_mu", panels)
            _draw(figdir / f"hanson_q_intrinsic_{suffix}.png", intrinsic, "intrinsic", panels)

        panels = [
            (prior, "Uniform", title)
            for prior, title in zip(PRIORS, ("Log-uniform μ₀", "Soft upper cutoff on μ₀"), strict=True)
        ]
        _draw(figdir / "hanson_q_intrinsic_uniform_q.png", intrinsic, "intrinsic", panels)

        panels = [
            (prior, q, f"{name} q + {label} μ₀")
            for prior, label in zip(PRIORS, ("log-uniform", "soft-cutoff"), strict=True)
            for q, name in (("Uniform", "Uniform"), ("B", "Very skeptical"))
        ]
        _draw(figdir / "hanson_q_speed.png", speed, "v", panels)
