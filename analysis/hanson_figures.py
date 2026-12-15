"""Render the six Hanson joint posterior figures from the three result CSVs.

Each bar is a posterior percentage for a pair of bins. Positions are categorical,
including separate columns for q = 0 and the first positive interval when the
prior has a point mass. The axis limits and panel layouts follow the essay.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import ScaledTranslation
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.axis3d import Axis

from .common import PRIORS
from .figure_style import style_axis
from .joint_bins import INTERVAL_LABELS, Q_LABELS, SKEPTICAL, Y_EDGES, panel_heights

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


Panel = tuple[str, str, str, tuple[float, float, float, float], tuple[float, float]]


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
    ax.tick_params(axis="x", labelsize=10.7, pad=4)
    ax.tick_params(axis="y", labelsize=11, pad=4)
    ax.tick_params(axis="z", labelsize=12, pad=6)
    xlabels = INTERVAL_LABELS if uniform else Q_LABELS
    ax.set_xticks(np.arange(len(xlabels)), xlabels)
    ax.set_xlim(-0.55, len(xlabels) - 0.45)
    ax.set_xlabel(
        "Quiet fraction, q (interval lower bound)", fontsize=15 if variable == "v" else 14.5, labelpad=25
    )
    if variable == "log10_mu":
        ylabels = ["1", "10"] + [rf"$10^{{{k}}}$" for k in range(2, 11)]
        ax.set_ylabel(r"$\mu$ (interval upper bound)", fontsize=14.5, labelpad=22)
    elif variable == "intrinsic":
        ylabels = INTERVAL_LABELS
        ax.set_ylabel("Non-expansion probability, 1 − p\n(interval lower bound)", fontsize=14.5, labelpad=31)
        ax.zaxis.set_rotate_label(False)
    else:
        ylabels = [f"{lo:g}" for lo in Y_EDGES["v"][:-1]]
        ax.set_ylabel("Expansion speed, v\n(interval lower bound)", fontsize=15, labelpad=24)
    ax.set_yticks(np.arange(len(ylabels)), ylabels)
    ax.set_ylim(-0.55, len(ylabels) - 0.45)
    ax.set_zlim(0, Z_MAX[variable])
    ax.set_zticks(np.arange(0, 61, 10) if variable == "log10_mu" else np.arange(5, Z_MAX[variable] + 1, 5))
    ax.zaxis.set_major_formatter(FuncFormatter(lambda z, _: f"{z:g}%"))
    ax.set_zlabel("Posterior probability", fontsize=17, labelpad=18, rotation=90)
    ax.grid(True)


def _bars(ax: Axes3D, heights: np.ndarray, maximum: float) -> None:
    """Draw the posterior percentages against the common scale for this variable."""
    missing_y, missing_x = np.nonzero(np.isnan(heights))
    if len(missing_x):
        ax.scatter(
            missing_x,
            missing_y,
            0,
            marker="x",
            s=48,
            linewidths=1.7,
            color="#485f70",
            depthshade=False,
            zorder=4,
        )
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


def _projected_axis(axis: Axis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the axis line, unit tangent and outward normal in display coordinates."""
    line = axis.line.get_transform().transform(axis.line.get_xydata())
    direction = line[-1] - line[0]
    direction /= np.linalg.norm(direction)
    normal = np.array([direction[1], -direction[0]])
    if normal[1] > 0:
        normal *= -1
    return line, direction, normal


def _q_labels(ax: Axes3D) -> list[Text]:
    """Place static labels after the 3D projection has established tick positions."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    line, _, normal = _projected_axis(ax.xaxis)
    labels = []
    for tick in ax.xaxis.get_major_ticks():
        source = tick.label1
        source.set_visible(False)
        transform = ax.transData + ScaledTranslation(4 / 72, 0, fig.dpi_scale_trans)
        label = ax.text2D(
            *source.get_position(),
            source.get_text(),
            transform=transform,
            ha="left",
            va=source.get_verticalalignment(),
            fontproperties=source.get_fontproperties(),
            color=source.get_color(),
            clip_on=False,
        )
        # Close 30% of each label's gap to the sloping q axis.
        corners = label.get_window_extent(renderer).corners()
        gap = np.min((corners - line[0]) @ normal)
        if gap > 0:
            dx, dy = -0.30 * gap * normal / fig.dpi
            label.set_transform(transform + ScaledTranslation(dx, dy, fig.dpi_scale_trans))
        labels.append(label)
    return labels


def _label_axes(ax: Axes3D, q_labels: list[Text]) -> None:
    """Right-align the second axis ticks and place captions beyond the labels."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    for axis in (ax.xaxis, ax.yaxis):
        line, direction, normal = _projected_axis(axis)
        labels = q_labels
        if axis is ax.yaxis:
            labels = []
            for tick in axis.get_major_ticks():
                label = tick.label1
                mark = tick.tick1line
                xy = mark.get_transform().transform(mark.get_xydata()).mean(axis=0)
                pos = ax.transAxes.inverted().transform(xy + np.array([-2.0, -11.0]) * fig.dpi / 72)
                label.set_visible(False)
                label = ax.text2D(
                    *pos,
                    label.get_text(),
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontproperties=label.get_fontproperties(),
                    color=label.get_color(),
                    clip_on=False,
                )
                labels.append(label)

        axis.label.set_visible(False)
        corners = np.concatenate([label.get_window_extent(renderer).corners() for label in labels])
        caption = ax.text2D(
            0.5,
            0.5,
            axis.label.get_text(),
            transform=ax.transAxes,
            ha="center",
            va="center",
            multialignment="center",
            fontsize=axis.label.get_fontsize(),
            color="#203746",
            rotation_mode="anchor",
            clip_on=False,
        )
        half_height = caption.get_window_extent(renderer).height / 2
        midpoint = line.mean(axis=0)
        gap = np.max((corners - midpoint) @ normal) + 7 * fig.dpi / 72 + half_height
        angle = np.degrees(np.arctan2(direction[1], direction[0]))
        caption.set_rotation((angle + 90) % 180 - 90)
        caption.set_position(ax.transAxes.inverted().transform(midpoint + normal * gap))


def _draw(
    path: Path, table: pd.DataFrame, variable: str, panels: list[Panel], figsize: tuple[float, float]
) -> None:
    """Render one set of Hanson panels, positioning the final labels after projection."""
    fig = plt.figure(figsize=figsize, facecolor="white", dpi=100)
    try:
        axes: list[Axes3D] = []
        for prior, q_prior, title, position, heading in panels:
            heights = panel_heights(table, "hanson", variable, prior, q_prior, Z_MAX[variable])
            if q_prior == "Uniform":
                heights = heights[:, 1:]  # Hanson omits the empty atom column.
            ax = fig.add_axes(position, projection="3d", computed_zorder=False)
            axes.append(ax)
            _axes(ax, variable, q_prior == "Uniform")
            _bars(ax, heights, Z_MAX[variable])
            fig.text(*heading, title, ha="center", va="top", fontsize=25 if variable == "v" else 26)

        fig.canvas.draw()
        all_q_labels = []
        for ax in axes:
            q_labels = _q_labels(ax)
            all_q_labels.extend(q_labels)
            if variable != "log10_mu":
                _label_axes(ax, q_labels)
        if variable == "log10_mu":
            artists = [axis.label for ax in axes for axis in (ax.xaxis, ax.yaxis, ax.zaxis)]
            fig.text(
                0.5,
                0.025,
                "× marks a bin whose probability could not be estimated reliably.",
                ha="center",
                va="top",
                fontsize=19,
                color="#334d5e",
            )
            fig.savefig(
                path,
                dpi=190,
                bbox_inches="tight",
                pad_inches=0.12,
                bbox_extra_artists=artists + all_q_labels + list(fig.texts),
            )
        elif variable == "v":
            fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.18)
        else:
            fig.savefig(path, dpi=190)
    finally:
        plt.close(fig)


def render(out: Path, figdir: Path) -> None:
    """Draw all six charts using the CSVs in the selected results directory."""
    mu = pd.read_csv(out / "fixed_q_mu_joint.csv", float_precision="round_trip")
    intrinsic = pd.read_csv(out / "fixed_q_intrinsic_joint.csv", float_precision="round_trip")
    speed = pd.read_csv(out / "hanson_q_speed_joint.csv", float_precision="round_trip")

    with plt.style.context("default"), plt.rc_context(STYLE):
        # The three skeptical priors share the same two-over-one panel layout.
        positions = [
            (0.006, 0.515, 0.487, 0.455),
            (0.507, 0.515, 0.487, 0.455),
            (0.2565, 0.035, 0.487, 0.455),
        ]
        headings = [(0.25, 0.985), (0.75, 0.985), (0.5, 0.505)]
        for prior, suffix in zip(PRIORS, ("log_uniform", "soft_cutoff"), strict=True):
            panels = [
                (prior, q, f"{q}: {name}", pos, head)
                for (q, name), pos, head in zip(SKEPTICAL.items(), positions, headings, strict=True)
            ]
            _draw(figdir / f"hanson_q_mu_{suffix}.png", mu, "log10_mu", panels, (24, 22.5))
            _draw(figdir / f"hanson_q_intrinsic_{suffix}.png", intrinsic, "intrinsic", panels, (24, 22.5))

        panels = [
            (prior, "Uniform", title, (left, 0.03, 0.487, 0.91), (left + 0.2435, 0.97))
            for prior, title, left in zip(
                PRIORS, ("Log-uniform μ₀", "Soft upper cutoff on μ₀"), (0.006, 0.507), strict=True
            )
        ]
        _draw(figdir / "hanson_q_intrinsic_uniform_q.png", intrinsic, "intrinsic", panels, (24, 11.25))

        panels = []
        for prior, label, bottom, top in zip(
            PRIORS, ("log-uniform", "soft-cutoff"), (0.525, 0.065), (0.9528, 0.4928), strict=True
        ):
            for q, name, left, center in [
                ("Uniform", "Uniform", 0.006, 0.25),
                ("B", "Very skeptical", 0.507, 0.75),
            ]:
                panels.append(
                    (prior, q, f"{name} q + {label} μ₀", (left, bottom, 0.487, 0.415), (center, top))
                )
        _draw(figdir / "hanson_q_speed.png", speed, "v", panels, (24, 23))
