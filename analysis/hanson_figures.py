"""Render the six Hanson joint posterior figures from the three result CSVs.

Each bar is a posterior percentage for a pair of bins. Positions are categorical,
including separate columns for q = 0 and the first positive interval when the
prior has a point mass. The axis limits and panel layouts follow the essay.
"""
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import ScaledTranslation
import numpy as np
import pandas as pd

from common import PRIORS, Q_EDGES


SKEPTICAL = {"A": "Skeptical", "B": "Very skeptical", "C": "Extremely skeptical"}
Y_EDGES = {"log10_mu": np.arange(-1, 11), "intrinsic": Q_EDGES, "v": np.arange(11) / 10}
Z_MAX = {"log10_mu": 60, "intrinsic": 25, "v": 20}
INTERVAL_LABELS = [f"{100 * lo:.7g}%" for lo in Q_EDGES[:-1]]
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 12, "mathtext.fontset": "dejavusans",
    "text.color": "#203746", "axes.labelcolor": "#203746", "axes.linewidth": .8,
    "xtick.color": "#596b79", "ytick.color": "#596b79", "savefig.facecolor": "white",
}


def _heights(table, variable, prior, q_prior):
    """Match both edges of each bin so CSV row order cannot alter the figure."""
    rows = table.loc[(table.mu0_prior == prior) & (table.q_prior == q_prior)]
    y = Y_EDGES[variable]
    q_bins = [(True, 0., 0.)] + [(False, lo, hi) for lo, hi in zip(Q_EDGES, Q_EDGES[1:])]
    keys = [variable + "_lower", variable + "_upper", "q_atom", "q_lower", "q_upper"]
    expected = pd.MultiIndex.from_tuples(
        [(lo, hi, *q) for lo, hi in zip(y, y[1:]) for q in q_bins], names=keys)
    values = rows.set_index(keys, verify_integrity=True).posterior_percent
    panel = f"Hanson {variable}, {prior}, q prior {q_prior}"
    if len(values) != len(expected) or not expected.isin(values.index).all():
        raise ValueError(f"{panel}: missing or unexpected bins")
    heights = values.loc[expected].to_numpy(dtype=float).reshape(len(y) - 1, len(q_bins))
    if (not np.isfinite(heights).all() or heights.min() < 0
            or not np.isclose(heights.sum(), 100, rtol=0, atol=1e-8)):
        raise ValueError(f"{panel}: expected nonnegative percentages summing to 100")
    if heights.max() > Z_MAX[variable]:
        raise ValueError(f"{panel}: a bar exceeds the essay's vertical scale")
    if q_prior == "Uniform":
        if np.any(heights[:, 0] != 0):
            raise ValueError(f"{panel}: uniform q cannot have an atom at zero")
        return heights[:, 1:]
    return heights


def _axes(ax, variable, uniform):
    """Set the orthographic view, bin labels and common scale within each figure."""
    ax.view_init(elev=26, azim=-135)
    ax.set_proj_type("ortho")
    aspect = (1.72, 1.35, 1.25) if variable == "intrinsic" else (1.72, 1.18, 1.2)
    ax.set_box_aspect(aspect, zoom=.95)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((.963, .976, .985, 1.))
        axis.line.set_color("#9bafbc")
        # mplot3d uses per-axis settings for grid lines and tick lengths.
        axis._axinfo["grid"].update(color="#d6e0e7", linewidth=.8, linestyle="-")
        axis._axinfo["tick"].update(inward_factor=0, outward_factor=.16)
    ax.tick_params(axis="x", labelsize=10.7, pad=4)
    ax.tick_params(axis="y", labelsize=11, pad=4)
    ax.tick_params(axis="z", labelsize=12, pad=6)
    xlabels = INTERVAL_LABELS if uniform else ["0 (atom)", "0+", *INTERVAL_LABELS[1:]]
    ax.set_xticks(np.arange(len(xlabels)), xlabels)
    ax.set_xlim(-.55, len(xlabels) - .45)
    ax.set_xlabel("Quiet fraction, q (interval lower bound)",
                  fontsize=15 if variable == "v" else 14.5, labelpad=25)
    if variable == "log10_mu":
        ylabels = ["1", "10"] + [rf"$10^{{{k}}}$" for k in range(2, 11)]
        ax.set_ylabel(r"$\mu$ (interval upper bound)", fontsize=14.5, labelpad=22)
    elif variable == "intrinsic":
        ylabels = INTERVAL_LABELS
        ax.set_ylabel("Non-expansion probability, 1 − p\n(interval lower bound)",
                      fontsize=14.5, labelpad=31)
        ax.zaxis.set_rotate_label(False)
    else:
        ylabels = [f"{lo:g}" for lo in Y_EDGES["v"][:-1]]
        ax.set_ylabel("Expansion speed, v\n(interval lower bound)", fontsize=15, labelpad=24)
    ax.set_yticks(np.arange(len(ylabels)), ylabels)
    ax.set_ylim(-.55, len(ylabels) - .45)
    ax.set_zlim(0, Z_MAX[variable])
    ax.set_zticks(np.arange(0, 61, 10) if variable == "log10_mu"
                  else np.arange(5, Z_MAX[variable] + 1, 5))
    ax.zaxis.set_major_formatter(FuncFormatter(lambda z, _: f"{z:g}%"))
    ax.set_zlabel("Posterior probability", fontsize=17, labelpad=18, rotation=90)
    ax.grid(True)


def _bars(ax, heights, maximum):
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
            ax.bar3d(x[i] - .285, y[i] - .295, 0, .57, .59, height,
                     color=colors[i], shade=height > 1e-100, edgecolor="#47616e",
                     linewidth=.32, alpha=1, zsort="average", zorder=layer)


def _anchor_q_ticks(ax):
    """Keep long q labels left-aligned beside their own ticks on every draw."""
    offsets = {}
    get_ticks = ax.xaxis.get_major_ticks

    def positioned_ticks(numticks=None):
        # mplot3d resets the transforms whenever ticks are requested.
        ticks = get_ticks(numticks)
        for i, tick in enumerate(ticks):
            tick.label1.set_horizontalalignment("left")
            dx, dy = offsets.get(i, (4., 0.))
            tick.label1.set_transform(ax.transData + ScaledTranslation(
                dx / 72, dy / 72, ax.figure.dpi_scale_trans))
        return ticks

    ax.xaxis.get_major_ticks = positioned_ticks
    return offsets


def _projected_axis(axis):
    """Return the axis line, unit tangent and outward normal in display coordinates."""
    line = axis.line.get_transform().transform(axis.line.get_xydata())
    direction = line[-1] - line[0]
    direction /= np.linalg.norm(direction)
    normal = np.array([direction[1], -direction[0]])
    if normal[1] > 0:
        normal *= -1
    return line, direction, normal


def _adjust_q_ticks(ax, offsets):
    """Close 30% of each label's gap to the sloping q axis."""
    renderer = ax.figure.canvas.get_renderer()
    line, _, normal = _projected_axis(ax.xaxis)
    for i, tick in enumerate(ax.xaxis.get_major_ticks()):
        corners = tick.label1.get_window_extent(renderer).corners()
        gap = np.min((corners - line[0]) @ normal)
        if gap > 0:
            dx, dy = -.30 * gap * normal * 72 / ax.figure.dpi
            offsets[i] = (4 + dx, dy)


def _label_axes(ax):
    """Right-align the second axis ticks and place captions beyond the labels."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    for axis in (ax.xaxis, ax.yaxis):
        line, direction, normal = _projected_axis(axis)
        labels = []
        for tick in axis.get_major_ticks():
            label = tick.label1
            if axis is ax.yaxis:
                mark = tick.tick1line
                xy = mark.get_transform().transform(mark.get_xydata()).mean(axis=0)
                pos = ax.transAxes.inverted().transform(xy + np.array([-2., -11.]) * fig.dpi / 72)
                label.set_visible(False)
                label = ax.text2D(*pos, label.get_text(), transform=ax.transAxes,
                                  ha="right", va="center", fontproperties=label.get_fontproperties(),
                                  color=label.get_color(), clip_on=False)
            labels.append(label)

        axis.label.set_visible(False)
        corners = np.concatenate([label.get_window_extent(renderer).corners() for label in labels])
        caption = ax.text2D(.5, .5, axis.label.get_text(), transform=ax.transAxes,
                            ha="center", va="center", multialignment="center",
                            fontsize=axis.label.get_fontsize(), color="#203746",
                            rotation_mode="anchor", clip_on=False)
        half_height = caption.get_window_extent(renderer).height / 2
        midpoint = line.mean(axis=0)
        gap = np.max((corners - midpoint) @ normal) + 7 * fig.dpi / 72 + half_height
        angle = np.degrees(np.arctan2(direction[1], direction[0]))
        caption.set_rotation((angle + 90) % 180 - 90)
        caption.set_position(ax.transAxes.inverted().transform(midpoint + normal * gap))


def _draw(path, table, variable, panels, figsize):
    fig = plt.figure(figsize=figsize, facecolor="white", dpi=100)
    try:
        offsets = []
        for prior, q_prior, title, position, heading in panels:
            heights = _heights(table, variable, prior, q_prior)
            ax = fig.add_axes(position, projection="3d", computed_zorder=False)
            _axes(ax, variable, q_prior == "Uniform")
            offsets.append(_anchor_q_ticks(ax))
            _bars(ax, heights, Z_MAX[variable])
            fig.text(*heading, title, ha="center", va="top", fontsize=25 if variable == "v" else 26)

        fig.canvas.draw()
        for ax, shifts in zip(fig.axes, offsets):
            _adjust_q_ticks(ax, shifts)
        fig.canvas.draw()
        if variable != "log10_mu":
            for ax in fig.axes:
                _label_axes(ax)
        if variable == "log10_mu":
            artists = [axis.label for ax in fig.axes for axis in (ax.xaxis, ax.yaxis, ax.zaxis)]
            fig.savefig(path, dpi=190, bbox_inches="tight", pad_inches=.12,
                        bbox_extra_artists=artists + list(fig.texts))
        elif variable == "v":
            fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=.18)
        else:
            fig.savefig(path, dpi=190)
    finally:
        plt.close(fig)


def render(out, figdir):
    """Draw all six charts using the CSVs in the selected results directory."""
    mu = pd.read_csv(out / "fixed_q_mu_joint.csv", float_precision="round_trip")
    intrinsic = pd.read_csv(out / "fixed_q_intrinsic_joint.csv", float_precision="round_trip")
    speed = pd.read_csv(out / "hanson_q_speed_joint.csv", float_precision="round_trip")
    mu = mu.loc[mu["shape"] == "hanson"]
    intrinsic = intrinsic.loc[intrinsic["shape"] == "hanson"]

    with plt.style.context("default"), plt.rc_context(STYLE):
        # The three skeptical priors share the same two-over-one panel layout.
        positions = [(.006, .515, .487, .455), (.507, .515, .487, .455), (.2565, .035, .487, .455)]
        headings = [(.25, .985), (.75, .985), (.5, .505)]
        for prior, suffix in zip(PRIORS, ("log_uniform", "soft_cutoff")):
            panels = [(prior, q, f"{q}: {name}", pos, head)
                      for (q, name), pos, head in zip(SKEPTICAL.items(), positions, headings)]
            _draw(figdir / f"hanson_q_mu_{suffix}.png", mu, "log10_mu", panels, (24, 22.5))
            _draw(figdir / f"hanson_q_intrinsic_{suffix}.png", intrinsic, "intrinsic", panels, (24, 22.5))

        panels = [(prior, "Uniform", title, (left, .03, .487, .91), (left + .2435, .97))
                  for prior, title, left in zip(PRIORS, ("Log-uniform μ₀", "Soft upper cutoff on μ₀"),
                                                (.006, .507))]
        _draw(figdir / "hanson_q_intrinsic_uniform_q.png", intrinsic, "intrinsic", panels, (24, 11.25))

        panels = []
        for prior, label, bottom, top in zip(PRIORS, ("log-uniform", "soft-cutoff"),
                                              (.525, .065), (.9528, .4928)):
            for q, name, left, center in [("Uniform", "Uniform", .006, .25),
                                           ("B", "Very skeptical", .507, .75)]:
                panels.append((prior, q, f"{name} q + {label} μ₀", (left, bottom, .487, .415),
                               (center, top)))
        _draw(figdir / "hanson_q_speed.png", speed, "v", panels, (24, 23))
