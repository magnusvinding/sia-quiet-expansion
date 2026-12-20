"""Rotate the recovered SIA weight surfaces about their common vertical axis."""

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import proj3d
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "continuous_work"))
from sia_surfaces import TITLES, XMAX, ZMAX, archived_surfaces, common_grid, height, x_from_r
from plot_figures import TEXT, TICKS, style
from surface_renderer import compiled_renderer, draw_surface

ORIGINAL_AZIMUTH = -125
ESSAY_ELEVATION = 26
TARGET_LOG_MU = 10.0
TARGET_X = float(x_from_r(1e-5))
INK = "#273e50"
PANEL_WIDTH = 11.15
# Artwork coordinates at 240 dpi. Raise Cook by trimming only the space between rows.
ESSAY_ROW_STEP = 2640 - 100
ESSAY_HEIGHT = 2640 + ESSAY_ROW_STEP
FRONT_MU_TICKS = (-1, 2, 4, 6, 8, 10)


def figure_position(fig, ax, x, y, z):
    projected_x, projected_y, _ = proj3d.proj_transform(x, y, z, ax.get_proj())
    return fig.transFigure.inverted().transform(ax.transData.transform((projected_x, projected_y)))


def label_front_axes(fig, ax):
    # In the head-on projection the tick labels can sit exactly level with their ticks.
    point_width = 1 / (72 * fig.get_figwidth())
    left_x = XMAX
    for mu in FRONT_MU_TICKS:
        x, y = figure_position(fig, ax, left_x, mu, 0)
        label = "0.1" if mu == -1 else rf"$10^{{{mu}}}$"
        fig.text(x - 15 * point_width, y, label, ha="right", va="center", fontsize=12.6, color=TICKS)
    x, y = figure_position(fig, ax, left_x, 4.5, 0)
    fig.text(x - 58 * point_width, y, r"$\mu$", ha="center", va="center", fontsize=15.4, color=TEXT)

    zlabels = ["0", "10", *[rf"$10^{{{i}}}$" for i in range(2, 11)]]
    for z, label in zip(ax.get_zticks(), zlabels, strict=True):
        x, y = figure_position(fig, ax, 0, TARGET_LOG_MU, z)
        fig.text(x + 9 * point_width, y, label, ha="left", va="center", fontsize=12.6, color=TICKS)
    x, y = figure_position(fig, ax, 0, TARGET_LOG_MU, ZMAX / 2)
    fig.text(
        x + 56 * point_width,
        y,
        "SIA weight",
        rotation=90,
        ha="center",
        va="center",
        fontsize=15.4,
        color=TEXT,
    )


def value_label(weight):
    return f"{weight / 1e9:.3g} billion" if weight >= 1e9 else f"{weight / 1e6:.3g} million"


def tabulated_target(surface):
    residuals = surface[1]
    residual = residuals[np.argmin(np.abs(residuals - 1e-5))]
    if not np.isclose(residual, 1e-5, rtol=1e-10, atol=0):
        raise ValueError("The stored surface is missing the marked quiet fraction.")
    return height(surface, x_from_r(np.array([residual])), np.array([TARGET_LOG_MU]))[0, 0]


def mark_value(fig, ax, z, weight, high_mu_faces_viewer):
    base = figure_position(fig, ax, TARGET_X, TARGET_LOG_MU, 0)
    point = figure_position(fig, ax, TARGET_X, TARGET_LOG_MU, z)
    if high_mu_faces_viewer:
        guide = Line2D(
            [base[0], point[0]],
            [base[1], point[1]],
            color="#607687",
            alpha=0.84,
            linewidth=0.96,
            dashes=(3, 3.8),
            dash_capstyle="round",
            zorder=4,
            transform=fig.transFigure,
        )
        guide.set_path_effects([pe.Stroke(linewidth=1.8, foreground="white", alpha=0.6), pe.Normal()])
        fig.add_artist(guide)
    dot = Line2D(
        [point[0]],
        [point[1]],
        linestyle="none",
        marker="o",
        markersize=10.4,
        markerfacecolor=INK,
        markeredgecolor="white",
        markeredgewidth=1.9,
        zorder=6,
        transform=fig.transFigure,
    )
    fig.add_artist(dot)
    # A point-based offset keeps the value near its marker at any export resolution.
    offset = np.array([13, 14]) / (72 * fig.get_size_inches())
    label = fig.text(
        *(point + offset),
        value_label(weight),
        ha="left",
        va="bottom",
        fontsize=18,
        fontweight="semibold",
        color=INK,
        zorder=7,
    )
    label.set_path_effects([pe.withStroke(linewidth=3, foreground="white", alpha=0.95)])


def essay_panel(fig, index, name):
    """Use the essay's fixed camera, with Cook centered below Hanson and Olson."""
    # Positions are measured in the artwork's 2676 by 2640 panel coordinates.
    # Work in figure fractions so changing the export DPI scales everything.
    col, row = ((0, 0), (1, 0), (0.5, 1))[index]

    def position(x, y):
        return (col + x / 2676) / 2, (ESSAY_HEIGHT - row * ESSAY_ROW_STEP - y) / ESSAY_HEIGHT

    def text(x, y, label, size, rotation=0, color=TEXT):
        fig.text(
            *position(x, y), label, ha="center", va="center", fontsize=size, rotation=rotation, color=color
        )

    # Keep a square 3D viewport. The extra space on the left accommodates
    # the upright powers of ten without shrinking the plotted surface.
    side = 2164
    rect = [*position(1398 - side / 2, 1323.2 + side / 2), side / 5352, side / ESSAY_HEIGHT]
    ax = fig.add_axes(rect, projection="3d")
    style(ax, zoom=True)
    ax.view_init(elev=ESSAY_ELEVATION, azim=ORIGINAL_AZIMUTH)

    # Retain the renderer's tick values and grid. Place the numbers horizontally
    # and use the same type size along both bottom axes.
    base_tick_size = 15.75

    def ticks(axis, centers, size):
        labels = [label.get_text() for label in axis.get_ticklabels()]
        axis.set_ticklabels([])
        axis.set_label_text("")
        for label, (x, y) in zip(labels, centers, strict=True):
            text(x, y, label, size, color=TICKS)

    ticks(
        ax.xaxis,
        [
            (1121, 2464),
            (1326, 2385),
            (1525, 2310),
            (1723, 2235),
            (1916, 2163),
            (2106, 2092),
            (2294, 2021),
            (2484, 1949),
        ],
        base_tick_size,
    )
    ticks(
        ax.yaxis,
        [
            (1000, 2463),
            (945, 2414),
            (899, 2369),
            (845, 2329),
            (787, 2284),
            (728, 2239),
            (671, 2194),
            (613, 2149),
            (555, 2104),
            (497, 2059),
            (439, 2014),
            (374, 1970),
        ],
        base_tick_size,
    )
    ticks(
        ax.zaxis,
        [
            (397, 1902.9),
            (374, 1802),
            (354, 1695),
            (348, 1582),
            (343, 1467),
            (339, 1351),
            (333, 1234),
            (328, 1116),
            (323, 997),
            (318, 876),
            (300, 754),
        ],
        17.64,
    )
    # Match the heading-to-width ratio of the joint posterior charts.
    text(1338, 120, name, 25.745)
    text(205, 1308, "SIA weight", 23.1, 90)
    text(579, 2316, r"$\mu$", 23.1, -37.8)
    text(1836, 2333, "Quiet fraction, $q$", 23.1, 19.75)
    return ax


def render(path, rotation, elevation, dpi, mark, *, essay=False):
    if essay:
        if mark:
            raise ValueError("The essay layout is unannotated.")
        rotation, elevation = 0, ESSAY_ELEVATION
    else:
        rotation = 145 if rotation is None else rotation
        elevation = 17 if elevation is None else elevation
    surfaces = archived_surfaces()
    x, y, panels = common_grid(surfaces, 520, 260)
    # The graph measures height in log10(1 + relative SIA weight).
    target_heights = [tabulated_target(s) for s in surfaces]
    weights = np.expm1(np.log(10) * np.array(target_heights))
    azimuth = (ORIGINAL_AZIMUTH - rotation + 180) % 360 - 180
    near = np.sin(np.deg2rad(azimuth)) > 0
    frontal = abs(azimuth - 90) < 1e-9
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "savefig.facecolor": "white",
        }
    )
    size = (2 * PANEL_WIDTH, ESSAY_HEIGHT / 240) if essay else (3 * PANEL_WIDTH, 9.45 if frontal else 10.95)
    fig = plt.figure(figsize=size, facecolor="white", dpi=dpi)
    axes = []
    right_weight_axis = 0 < azimuth < 90
    panel_left = -0.020 if right_weight_axis else 0.033
    for i, name in enumerate(TITLES):
        if essay:
            axes.append(essay_panel(fig, i, name))
            continue
        rect = (
            [(i + 0.008) / 3, 0.05, 0.976 / 3, 0.915]
            if frontal
            else [(i + panel_left) / 3, 0.102, 0.932 / 3, 0.832]
        )
        ax = fig.add_axes(rect, projection="3d")
        style(ax, zoom=True)
        ax.view_init(elev=elevation, azim=azimuth)
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_ha("center")
        if frontal:
            ax.set_proj_type("ortho")
            ax.set_box_aspect((2.2, 1.18, 1.45), zoom=1.275)
            ax.set_yticks(FRONT_MU_TICKS, [""] * len(FRONT_MU_TICKS))
            ax.set_zticks(ax.get_zticks(), [""] * len(ax.get_zticks()))
            ax.zaxis.set_ticks_position("upper")
            ax.set_ylabel("")
            ax.set_zlabel("")
            ax.set_xlabel("Quiet fraction, $q$", labelpad=18, fontsize=15.4)
        elif right_weight_axis:
            ax.get_xticklabels()[-1].set_ha("left")
            ax.get_yticklabels()[-1].set_ha("right")
            ax.zaxis.set_ticks_position("upper")
            ax.zaxis.set_label_position("upper")
            ax.zaxis.labelpad = 18
        if mark:
            for t in [ax.get_xticklabels()[5], ax.get_yticklabels()[-1]]:
                t.set_color(INK)
                t.set_fontweight("semibold")
        fig.text((i + 0.5) / 3, 0.983, name, ha="center", va="top", color=TEXT, fontsize=22.0)
        axes.append(ax)

    fig.canvas.draw()
    with compiled_renderer() as renderer:
        for ax, z, target, weight in zip(axes, panels, target_heights, weights, strict=True):
            draw_surface(
                fig,
                ax,
                renderer,
                x,
                y,
                z,
                outline=frontal or (mark and near),
                edge_width=1.45 if frontal else 0.98,
            )
            if frontal:
                label_front_axes(fig, ax)
            if mark:
                mark_value(fig, ax, target, weight, near)

    if mark:
        legend_dot = Line2D(
            [], [], linestyle="none", marker="o", markersize=9, markeredgewidth=0, markerfacecolor=INK
        )
        fig.legend(
            [legend_dot],
            [r"$\mu = 10^{10}$,  $q = 99.999\%$"],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0075),
            frameon=False,
            fontsize=16.5,
            borderaxespad=0,
            handlelength=0.75,
            handletextpad=0.38,
            labelcolor=TEXT,
        )
    metadata = {
        "Title": "Relative SIA weights under Hanson et al., Olson, and Cook",
        "View": f"Elevation {elevation:g} degrees, azimuth {azimuth:g} degrees. "
        f"Surfaces rotated {rotation:g} degrees counterclockwise from the original, viewed from above.",
        "Description": "Fixed p=1 and v=0.5c. Each surface is normalized to its all-grabby "
        "case at mu=1. The three panels share a coordinate transform, height scale, "
        "and color scale. Cook uses the gradual-onset run.",
    }
    if frontal:
        metadata["Projection"] = (
            "Orthographic front view looking down the emergence axis, with mu=1e10 nearest."
        )
    if mark:
        metadata["Comparison"] = "mu=1e10, q=0.99999. " + ", ".join(
            f"{name} {w:.8g}" for name, w in zip(TITLES, weights, strict=True)
        )
    fig.savefig(path, dpi=dpi, metadata=metadata)
    plt.close(fig)
    for name, weight in zip(TITLES, weights, strict=True):
        print(f"{name:14s} {weight:,.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("Relative-SIA-weights-Hanson-Olson-Cook.png"))
    parser.add_argument(
        "--rotation", type=float, help="counterclockwise rotation in degrees as seen from above (default 145)"
    )
    parser.add_argument("--elevation", type=float, help="elevation in degrees (default 17)")
    parser.add_argument("--dpi", type=int, default=240)
    annotations = parser.add_mutually_exclusive_group()
    annotations.add_argument(
        "--essay",
        action="store_true",
        help="use the published two-row comparison and its fixed viewing angle",
    )
    annotations.add_argument("--annotate", action="store_true", help="mark the previous numerical example")
    annotations.add_argument(
        "--plain", dest="annotate", action="store_false", help="draw just the surfaces and axes (default)"
    )
    parser.set_defaults(annotate=False)
    args = parser.parse_args()
    if args.essay and (args.rotation is not None or args.elevation is not None):
        parser.error("--essay fixes the camera. Omit --rotation and --elevation or remove --essay.")
    render(args.output, args.rotation, args.elevation, args.dpi, args.annotate, essay=args.essay)
