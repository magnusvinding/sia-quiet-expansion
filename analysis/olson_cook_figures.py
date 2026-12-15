"""Joint posteriors of q and 1 − p for the Olson and Cook emergence shapes.

Both figures use the log-uniform abundance prior, uniform p and v = 0.5.
Olson uses the original 3D layout. Cook's orthographic layout is reconstructed
from the essay. All heights come from the selected numerical results.
"""

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.mplot3d import Axes3D, proj3d

if not TYPE_CHECKING and __spec__ is None:  # Also support python analysis/olson_cook_figures.py
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .figure_style import style_axis
from .joint_bins import INTERVAL_LABELS, Q_LABELS, SKEPTICAL, panel_heights
from .paths import PUBLISHED, figure_directory

TITLES = {"Uniform": "Uniform", **{q: f"{q}: {name}" for q, name in SKEPTICAL.items()}}
TEXT, TICK, PANE, EDGE = "#233d4b", "#566d80", "#f6f9fb", "#a5b8c7"
Q_TITLE = "Quiet fraction, $q$ (interval lower bound)"
P_TITLE = "Non-expansion probability, $1-p$\n(interval lower bound)"
Z_TITLE = "Posterior probability"
STYLE = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "savefig.facecolor": "white",
}
# Both figures use the same color scale. The Cook axis extends to 26% so
# that the tallest bar under prior C is drawn in full.
COLOR_SCALE = Normalize(0, 25, clip=True)
Z_MAX = {"olson": 25, "cook": 26}


def _olson_panel(fig: Figure, left: float, bottom: float, title: str, heights: np.ndarray) -> None:
    """Draw one Olson joint posterior with the original 3D viewing angle."""
    ax = cast(
        Axes3D,
        fig.add_axes(
            (left + 0.012, bottom + 0.044, 0.476, 0.419),
            projection="3d",
            proj_type="ortho",
            computed_zorder=False,
        ),
    )
    ax.view_init(elev=26, azim=-135)
    ax.set_box_aspect((1.35, 1.06, 0.98), zoom=1.105)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color(PANE)
        axis.pane.set_edgecolor("#cedde8")
        axis.pane.set_linewidth(0.36)
        style_axis(axis, grid_color="#cedde8", width=0.48, outward=0.0)
        axis.line.set_color(EDGE)
        axis.line.set_linewidth(0.62)

    # Work in probability units to preserve the original tick placement.
    ax.set(xlim=(-0.52, 10.52), ylim=(-0.52, 9.52), zlim=(0, Z_MAX["olson"] / 100))
    ax.set_xticks(np.arange(len(Q_LABELS)), Q_LABELS)
    ax.set_yticks(np.arange(len(INTERVAL_LABELS)), INTERVAL_LABELS)
    ax.set_zticks(np.arange(0.05, 0.251, 0.05))
    ax.zaxis.set_major_formatter(FuncFormatter(lambda z, _: f"{100 * z:.0f}%"))
    ax.tick_params(axis="x", labelsize=7.6, pad=1.25, colors=TICK)
    ax.tick_params(axis="y", labelsize=7.6, pad=-6.5, colors=TICK)
    ax.tick_params(axis="z", labelsize=8.4, pad=1.3, colors=TICK)
    for label in ax.get_xticklabels():
        label.set(ha="left", va="baseline")
    for label in ax.get_yticklabels():
        label.set_ha("right")
    ax.set_xlabel(Q_TITLE, fontsize=11.1, labelpad=13.5)
    ax.set_ylabel(P_TITLE, fontsize=11, labelpad=15.5, linespacing=1.06)
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel(Z_TITLE, fontsize=11.5, labelpad=9, rotation=90)
    fig.text(left + 0.25, bottom + 0.489, title, ha="center", va="top", fontsize=17.7)

    # Sort complete bars by the depth of their bases. Sorting faces across
    # bars can cause the back faces of tall bars to obscure nearer bars.
    y, x = np.indices(heights.shape, dtype=float)
    x, y = x.ravel(), y.ravel()
    _, _, depth = proj3d.proj_transform(x, y, np.zeros_like(x), ax.get_proj())
    colors = plt.get_cmap("viridis")(COLOR_SCALE(heights.ravel()))
    for layer, i in enumerate(np.argsort(-depth, kind="stable"), start=2):
        ax.bar3d(
            x[i] - 0.28,
            y[i] - 0.28,
            0,
            0.56,
            0.56,
            heights.flat[i] / 100,
            color=colors[i],
            edgecolor=(0.16, 0.24, 0.29, 0.33),
            linewidth=0.22,
            shade=True,
            zsort="average",
            zorder=layer,
        )


# Cook panel coordinates in pixels, measured from the top left. DX and DY
# are the projected steps along the floor axes. DZ is pixels per percentage
# point. Use the same projection for the bars, walls and grid.
WIDTH, HEIGHT = 2048, 1926
DX, DY, DZ = 80.4, 69.44, 32.74
SLOPE = np.sin(np.deg2rad(26))
ANGLE = np.degrees(np.arctan(SLOPE))


Point = tuple[float, float] | tuple[float, float, float]


def _project(x: float, y: float, z: float = 0) -> tuple[float, float]:
    """Orthographic view at elevation 26 degrees and azimuth −135 degrees."""
    return 956.2 + DX * x - DY * y, 1650.14 - SLOPE * (DX * x + DY * y) - DZ * z


def _cook_axes(ax: Axes, title: str) -> None:
    """Project the grid, tick marks and captions into the Cook figure’s coordinates."""
    top = Z_MAX["cook"]
    x0, x1, y0, y1 = -0.52, 10.52, -0.52, 9.52
    a, b, c, d = (x0, y0), (x1, y0), (x1, y1), (x0, y1)

    def line(*points: Point, color: str = "#c5d8e7", width: float = 0.49) -> None:
        ax.plot(
            *zip(*(_project(*p) for p in points), strict=True),
            color=color,
            lw=width,
            solid_capstyle="butt",
            zorder=1,
        )

    def label(
        x: float,
        y: float,
        text: str,
        size: float = 9.3,
        ha: Literal["left", "center", "right"] = "center",
        color: str = TICK,
        rotation: float = 0,
    ) -> None:
        ax.text(
            x,
            y,
            text,
            color=color,
            fontsize=size,
            ha=ha,
            va="center",
            rotation=rotation,
            linespacing=1.02,
            zorder=4,
        )

    faces: list[list[Point]] = [[a, b, c, d], [d, c, (*c, top), (*d, top)], [c, b, (*b, top), (*c, top)]]
    for face in faces:
        ax.add_patch(Polygon([_project(*p) for p in face], facecolor=PANE, edgecolor="none"))
    for i, tick in enumerate(Q_LABELS):
        line((i, y0), (i, y1))
        line((i, y1), (i, y1, top))
        label(round(1018.81 + i * 80.375), 1701.6 - i * DX * SLOPE, tick, ha="left")
    for j, tick in enumerate(INTERVAL_LABELS):
        line((x0, j), (x1, j))
        line((x1, j), (x1, j, top))
        label(910.1 - j * 69.354, 1689.5 - j * DY * SLOPE, tick, ha="right")
    for z in range(0, top, 5):
        line((*d, z), (*c, z), (*b, z))
        if z:
            label(226, 1391.7 - z * DZ, f"{z}%", 10.1, ha="right")
    line((*d, top), (*c, top), (*b, top))
    line(b, (*b, top))
    line(c, (*c, top))
    edges: list[tuple[Point, Point]] = [(a, b), (a, d), (d, (*d, top))]
    for start, end in edges:
        line(start, end, color=EDGE, width=0.56)
    label(WIDTH / 2, 68.5, title, 21.7, color=TEXT)
    label(61, 981, Z_TITLE, 14, color=TEXT, rotation=90)
    label(1492, 1645, Q_TITLE, 14.1, color=TEXT, rotation=ANGLE)
    label(478, 1688, P_TITLE, 14.1, color=TEXT, rotation=-ANGLE)


def _cook_panel(fig: Figure, left: float, bottom: float, title: str, heights: np.ndarray) -> None:
    """Build the projected faces for one Cook posterior panel."""
    ax = fig.add_axes((left, bottom, 0.5, 0.5))
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()
    _cook_axes(ax, title)
    dx, dy = 22.8 / DX, 20 / DY
    palette = plt.get_cmap("viridis")(COLOR_SCALE(heights))
    faces, colors = [], []
    # Back to front, projecting only the three visible faces of each bar.
    for j, i in sorted(np.ndindex(heights.shape), key=lambda ji: -(ji[0] * DY + ji[1] * DX)):
        z = float(heights[j, i])
        rgb = palette[j, i, :3]
        corners = [(i - dx, j - dy), (i + dx, j - dy), (i + dx, j + dy), (i - dx, j + dy)]
        base = [_project(*xy) for xy in corners]
        roof = [_project(*xy, z) for xy in corners]
        if z > 0:
            for k in (3, 1):
                faces.append([base[0], base[k], roof[k], roof[0]])
                colors.append(rgb * (0.65 + 0.35 * 2 / 3))
        faces.append(roof)
        colors.append(rgb * (0.65 + 0.35 / 3))
    ax.add_collection(
        PolyCollection(
            faces, facecolors=colors, edgecolors=(0.16, 0.24, 0.29, 0.26), linewidths=0.18, zorder=3
        )
    )


def render(out: Path, figdir: Path) -> None:
    """Draw four q priors per shape using the CSV in the selected results directory."""
    figdir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(out / "fixed_q_intrinsic_joint.csv", float_precision="round_trip")
    layouts = [
        ("olson", _olson_panel, (16.8, 15.8), 230),
        ("cook", _cook_panel, (2 * WIDTH / 200, 2 * HEIGHT / 200), 200),
    ]
    with plt.style.context("default"), plt.rc_context(STYLE):
        for shape, draw, size, dpi in layouts:
            fig = plt.figure(figsize=size, facecolor="white", dpi=dpi)
            try:
                for k, (q_prior, title) in enumerate(TITLES.items()):
                    row, col = divmod(k, 2)
                    heights = panel_heights(table, shape, "intrinsic", "Log-uniform", q_prior, Z_MAX[shape])
                    draw(fig, col * 0.5, (1 - row) * 0.5, title, heights)
                fig.savefig(figdir / f"{shape}_q_intrinsic_log_uniform.png", dpi=dpi)
            finally:
                plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument(
        "results",
        nargs="?",
        type=Path,
        default=PUBLISHED,
        help="directory containing fixed_q_intrinsic_joint.csv",
    )
    cli.add_argument(
        "--out", type=Path, help="PNG directory (default: figures/ alongside verification reports)"
    )
    args = cli.parse_args()
    try:
        figdir = figure_directory(args.results, args.out)
    except ValueError as error:
        cli.error(str(error))
    render(args.results, figdir)
