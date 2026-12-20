"""Joint posteriors of q and 1 − p for the Olson and Cook emergence shapes.

Both figures use the log-uniform abundance prior, uniform p and v = 0.5.
Olson uses the original 3D layout. Cook's orthographic layout is reconstructed
from the essay. All heights come from the selected numerical results.
"""

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon
from mpl_toolkits.mplot3d import Axes3D, proj3d

if not TYPE_CHECKING and __spec__ is None:  # Also support python analysis/olson_cook_figures.py
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .figure_style import style_axis
from .joint_bins import INTERVAL_LABELS, Q_LABELS, SKEPTICAL, panel_heights
from .joint_layout import SLOPE, Layout, Panel
from .paths import PUBLISHED, figure_directory

TITLES = {"Uniform": "Uniform", **{q: f"{q}: {name}" for q, name in SKEPTICAL.items()}}
TEXT, PANE, EDGE = "#233d4b", "#f6f9fb", "#a5b8c7"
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


def _olson_panel(panel: Panel, heights: np.ndarray) -> None:
    """Draw one Olson joint posterior with the original 3D viewing angle."""
    ax = cast(
        Axes3D,
        panel.fig.add_axes(
            (0, 0, 1, 1),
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
    ax.set_xticks(np.arange(len(Q_LABELS)))
    ax.set_yticks(np.arange(len(INTERVAL_LABELS)))
    ax.set_zticks(np.arange(0.05, 0.251, 0.05))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_ticklabels([])
    panel.align(ax)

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


Point = tuple[float, float] | tuple[float, float, float]


def _project(x: float, y: float, z: float = 0) -> tuple[float, float]:
    """Orthographic view at elevation 26 degrees and azimuth −135 degrees."""
    return 956.2 + DX * x - DY * y, 1650.14 - SLOPE * (DX * x + DY * y) - DZ * z


def _cook_axes(ax: Axes) -> None:
    """Project the grid and tick marks into the Cook figure’s coordinates."""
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

    faces: list[list[Point]] = [[a, b, c, d], [d, c, (*c, top), (*d, top)], [c, b, (*b, top), (*c, top)]]
    for face in faces:
        ax.add_patch(Polygon([_project(*p) for p in face], facecolor=PANE, edgecolor="none"))
    for i in range(len(Q_LABELS)):
        line((i, y0), (i, y1))
        line((i, y1), (i, y1, top))
    for j in range(len(INTERVAL_LABELS)):
        line((x0, j), (x1, j))
        line((x1, j), (x1, j, top))
    for z in range(0, top, 5):
        line((*d, z), (*c, z), (*b, z))
    line((*d, top), (*c, top), (*b, top))
    line(b, (*b, top))
    line(c, (*c, top))
    edges: list[tuple[Point, Point]] = [(a, b), (a, d), (d, (*d, top))]
    for start, end in edges:
        line(start, end, color=EDGE, width=0.56)


def _cook_panel(panel: Panel, heights: np.ndarray) -> None:
    """Build the projected faces for one Cook posterior panel."""
    # Translate the original pixel grid to meet the shared lettering at the front corner.
    u, v = panel.position(*panel.layout.front)
    x, y = _project(-0.52, -0.52)
    w, h = panel.layout.width, panel.layout.height
    ax = panel.fig.add_axes((u - x / w, v - (HEIGHT - y) / h, WIDTH / w, HEIGHT / h))
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()
    _cook_axes(ax)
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
    layouts = {
        "olson": Layout(
            3864,
            3732,
            230,
            1880,
            1522.646,
            (-39.75, 858.85),
            (-388.16, 404.06),
            409.63,
            (-290, 869),
            (247.3, 830.5),
        ),
        "cook": Layout(
            4096,
            4022,
            200,
            2026,
            0,
            (-39.75, 875.2),
            (-388.18, 404.17),
            425.71,
            (-290, 884.25),
            (247.5, 847),
        ),
    }
    with plt.style.context("default"), plt.rc_context(STYLE):
        for shape, layout in layouts.items():
            fig = layout.figure()
            try:
                for k, (q_prior, title) in enumerate(TITLES.items()):
                    panel = layout.panel(fig, k, len(TITLES))
                    heights = panel_heights(table, shape, "intrinsic", "Log-uniform", q_prior, Z_MAX[shape])
                    if shape == "olson":
                        _olson_panel(panel, heights)
                    else:
                        _cook_panel(panel, heights)
                    panel.labels(title, "intrinsic", Z_MAX[shape], atom=True, hanson=False)
                fig.savefig(figdir / f"{shape}_q_intrinsic_log_uniform.png", dpi=layout.dpi)
            finally:
                plt.close(fig)


if __name__ == "__main__":
    plt.switch_backend("Agg")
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
