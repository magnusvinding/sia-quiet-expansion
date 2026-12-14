"""Shared depth renderer for the rescaled weight surfaces."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess

from matplotlib import colormaps
from matplotlib.lines import Line2D
import numpy as np

from sia_surfaces import ZMAX


def compile_renderer(directory):
    requested = os.environ.get("CXX")
    candidates = (requested,) if requested else ("c++", "g++", "clang++")
    compiler = next((name for name in candidates if shutil.which(name)), None)
    if not compiler:
        raise SystemExit("The surface mesh needs a C++17 compiler. Set CXX to its executable path.")
    binary = Path(directory) / "surface_renderer.so"
    subprocess.run([compiler, "-std=c++17", "-O3", "-shared", "-fPIC",
                    str(Path(__file__).with_name("render_triangles.cc")), "-o", str(binary)],
                   check=True)
    renderer = ctypes.CDLL(str(binary)).render_surface
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    octets = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    integer, real = ctypes.c_int, ctypes.c_double
    renderer.argtypes = [integer, integer, integer, integer, doubles, doubles,
                         real, real, octets]
    renderer.restype = None
    return renderer


def draw_surface(fig, ax, renderer, x, y, z, outline=False, edge_width=.98):
    """Draw the continuous surface and its mesh together with the prior depth renderer."""
    xx, yy = np.meshgrid(x, y)
    points = np.stack([xx, yy, z, np.ones_like(z)], axis=-1)
    projected = points @ ax.get_proj().T
    reciprocal = 1 / projected[:, :, 3]
    ndc = projected[:, :, :3] * reciprocal[:, :, None]
    screen = ax.transData.transform(ndc[:, :, :2].reshape(-1, 2)).reshape(*z.shape, 2)
    width, canvas_height = fig.canvas.get_width_height()
    screen[:, :, 1] = canvas_height - screen[:, :, 1]
    left = max(0, int(np.floor(screen[:, :, 0].min())) - 1)
    top = max(0, int(np.floor(screen[:, :, 1].min())) - 1)
    right = min(width, int(np.ceil(screen[:, :, 0].max())) + 2)
    bottom = min(canvas_height, int(np.ceil(screen[:, :, 1].max())) + 2)
    vertices = np.ascontiguousarray(np.stack([screen[:, :, 0] - left,
        screen[:, :, 1] - top, ndc[:, :, 2], reciprocal, xx, yy, z], axis=-1))
    layer = np.zeros((bottom - top, right - left, 4), dtype=np.uint8)
    palette = np.ascontiguousarray(colormaps["viridis"](np.arange(256))[:, :3])
    renderer(right - left, bottom - top, len(y), len(x), vertices, palette,
             ZMAX, fig.dpi, layer)
    fig.figimage(layer, xo=left, yo=canvas_height - bottom, origin="upper", zorder=3)
    if outline:
        # At positive camera y, every point of the last mu row is in direct view.
        edge = ax.transData.transform(ndc[-1, :, :2])
        edge = fig.transFigure.inverted().transform(edge)
        fig.add_artist(Line2D(*edge.T, color="#314c58", alpha=.87, linewidth=edge_width,
                              solid_joinstyle="round", solid_capstyle="round",
                              transform=fig.transFigure, zorder=3.5))
