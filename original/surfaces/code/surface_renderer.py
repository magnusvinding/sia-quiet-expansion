"""Shared depth renderer for the rescaled weight surfaces."""
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from matplotlib import colormaps
from matplotlib.lines import Line2D
import numpy as np

from sia_surfaces import ZMAX


def _build_library(directory):
    requested = os.environ.get("CXX")
    candidates = (requested,) if requested else ("g++", "clang++", "c++")
    compiler = next((path for name in candidates if (path := shutil.which(name))), None)
    if not compiler:
        raise SystemExit("The surface mesh needs a C++17 compiler. Set CXX to its executable path.")
    if os.name == "nt":
        suffix, flags = ".dll", ["-shared"]
    elif sys.platform == "darwin":
        suffix, flags = ".dylib", ["-dynamiclib", "-fPIC"]
    else:
        suffix, flags = ".so", ["-shared", "-fPIC"]
    binary = Path(directory) / ("surface_renderer" + suffix)
    source = Path(__file__).with_name("render_triangles.cc")
    subprocess.run([compiler, "-std=c++17", "-O3", *flags, source, "-o", binary], check=True)
    if os.name == "nt":
        # MinGW's C++ runtime DLLs are typically beside the compiler.
        with os.add_dll_directory(str(Path(compiler).resolve().parent)):
            return ctypes.CDLL(str(binary))
    return ctypes.CDLL(str(binary))


def _bind_renderer(library):
    renderer = library["render_surface"]
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    octets = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    integer, real = ctypes.c_int, ctypes.c_double
    renderer.argtypes = [integer, integer, integer, integer, doubles, doubles,
                         real, real, octets]
    renderer.restype = ctypes.c_int
    return renderer


@contextmanager
def compiled_renderer(*, enabled=True):
    """Keep the library loaded only while its mesh function is in use."""
    if not enabled:
        yield None
        return
    with tempfile.TemporaryDirectory() as directory:
        library = _build_library(directory)
        try:
            render = _bind_renderer(library)

            def draw(w, h, ny, nx, vertices, palette, maxz, dpi, pixels):
                if render is None:
                    raise RuntimeError("The surface renderer is closed")
                if (vertices.shape != (ny, nx, 7) or palette.shape != (256, 3)
                        or pixels.shape != (h, w, 4) or not pixels.flags.writeable):
                    raise ValueError("Invalid surface dimensions or pixel buffer")
                status = render(w, h, ny, nx, vertices, palette, maxz, dpi, pixels)
                if status == 1:
                    raise ValueError("Invalid surface dimensions")
                if status == 3:
                    raise ValueError("Invalid surface coordinates, palette or scale")
                if status:
                    raise MemoryError("Cannot allocate the surface depth buffer")

            yield draw
        finally:
            # Drop the function pointer before unloading. Windows locks a
            # loaded DLL, so release it before cleaning up its directory.
            render = None
            if os.name == "nt":
                from ctypes import wintypes

                release = ctypes.WinDLL("kernel32", use_last_error=True).FreeLibrary
                release.argtypes = [wintypes.HMODULE]
                release.restype = wintypes.BOOL
                if not release(library._handle):
                    raise ctypes.WinError(ctypes.get_last_error())


def draw_surface(fig, ax, renderer, x, y, z, outline=False, edge_width=.98):
    """Draw the continuous surface and its mesh together with the prior depth renderer."""
    xx, yy = np.meshgrid(x, y)
    points = np.stack([xx, yy, z, np.ones_like(z)], axis=-1)
    projected = points @ ax.get_proj().T
    if not np.isfinite(projected).all() or np.any(projected[:, :, 3] == 0):
        raise ValueError("Invalid surface projection")
    reciprocal = 1 / projected[:, :, 3]
    ndc = projected[:, :, :3] * reciprocal[:, :, None]
    screen = ax.transData.transform(ndc[:, :, :2].reshape(-1, 2)).reshape(*z.shape, 2)
    width, canvas_height = fig.canvas.get_width_height()
    screen[:, :, 1] = canvas_height - screen[:, :, 1]
    if not np.isfinite(screen).all():
        raise ValueError("Invalid surface projection")
    left = max(0, int(np.floor(screen[:, :, 0].min())) - 1)
    top = max(0, int(np.floor(screen[:, :, 1].min())) - 1)
    right = min(width, int(np.ceil(screen[:, :, 0].max())) + 2)
    bottom = min(canvas_height, int(np.ceil(screen[:, :, 1].max())) + 2)
    if right <= left or bottom <= top:
        return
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
