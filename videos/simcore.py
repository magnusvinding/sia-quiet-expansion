"""Shared pieces for the emergence-rate and same-universe videos: cosmology, emergence shape, drawing helpers, encoding."""

import os
from contextlib import contextmanager
import pathlib
import shutil
import subprocess
import ctypes
import tempfile
import weakref
import sys
from functools import lru_cache
import numpy as np
from scipy.integrate import cumulative_trapezoid
from PIL import ImageFont

WORK = pathlib.Path(__file__).resolve().parent
LIB = WORK / "lib"
OUT = WORK / "out"
SCN = WORK / "scenes"


def prepare_render(weights=("Regular", "Medium", "SemiBold", "Bold"), *, needs_ffmpeg=False):
    """Check rendering prerequisites before starting a simulation."""
    if needs_ffmpeg and shutil.which("ffmpeg") is None:
        raise SystemExit("Install FFmpeg and add ffmpeg to PATH to encode a video.")
    import cv2

    cv2.setNumThreads(2)
    for weight in weights:
        F(12, weight)
    OUT.mkdir(exist_ok=True)
    SCN.mkdir(exist_ok=True)


# ---------- cosmology: flat LCDM with the Planck 2018 values used in the post ----------
H0 = 67.4 / 977.7922216807891  # 1/Gyr
Om, Orad = 0.315, 9.2e-5
OL = 1.0 - Om - Orad
_a = np.concatenate([[0.0], np.logspace(-10, np.log10(1.6), 200001)])
_E = np.sqrt(Orad + Om * _a + OL * _a**4)
_t = cumulative_trapezoid(_a / (H0 * _E), _a, initial=0.0)
_eta = cumulative_trapezoid(1.0 / (H0 * _E), _a, initial=0.0)
t0 = float(np.interp(1.0, _a, _t))


def eta_of_t(t):
    return np.interp(t, _t, _eta)


T_START = 5.0
TT = t0 - T_START
H_total = TT / 6.0
U5 = float(eta_of_t(T_START))


def h_of_t(t):
    return np.clip((np.asarray(t) - T_START) / TT, 0, None) ** 5


tau = np.concatenate([[0.0], np.logspace(-4, np.log10(TT), 20000)])
tg = T_START + tau
tg[-1] = t0
hg = h_of_t(tg)
ug = eta_of_t(tg) - U5  # conformal time since 5 Gyr
u0 = float(ug[-1])


def kjma(dim, v):
    c = {2: np.pi, 3: 4 * np.pi / 3}[dim]
    M = [cumulative_trapezoid(hg * ug**k, tg, initial=0.0) for k in range(dim + 1)]
    if dim == 3:
        G = ug**3 * M[0] - 3 * ug**2 * M[1] + 3 * ug * M[2] - M[3]
    else:
        G = ug**2 * M[0] - 2 * ug * M[1] + M[2]
    return c * v**dim * np.clip(G, 0, None)


def cone_vol(dim):
    return {2: np.pi, 3: 4 * np.pi / 3}[dim] * (u0 - ug) ** dim


MU_PER_A = {d_: float(np.trapezoid(hg * cone_vol(d_), tg)) for d_ in (2, 3)}
_G = {}


def launch_stats(mu, dim=3, v=0.5):
    if (dim, v) not in _G:
        _G[(dim, v)] = kjma(dim, v)
    G = _G[(dim, v)]
    A = mu / MU_PER_A[dim]
    dens = A * hg * np.exp(-A * G)
    return dict(
        A=A,
        K=float(np.trapezoid(dens * cone_vol(dim), tg)),
        n_launch=float(np.trapezoid(dens, tg)),
        claimed=float(1 - np.exp(-A * G[-1])),
    )


def _cleanup_library(handle, tmp):
    """Windows holds the file open until its last library handle is released."""
    if os.name == "nt":
        from ctypes import wintypes

        release = ctypes.WinDLL("kernel32", use_last_error=True).FreeLibrary
        release.argtypes = [wintypes.HMODULE]
        release.restype = wintypes.BOOL
        if not release(handle):
            raise ctypes.WinError(ctypes.get_last_error())
    tmp.cleanup()


@lru_cache(None)
def build(name):
    """Compile and load a private shared library for this process."""
    compiler = os.environ.get("CC") or ("gcc" if os.name == "nt" else "cc")
    if os.name == "nt":
        suffix, flags = ".dll", ["-shared"]
    elif sys.platform == "darwin":
        suffix, flags = ".dylib", ["-dynamiclib", "-fPIC"]
    else:
        suffix, flags = ".so", ["-shared", "-fPIC"]
    # Keep symbols available to debuggers for the lifetime of the loaded library.
    tmp = tempfile.TemporaryDirectory()
    try:
        library = pathlib.Path(tmp.name) / f"lib{name}{suffix}"
        try:
            subprocess.run(
                [
                    compiler,
                    "-O3",
                    "-std=c99",
                    *flags,
                    "-o",
                    str(library),
                    str(LIB / f"{name}.c"),
                    "-lm",
                ],
                check=True,
            )
        except FileNotFoundError as error:
            raise SystemExit(f"Compiler {compiler!r} not found. Set CC to a C compiler.") from error
        except subprocess.CalledProcessError as error:
            raise SystemExit(f"Could not build {name}.c using {compiler!r}. Check CC.") from error
        compiler_path = shutil.which(compiler)
        if os.name == "nt" and compiler_path is not None:
            with os.add_dll_directory(str(pathlib.Path(compiler_path).resolve().parent)):
                loaded = ctypes.CDLL(str(library))
        else:
            loaded = ctypes.CDLL(str(library))
    except BaseException:
        tmp.cleanup()
        raise
    # Keep only the numeric handle in the callback. A reference to the CDLL
    # would keep the library and any bound functions alive indefinitely.
    weakref.finalize(loaded, _cleanup_library, loaded._handle, tmp)
    return loaded


dp = ctypes.POINTER(ctypes.c_double)
ip = ctypes.POINTER(ctypes.c_int)
bp = ctypes.POINTER(ctypes.c_ubyte)
fp = ctypes.POINTER(ctypes.c_float)


def cptr(a, T):
    return a.ctypes.data_as(T)


# ---------- drawing ----------
FW, FH, FPS = 1920, 1080, 30


def font_path(weight):
    folder = pathlib.Path(os.environ.get("INTER_FONT_DIR", "/usr/share/fonts/opentype/inter"))
    return folder / f"Inter-{weight}.otf"


def F(size, w="Regular"):
    return _load_font(font_path(w), size)


@lru_cache(None)
def _load_font(path, size):
    try:
        # Matplotlib needs this exact path. Passing Pillow a filename lets
        # it silently substitute a system font when that path is missing.
        with path.open("rb") as file:
            return ImageFont.truetype(file, size)
    except OSError as error:
        raise SystemExit(
            f"Cannot load {path}. Install Inter or set INTER_FONT_DIR to its font directory."
        ) from error


C = dict(
    bg=(252, 252, 252),
    ink=(30, 30, 30),
    ink2=(88, 88, 84),
    quiet=(181, 213, 241),
    quiet_edge=(61, 133, 206),
    grabby=(242, 162, 125),
    grabby_edge=(217, 90, 38),
    light=(232, 104, 52),
    dot=(28, 88, 160),
    frame=(196, 196, 186),
    white=(255, 255, 255),
)


def f32(c):
    return np.array(c, np.float32)


def mix(c, a, bg=C["bg"]):
    return tuple(int(round(b + (x - b) * a)) for x, b in zip(c, bg, strict=True))


def sig(x, n=2):
    if x == 0:
        return 0.0
    return round(x, -int(np.floor(np.log10(abs(x)))) + (n - 1))


# ---------- encoding ----------
@contextmanager
def _staged_video(path):
    """Keep concurrent encoders' partial files separate and publish only completed output."""
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = pathlib.Path(folder) / "video.mp4"
        yield tmp
        os.replace(tmp, target)


def encode(frames, path):
    with _staged_video(path) as tmp:
        return _encode_frames(frames, tmp)


def _encode_frames(frames, tmp):
    with subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{FW}x{FH}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            "15360",
            tmp,
        ],
        stdin=subprocess.PIPE,
    ) as p:
        n = 0
        try:
            for fr in frames:
                frame = np.asarray(fr)
                if frame.shape != (FH, FW, 3) or frame.dtype != np.uint8:
                    raise ValueError(f"Frame {n} must have shape {(FH, FW, 3)} and dtype uint8")
                try:
                    p.stdin.write(np.ascontiguousarray(frame).tobytes())
                except BrokenPipeError as error:
                    raise RuntimeError(f"FFmpeg stopped accepting frames for {tmp}") from error
                n += 1
            try:
                p.stdin.close()
            except BrokenPipeError as error:
                raise RuntimeError(f"FFmpeg stopped accepting frames for {tmp}") from error
        except BaseException:
            p.kill()
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
            raise
    if p.returncode:
        raise RuntimeError(f"FFmpeg failed to encode {tmp} (exit {p.returncode})")
    return n


def concat(parts, out):
    """Keep FFmpeg list entries relative to the generated scene directory."""
    paths = [pathlib.Path(p).resolve() for p in parts]
    if not paths or any(p.parent != paths[0].parent for p in paths):
        raise ValueError("Provide scene files from one directory")
    if any("\n" in p.name or "\r" in p.name for p in paths):
        raise ValueError("Scene names cannot contain line breaks")
    # FFmpeg uses single quotes and a backslash outside a quote to escape it.
    with (
        _staged_video(out) as tmp,
        tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=paths[0].parent, delete_on_close=False
        ) as handle,
    ):
        manifest = pathlib.Path(handle.name)
        for part in paths:
            escaped = part.name.replace("'", "'\\''")
            handle.write(f"file '{escaped}'\n")
        handle.close()
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(manifest),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                tmp,
            ],
            check=True,
        )


def stills(path, times, tag):
    names = []
    for ts in times:
        o = SCN / f"{tag}_{ts:05.1f}.jpg"
        r = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-ss",
                str(ts),
                "-i",
                str(path),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(o),
            ],
            text=True,
        )
        r.check_returncode()
        names.append(str(o))
    return names
