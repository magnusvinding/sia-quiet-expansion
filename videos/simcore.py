"""Shared pieces for the emergence-rate and same-universe videos: cosmology, emergence shape, drawing helpers, encoding."""
import os, pathlib, subprocess, ctypes, tempfile
import numpy as np
from scipy.integrate import cumulative_trapezoid
from PIL import ImageFont
import cv2

cv2.setNumThreads(2)
WORK = pathlib.Path(__file__).resolve().parent
LIB = WORK / "lib"
OUT = WORK / "out"
SCN = WORK / "scenes"
for d_ in (LIB, OUT, SCN):
    d_.mkdir(exist_ok=True)

# ---------- cosmology: flat LCDM with the Planck 2018 values used in the post ----------
H0 = 67.4 / 977.7922216807891          # 1/Gyr
Om, Orad = 0.315, 9.2e-5
OL = 1.0 - Om - Orad
_a = np.concatenate([[0.0], np.logspace(-10, np.log10(1.6), 200001)])
_E = np.sqrt(Orad + Om * _a + OL * _a**4)
_t = cumulative_trapezoid(_a / (H0 * _E), _a, initial=0.0)
_eta = cumulative_trapezoid(1.0 / (H0 * _E), _a, initial=0.0)
t0 = float(np.interp(1.0, _a, _t))
eta_of_t = lambda t: np.interp(t, _t, _eta)
T_START = 5.0
TT = t0 - T_START
H_total = TT / 6.0
U5 = float(eta_of_t(T_START))
h_of_t = lambda t: np.clip((np.asarray(t) - T_START) / TT, 0, None) ** 5

tau = np.concatenate([[0.0], np.logspace(-4, np.log10(TT), 20000)])
tg = T_START + tau
tg[-1] = t0
hg = h_of_t(tg)
ug = eta_of_t(tg) - U5                 # conformal time since 5 Gyr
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
    return dict(A=A, K=float(np.trapezoid(dens * cone_vol(dim), tg)), n_launch=float(np.trapezoid(dens, tg)),
                claimed=float(1 - np.exp(-A * G[-1])))


def build(name):
    """compile lib/<name>.c into lib/lib<name>.so and load it"""
    so = LIB / f"lib{name}.so"
    # The two sweep workers can start together. Publish only a complete library.
    with tempfile.TemporaryDirectory(dir=LIB) as tmp:
        built = pathlib.Path(tmp) / so.name
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(built),
                        str(LIB / f"{name}.c"), "-lm"], check=True)
        os.replace(built, so)
    return ctypes.CDLL(str(so))


dp = ctypes.POINTER(ctypes.c_double)
ip = ctypes.POINTER(ctypes.c_int)
bp = ctypes.POINTER(ctypes.c_ubyte)
fp = ctypes.POINTER(ctypes.c_float)
cptr = lambda a, T: a.ctypes.data_as(T)

# ---------- drawing ----------
FW, FH, FPS = 1920, 1080, 30
FONT_DIR = os.path.join(os.environ.get("INTER_FONT_DIR", "/usr/share/fonts/opentype/inter"), "")
_fc = {}


def F(size, w="Regular"):
    if (size, w) not in _fc:
        _fc[(size, w)] = ImageFont.truetype(FONT_DIR + f"Inter-{w}.otf", size)
    return _fc[(size, w)]


C = dict(bg=(252, 252, 252), ink=(30, 30, 30), ink2=(88, 88, 84), quiet=(181, 213, 241), quiet_edge=(61, 133, 206),
         grabby=(242, 162, 125), grabby_edge=(217, 90, 38), light=(232, 104, 52), dot=(28, 88, 160),
         frame=(196, 196, 186), white=(255, 255, 255))
f32 = lambda c: np.array(c, np.float32)
mix = lambda c, a, bg=C['bg']: tuple(int(round(b + (x - b) * a)) for x, b in zip(c, bg))


def sig(x, n=2):
    if x == 0:
        return 0.0
    return round(x, -int(np.floor(np.log10(abs(x)))) + (n - 1))


# ---------- encoding ----------
def encode(frames, path):
    tmp = str(path) + ".part.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                          "-video_track_timescale", "15360", tmp], stdin=subprocess.PIPE)
    n = 0
    for fr in frames:
        p.stdin.write(np.ascontiguousarray(fr).tobytes())
        n += 1
    p.stdin.close()
    assert p.wait() == 0
    os.replace(tmp, path)
    return n


def concat(parts, out):
    lst = SCN / "concat.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    tmp = str(out) + ".part.mp4"
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                        "-movflags", "+faststart", tmp], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    os.replace(tmp, out)


def stills(path, times, tag):
    names = []
    for ts in times:
        o = SCN / f"{tag}_{ts:05.1f}.jpg"
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(ts), "-i", str(path), "-frames:v", "1", "-q:v", "3", str(o)],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        names.append(str(o))
    return names
