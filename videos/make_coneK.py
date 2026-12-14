"""Monte Carlo samples of K for the charts in “Turning up the emergence rate”.

K is the number of actual expansion launches in the past light cone of a potential observer today, in the 3D model with
expansion speed v = 0.5. For each emergence level mu (29 values from 0.1 to 10^6, a quarter-decade apart) the script draws
many independent histories: a Poisson number of would-be launches with mean mu, placed in the observer's past light cone
with density proportional to h(t), and kept as actual launches unless an earlier actual launch has already reached them.

Usage: python3 make_coneK.py [output.npz] [fraction of the realization counts, default 1]
The default output goes to out/. The file shipped with the code, coneK_3d_v05.npz, was made this way with different random seeds, so a new run gives
statistically equivalent samples, not identical ones. Above mu = 10^6 the video uses the exact mean of K with a fitted
spread (FANO_HI in emergence_rate.py) instead of samples.
"""
import ctypes
import sys
import time

import numpy as np
from scipy.integrate import cumulative_trapezoid

from simcore import OUT, build, cone_vol, cptr, dp, hg, ip, launch_stats, tg, u0, ug

V = 0.5
COUNTS = [(-1.00, 1.50, 400000), (1.75, 2.50, 100000), (2.75, 3.50, 10000), (3.75, 4.50, 1500), (4.75, 5.50, 200), (5.75, 6.00, 40)]
LMU = np.round(np.arange(-1, 6.0001, 0.25), 2)

lc = build("conemc")
lc.cone_mc.argtypes = [ctypes.c_int, ctypes.c_int, ip, ctypes.c_uint64, ctypes.c_int, dp, ctypes.c_double, ctypes.c_double, ip]
# launch times in the past light cone have density proportional to h(t) times the volume of the cone at that time
_cdf = cumulative_trapezoid(hg * cone_vol(3), tg, initial=0.0)
_cdf /= _cdf[-1]
UINV = np.ascontiguousarray(np.interp(np.linspace(0, 1, 400001), _cdf, ug))


def cone_K(lmu, nreal, seed):
    rng = np.random.default_rng(seed)
    N = np.ascontiguousarray(rng.poisson(10.0 ** lmu, nreal).astype(np.int32))
    K = np.zeros(nreal, dtype=np.int32)
    assert lc.cone_mc(3, nreal, cptr(N, ip), seed * 7919 + 13, len(UINV), cptr(UINV, dp), u0, V, cptr(K, ip)) == 0
    return K


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else str(OUT / "coneK_3d_v05.npz")
    frac = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    res = {}
    for k, l in enumerate(LMU):
        n = next(c for lo, hi, c in COUNTS if lo - 1e-9 <= l <= hi + 1e-9)
        n = max(20, int(round(n * frac)))
        t1 = time.time()
        res[f"lmu_{l:+.2f}"] = cone_K(float(l), n, 1000 + k)
        K = res[f"lmu_{l:+.2f}"]
        print(f"mu = 10^{l:+.2f}: {n} histories, mean K {K.mean():.4g} (exact {launch_stats(10.0 ** l)['K']:.4g}), {time.time() - t1:.1f}s", flush=True)
    np.savez_compressed(out, **res)
    print("written:", out)
