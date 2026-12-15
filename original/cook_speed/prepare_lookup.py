"""Rebuild the original gradual-Cook inverse time CDFs used by the spatial sampler."""

from pathlib import Path
import numpy as np

from scipy.interpolate import PchipInterpolator
from scipy.integrate import cumulative_simpson


ROOT = Path(__file__).resolve().parent


def main():
    from rates import load_rate

    t, a, u, h, R, m, F, S, tau = load_rate()
    B = 512
    # Quantiles of both the observer cone process (F) and the spatially homogeneous local rate (G).
    # The right half is looked up in survival probability to resolve the present endpoint.
    s = 0.5 * u
    G = cumulative_simpson(h, x=t, initial=0) / S
    pq = np.concatenate([np.ldexp(1 + np.arange(B) / B, e) for e in range(-72, -1)] + [np.array([0.5])])
    extra = []
    for c, density in [(F, m), (G / G[-1], h)]:
        surv = cumulative_simpson(density[::-1], x=-t[::-1], initial=0)[::-1]
        surv = surv / surv[0]
        for x, y in ((c, s), (surv[::-1], s[::-1])):
            keep = np.r_[True, np.diff(x) > 0]
            extra.append(PchipInterpolator(x[keep], y[keep])(pq))
    forward_s = np.linspace(0.0, s[-1], len(s))
    forward_G = PchipInterpolator(s, G / G[-1])(forward_s)
    np.r_[R[0], s[-1], G[-1], len(forward_s), *extra, forward_G].astype("float64").tofile(
        ROOT / "inverse.bin"
    )


if __name__ == "__main__":
    main()
