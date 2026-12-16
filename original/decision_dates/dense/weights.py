"""Integrate the independent-launch selection for a dense set of observer dates.

Use the same count measure as selection.all_weights(...)[1][:,:,1].
For Z~Gamma(n+1,1) and R the ratio of past cone exposure to today's,
W_n = cell/(n+1) E[expander_tail(log10(Z/R))].
Perform quadrature on standardized log Z, independently of the archived
inverse-gamma CDF method. The part under the lower prior cutoff is analytic.
"""

from functools import lru_cache
import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
from scipy.special import roots_legendre, gammainc, gammaln, betaln
from cones import SOURCE  # noqa: F401  (adds the parent calculation to the import path)
import selection as sel
from abundance import count_grid

LN10 = np.log(10.0)


@lru_cache(maxsize=32)
def rule(order):
    z, w = roots_legendre(order)
    return (z + 1) / 2, w / 2


def log_normalizer(k):
    # log of the standardized log-Gamma density at its mode.
    x = k**-1
    stir = -0.5 * np.log(2 * np.pi) - x * (
        1 / 12 - x * x * (1 / 360 - x * x * (1 / 1260 - x * x * (1 / 1680 - x * x / 1188)))
    )
    return np.where(k >= 16, stir, (k - 0.5) * np.log(k) - k - gammaln(k))


def coefficients(ratio, order=56, discrete=8192):
    n, cell = count_grid(ratio, discrete)
    k = n + 1.0
    root = np.sqrt(k)
    x0 = np.log10(k / ratio)
    lo = (-1.0 - x0) * LN10 * root
    hi = (10.0 - x0) * LN10 * root
    # z=exp(u/sqrt(k))*k. On the lower tail expander_tail is linear in z.
    lower = ratio * 0.1
    result = (k / lower * gammainc(k + 1, lower))[:, None] * sel.expander_tail(-1)
    norm = log_normalizer(k)

    def interval(mask, edge1, edge2, deg):
        nodes, w = rule(deg)
        ii = np.flatnonzero(mask & (hi > edge1) & (lo < edge2))
        if not len(ii):
            return
        a = np.maximum(lo[ii], edge1)
        span = np.minimum(hi[ii], edge2) - a
        z = (a[:, None] + span[:, None] * nodes) / root[ii, None]
        # Use expm1 near the mode, to avoid subtracting two order-one numbers.
        density = np.exp(norm[ii, None] + k[ii, None] * (z - np.expm1(z)))
        tails = sel.expander_tail(np.minimum(10.0, x0[ii, None] + z / LN10))
        result[ii] += span[:, None] * np.einsum("ij,ijk,j->ik", density, tails, w)

    edges = (-50.0, -30.0, -17.0, -11.0, -6.0, -2.0, 2.0, 6.0, 10.0)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        interval(k < 32, a, b, max(16, order // 3))
    interval(k >= 32, -13.0, 10.0, order)

    # Independent check of every log-uniform coefficient via integration
    # by parts. The primitive of GammaP(k+1,x)/x^2 is
    # GammaP(k,x)/k - GammaP(k+1,x)/x.
    def primitive(x):
        return gammainc(k, x) - k / x * gammainc(k + 1.0, x)

    broad = (primitive(ratio * 1e10) - primitive(lower)) / (11 * LN10)
    if np.max(abs(result[:, 0] - broad)) > 2e-10:
        raise ArithmeticError(("Log-uniform check", ratio, np.max(abs(result[:, 0] - broad))))
    exact0 = sel.expander_empty_weight(ratio)
    np.testing.assert_allclose(result[0], exact0, rtol=3e-7, atol=2e-14)
    result[0] = exact0
    if not np.all(np.isfinite(result)) or np.min(result) < -1.0e-14:
        raise ArithmeticError("Unusable coefficients")
    # Uniform speed conditional on an unreached site.
    outside = np.exp(betaln(1.0 / 3, k)) / 3.0
    return n, result * (cell * outside / k)[:, None]
