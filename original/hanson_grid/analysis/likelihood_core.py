"""Retained quadrature inputs and analytic per-history q integrals.

For mu >= 10, the first positive q bin can miss rare low-count histories.
Only use its raw contribution within aggregate integrals. The public
analysis/fixed.py marks these individual estimates as unresolved.
"""

from pathlib import Path
from functools import cache
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]
Q_EDGES = np.array([0.0, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999, 0.9999999, 1.0])
MU_EDGES = 10.0 ** np.arange(-1.0, 11.0)
LN10 = np.log(10.0)
BINS = list(zip(Q_EDGES[:-1], Q_EDGES[1:], strict=True))
FUNCTIONS = BINS + [(0.0, 1.0), (0.9, 1.0)]


@cache
def metadata():
    return json.loads((ROOT / "history_metadata.json").read_text(encoding="utf-8"))


@cache
def histories():
    with np.load(ROOT / "launch_histograms.npz") as archive:
        return dict(archive)


@cache
def mean_curve():
    with np.load(ROOT / "mean_count_grid.npz") as mean:
        return PchipInterpolator(mean["log10_mu"], np.log(mean["expected_K"]))


def grid_nodes():
    return np.array([r["log10_mu"] for r in metadata()])


def expected_K(y):
    return np.exp(mean_curve()(y))


def log_g(k, a, b):
    n = np.asarray(k, dtype=float) + 1.0
    if a == 0.0:
        return n * np.log(b) - np.log(n) if b < 1.0 else -np.log(n)
    lb = np.log(b)
    return n * lb + np.log(-np.expm1(n * np.log(a / b))) - np.log(n)


def g(k, a, b):
    return np.exp(log_g(k, a, b))


def dg(k, a, b):
    n = np.asarray(k, dtype=float) + 1.0
    if a == 0.0 and b == 1.0:
        return -1 / n**2
    if a == 0:
        return g(k, a, b) * (np.log(b) - 1 / n)
    # Differentiate log(g) to avoid cancellation in narrow bins near q=1.
    x = n * np.log1p((b - a) / a)
    z = np.minimum(x, 700.0)
    offset = np.where(
        x < 0.02, -x / 2 + x**2 / 12 - x**4 / 720 + x**6 / 30240, z / np.expm1(z) - 1
    )
    return g(k, a, b) * (np.log(b) + offset / n)


@cache
def node_data():
    rows = []
    for row in metadata():
        y = row["log10_mu"]
        mu = row["mu"]
        ek = row["expected_K"]
        h = np.concatenate([histories()[f"y{y:.3f}_half{i}"] for i in [0, 1]])
        h = h[h[:, 0] > 0]
        k, n = h[:, 0].astype(float), h[:, 2].astype(float)
        plus = -np.expm1(-mu)
        m = ek / plus
        base = np.array([g(m, a, b) for a, b in FUNCTIONS])
        # Convexity makes each residual nonnegative.  Subtracting the known
        # mean K control removes the leading Monte Carlo fluctuation.
        derivatives = np.array([dg(m, a, b) for a, b in FUNCTIONS])
        vals = np.column_stack([g(k, a, b) for a, b in FUNCTIONS])
        residual = vals - base[None, :] - (k[:, None] - m) * derivatives[None, :]
        residual = np.maximum(residual, 0.0)
        conditional = base + (n[:, None] * residual).sum(axis=0) / n.sum()
        se = plus * np.sqrt(
            np.sum(n[:, None] * (residual - n @ residual / n.sum()) ** 2, axis=0)
            / max(n.sum() - 1, 1)
            / n.sum()
        )
        ratio = np.divide(conditional, base, out=np.ones_like(base), where=base > 1e-250)
        total = np.exp(-mu) * np.array([b - a for a, b in FUNCTIONS]) + plus * conditional
        np.testing.assert_allclose(total[:10].sum(), total[10], rtol=2e-12, atol=1e-15)
        rows.append(
            dict(
                log10_mu=y,
                mu=mu,
                mean_K=ek,
                K=k,
                n=n,
                m=m,
                ratio=ratio,
                conditional_base=base,
                residual=residual,
                integrated_q_kernel=total,
                se=se,
            )
        )
    return rows


class Integrands:
    def __init__(self, mask=None):
        rows = node_data()
        ratio = np.array([r["ratio"] for r in rows])
        nodes = grid_nodes()
        if mask is None:
            mask = np.ones(len(nodes), dtype=bool)
        self.curves = []
        for j in range(len(FUNCTIONS)):
            good = mask & np.array([r["conditional_base"][j] > 1e-250 for r in rows])
            self.curves.append(PchipInterpolator(nodes[good], np.log(ratio[good, j]), extrapolate=False))

    def __call__(self, y):
        yy = np.atleast_1d(y)
        mu = 10.0**yy
        p0 = np.exp(-mu)
        plus = -np.expm1(-mu)
        m = expected_K(yy) / plus
        # A ratio stops being measurable when its baseline underflows.
        # Hold its last fitted value instead of extrapolating a cubic in log space.
        logcorr = np.column_stack([c(np.clip(yy, c.x[0], c.x[-1])) for c in self.curves])
        logcorr = np.clip(logcorr, 0, 300)
        base = np.column_stack([log_g(m, a, b) for a, b in FUNCTIONS])
        cond = np.exp(np.clip(base + logcorr, -745, 700))
        cond[base + logcorr < -745] = 0.0
        return p0[:, None] * np.array([b - a for a, b in FUNCTIONS])[None, :] + plus[:, None] * cond


def quad_grid(order=16):
    # Split at every simulation node and every displayed mu-bin edge.
    knots = np.unique(np.r_[grid_nodes(), np.arange(-1, 11)])
    x, w = leggauss(order)
    ys = np.concatenate([a + (b - a) * (x + 1) / 2 for a, b in zip(knots[:-1], knots[1:], strict=True)])
    ws = np.concatenate([(b - a) * w / 2 for a, b in zip(knots[:-1], knots[1:], strict=True)])
    return ys, ws
