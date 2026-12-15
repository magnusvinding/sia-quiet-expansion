"""SIA probability q >= 0.9, marginal over uniform p, with Cook's gradual shape."""

from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.integrate import simpson
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr, roots_legendre
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parent
PRIORS = ("Log-uniform", "Soft cutoff")
EPS = {"Uniform": 1.0, "A": 0.01, "B": 0.001, "C": 0.0001}
FIXED_SPEEDS = (0.1, 0.5, 0.9)
LOG90 = np.log(0.9)
LN10 = np.log(10.0)
NS = np.arange(209)


@lru_cache(None)
def geometry_weights():
    with np.load(ROOT / "geometry.npz") as data:
        return data["w"], data["B"]


@lru_cache(None)
def jobs():
    return np.loadtxt(ROOT / "jobs.txt")


@lru_cache(None)
def speed_nodes():
    return np.r_[0.0, np.loadtxt(ROOT / "speeds.txt")]


def soft_primitive(y):
    z = 7 - np.asarray(y)
    return -z * ndtr(z) - np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)


def survival(y):
    y = np.clip(y, -1, 10)
    return np.stack(
        [(10 - y) / 11, (soft_primitive(10) - soft_primitive(y)) / (soft_primitive(10) - soft_primitive(-1))],
        axis=-1,
    )


def quadrature(order=12, step=0.125):
    edges = np.arange(-12.0, 10.0 + step / 2, step)
    z, w = roots_legendre(order)
    y = (edges[:-1, None] + step * (1 + z) / 2).ravel()
    dmu = 10**y * LN10 * np.tile(w * step / 2, len(edges) - 1)
    return y, dmu[:, None] * survival(y)


def mean_k(mu, v):
    GEOM_W, GEOM_B = geometry_weights()
    x = np.asarray(mu)
    return x * (np.exp(-x[..., None] * (v**3 * GEOM_B)) @ GEOM_W)


def g(k):
    n = np.asarray(k) + 1.0
    return np.stack([1 / n, np.exp(LOG90 * n) / n], axis=-1)


def g_prime(k):
    n = np.asarray(k) + 1.0
    return np.stack([-1 / n**2, np.exp(LOG90 * n) / n * (LOG90 - 1 / n)], axis=-1)


def poisson_kernels(mu):
    return np.stack([-np.expm1(-mu) / mu, np.exp(-0.1 * mu) * (-np.expm1(-0.9 * mu)) / mu], axis=-1)


@lru_cache(maxsize=1)
def fixed_sums():
    arrays = []
    for i in range(4):
        path = ROOT / "fixed_runs" / f"batch-{i}.csv"
        d = pd.read_csv(path).sort_values(["n", "v"])
        arrays.append(
            d[["trials", "sum_k", "sum_all", "sum_low"]].to_numpy().reshape(208, len(speed_nodes()) - 1, 4)
        )
    return np.stack(arrays)


def fixed_kernels(idx, batch):
    GEOM_W, GEOM_B = geometry_weights()
    v = speed_nodes()[idx + 1]
    a = fixed_sums()[:, :, idx, :]
    raw = a.sum(axis=0) if batch is None else a[batch]
    n = NS[1:]
    m = n * (np.exp((n[:, None] - 1) * np.log1p(-(v**3) * GEOM_B)) @ GEOM_W)
    # Clear the linear term in fluctuations about the analytically known mean.
    corrected = raw[:, 2:] / raw[:, [0]] - (raw[:, 1] / raw[:, 0] - m)[:, None] * g_prime(m)
    return np.vstack([g(0.0), corrected])


@lru_cache(maxsize=None)
def counts(i):
    row = jobs()[i]
    k = np.fromfile(ROOT / "direct_runs" / f"{i:03d}.bin", dtype=np.int32)
    return k.reshape(4, int(row[-2]))


def spatial_nodes(v, batch, thin=False):
    out = []
    main_count = int((ROOT / "main_count.txt").read_text(encoding="utf-8"))
    for r in jobs()[:main_count]:
        i = int(r[0])
        speed, y, mu, m = r[1:5]
        if speed != v or y <= 2 or (thin and abs(2 * y - round(2 * y)) > 1e-9):
            continue
        k = counts(i).ravel() if batch is None else counts(i)[batch]
        delta = k - m
        coeff = np.mean(delta**2 / (k + 1.0))
        lower = np.exp(LOG90 * (k + 1.0)) / (k + 1.0)
        low = lower.mean() - g_prime(m)[1] * delta.mean()
        out.append((y, coeff, max(low, 1e-300)))
    return np.asarray(sorted(out))


class Evaluator:
    def __init__(self, y):
        self.y = y
        self.mu = 10**y
        self.lo = y <= 2
        self.hi = ~self.lo
        self.pois = poisson.pmf(NS[None, :], self.mu[self.lo, None])
        self.anchors = poisson.pmf(NS, 100.0)
        self.means = {v: mean_k(self.mu[self.hi], v) for v in speed_nodes()[1:]}

    def kernels(self, iv, batch=None, tail=2.0, thin=False):
        v = speed_nodes()[iv]
        if v == 0:
            return poisson_kernels(self.mu)
        summary = fixed_kernels(iv - 1, batch)
        ua, la = self.anchors @ summary
        m0 = mean_k(100.0, v)
        nodes = spatial_nodes(v, batch, thin)
        ys = np.r_[2.0, nodes[:, 0]]
        coeffs = np.r_[(ua - 1 / (m0 + 1)) * (m0 + 1) ** 2, nodes[:, 1]]
        lows = np.r_[la, nodes[:, 2]]
        hi = self.y[self.hi]
        m = self.means[v]
        # Continue the measured inverse-count correction smoothly past the final
        # direct node. Its fractional contribution to U is c/(1+E[K]).
        within = np.clip(hi, 2, ys[-1])
        coeff = PchipInterpolator(ys, coeffs)(within)
        d = np.maximum(hi - ys[-1], 0)
        coeff = np.where(d > 0, tail + (coeffs[-1] - tail) * np.exp(-d), coeff)
        allq = (1 + coeff / (m + 1)) / (m + 1)
        low = np.exp(PchipInterpolator(ys, np.log(np.maximum(lows, 1e-300)))(within))
        # By the last simulation node the lower-q mass is below numerical
        # relevance. Check that condition explicitly before truncating it.
        if not (lows[-1] < 1e-100):
            raise ValueError("The lowest tail probability exceeds the integration cutoff")
        low[d > 0] = 0.0
        ans = np.empty((len(self.y), 2))
        ans[self.lo] = self.pois @ summary
        ans[self.hi, 0] = allq
        ans[self.hi, 1] = low
        return ans


def evaluate(evaluator, weights, batch=None, tail=2.0, thin=False):
    # For kernel F, integrating mu0*F(p*mu0) dp first leaves
    # integral F(mu) Pr(mu0>=mu) dmu from 0 to the upper prior limit.
    result = []
    for j in range(len(speed_nodes())):
        kernels = evaluator.kernels(j, batch, tail, thin)
        result.append(weights.T @ kernels)
    return np.array(result)


def make_table(by_speed, z0, speed_mask=None, method="pchip"):
    if speed_mask is None:
        speed_mask = np.ones(len(speed_nodes()), dtype=bool)
    speeds = speed_nodes()[speed_mask]
    a = by_speed[speed_mask]
    if method == "pchip":
        averaged = PchipInterpolator(speeds, a, axis=0).integrate(0.0, 1.0)
    elif method == "simpson":
        averaged = simpson(a, x=speeds, axis=0)
    else:
        raise ValueError(method)
    w = [by_speed[np.flatnonzero(speed_nodes() == v)[0]] for v in FIXED_SPEEDS] + [averaged]
    p = np.zeros((2, 4, 4))
    for i in range(2):
        for j, eps in enumerate(EPS.values()):
            for s, row in enumerate(w):
                allq, low = row[i]
                p[i, j, s] = 100 * eps * (allq - low) / ((1 - eps) * z0[i] + eps * allq)
    return p


def as_frame(a):
    return pd.DataFrame(
        [[prior, qp, *a[i, j]] for i, prior in enumerate(PRIORS) for j, qp in enumerate(EPS)],
        columns=["Prior over μ₀", "Prior over q", "v = 0.1", "v = 0.5", "v = 0.9", "Uniform v"],
    )


def main():
    y, w = quadrature()
    e = Evaluator(y)
    z0 = w.T @ np.exp(-e.mu)
    b = evaluate(e, w)
    p = make_table(b, z0)
    as_frame(p).to_csv(ROOT / "Cook-speed-posterior.csv", index=False)
    by = []
    for i, v in enumerate(speed_nodes()):
        for j, prior in enumerate(PRIORS):
            by.append((v, prior, z0[j], *b[i, j]))
    pd.DataFrame(
        by, columns=["speed", "mu0_prior", "q0_weight", "uniform_q_weight", "q_below_0.9_weight"]
    ).to_csv(ROOT / "speed-weights.csv", index=False)
    print(as_frame(p).to_string(index=False))
    return y, w, e, z0, b, p


if __name__ == "__main__":
    # Redirected tables include Greek letters and subscripts.
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    main()
