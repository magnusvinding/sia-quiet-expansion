"""Integrate the four priors, preserve small outcomes, and compute conditional CDFs."""

import json
from pathlib import Path
import tempfile
from functools import lru_cache
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parent


@lru_cache(None)
def geometry():
    with np.load(ROOT / "geometry.npz") as archive:
        return dict(archive)


def parameters():
    data = geometry()
    return data["t"][-1], float(data["S"]), float(data["H"])


STELLAR_DENSITY = 172931.3073611864
LN10 = np.log(10)
P05 = np.array([0.05, 0.50, 0.95])
QPRIORS = {"Uniform": 1.0, "A": 0.01, "B": 0.001, "C": 0.0001}
PRIORS = ["Log-uniform", "Soft cutoff"]


def primitive(x):
    return x * ndtr(x) + np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


SOFT_NORM = primitive(8) - primitive(-3)
LOG_GRID = np.linspace(-1, 10, 65537)
SOFT_TAIL = (primitive(7 - LOG_GRID) - primitive(-3)) / SOFT_NORM


def masses(mu):
    y = np.log10(mu)
    lower = np.maximum(-1.0, y)
    a0 = (10.0 - lower) / 11
    b0 = (primitive(7.0 - lower) - primitive(-3)) / SOFT_NORM
    l0 = 10.0 ** (y - lower)
    b = 10.0 ** (y - 10.0)
    a1 = (l0 - b) / (11 * LN10)
    integ = np.exp(LN10 * (y - 7) + LN10 * LN10 / 2) * (ndtr(7 - LN10 - lower) - ndtr(-3 - LN10))
    b1 = (l0 * ndtr(7 - lower) - b * ndtr(-3) - integ) / (SOFT_NORM * LN10)
    return ((a0, a1), (b0, b1))


@lru_cache(None)
def exact_zero(j):
    def prior(y):
        return 1 / 11 if j == 0 else ndtr(7 - y) / SOFT_NORM

    def integral(fun):
        return quad(lambda y: prior(y) * fun(10.0**y), -1, 10, epsabs=2e-14)[0]

    return np.array(
        [
            integral(lambda m: -np.expm1(-m)),
            integral(lambda m: (-np.expm1(-m) - m * np.exp(-m)) / m),
            integral(lambda m: m * np.exp(-m)),
        ]
    )


# Histogram x-coordinates are log10 for positive scale quantities, in Gyr for dates.
bins = 40000


@lru_cache(None)
def histogram_specs():
    G = geometry()
    T0 = G["t"][-1]
    # New runs record the range in geometry.npz. Keep the standalone Cook default
    # for legacy geometry. Exports read saved percentiles, not legacy age histograms.
    age_max_gyr = float(G.get("age_max_gyr", max(8.8, float(T0 - G["t"][0]) + 0.005)))
    age_axis = (0, age_max_gyr, False)
    return [
        (-12, 4, True),
        (-1, 10.5, True),
        (float(G["t"][0]), 13.8, False),
        age_axis,
        (-9, 8.5, True),
        age_axis,
        (-15, 11, True),
        (-6, 4.2, True),
    ]


labels = [
    "Civilizations at our stage per Milky Way stellar mass to date",
    "Quiet expansion origins in our past light cone",
    "Median launch date in our past light cone",
    "Age of the expansion that enveloped us",
    "Stellar mass per territory",
    "Time since our location was enveloped",
    "Civilizations at our stage arisen per quiet territory to date",
    "Distance to the origin of the expansion that enveloped us",
]
units = [
    "civilizations per Milky Way stellar-mass equivalent",
    "origins",
    "Gyr after Big Bang",
    "Gyr",
    "Milky Way stellar-mass equivalents",
    "Gyr",
    "civilizations",
    "million light-years, comoving",
]


def histogram(x, w, i):
    if not (np.isfinite(x).all() and np.isfinite(w).all()):
        raise ValueError(f"Nonfinite histogram input for {labels[i]}")
    lo, hi, log = histogram_specs()[i]
    if log:
        x = np.log10(np.maximum(1.0e-35, x))
    idx = np.clip(np.floor((x - lo) * bins / (hi - lo)).astype(int), 0, bins - 1)
    return np.bincount(idx, weights=w, minlength=bins)


def quantile(hist, i, p=P05):
    lo, hi, log = histogram_specs()[i]
    cum = np.r_[0.0, np.cumsum(hist)]
    cum /= cum[-1]
    # A finite-sample control correction can have either sign. This removes
    # nonmonotonic jumps far in the tails, which do not affect the central quantiles.
    x = np.interp(p, np.maximum.accumulate(cum), np.linspace(lo, hi, bins + 1))
    return 10.0**x if log else x


def batch(path):
    G = geometry()
    T0, S, H = parameters()
    rows = np.fromfile(path, dtype="<f8").reshape(-1, 11)
    if not np.isfinite(rows).all():
        raise ValueError(f"Nonfinite spatial estimate in {path}")
    mu, v, r0, U, O, I, birth, arrival, distance, r, ref = rows.T
    if (mu <= 0).any() or (v <= 0).any():
        raise ValueError("Spatial integration requires positive abundance and speed")
    z = mu * v**3
    lz = np.log10(z)
    fr = np.exp(np.interp(lz, G["gz"], np.log(G["f"])))
    survive = np.exp(np.interp(lz, G["gz"], np.log(G["D"])))
    claimed = np.exp(np.interp(lz, G["gz"], np.log(G["claimed"])))
    t_med = np.interp(lz, G["gz"], G["med"])
    t_birth = np.interp(birth, G["u"], G["t"])
    t_arr = np.interp(arrival, G["u"], G["t"])
    if not (np.all(t_arr + 1e-10 >= t_birth)):
        raise ValueError("Arrival precedes birth")
    mean_count = mu * fr
    mean_mass = STELLAR_DENSITY * S * (-np.expm1(-z)) / (mu * survive)
    moments = []
    hists = []
    n = len(mu)
    for j, (a0, a1) in enumerate(masses(mu)):
        lower = np.maximum(-1, np.log10(mu))
        y0 = (
            lower + r0 * (10 - lower) if j == 0 else np.interp((1 - r0) * a0, SOFT_TAIL[::-1], LOG_GRID[::-1])
        )
        mu0 = 10.0**y0
        if not (np.min(mu0 / mu) > 0.99999997):
            raise ValueError("Inferred underlying abundance is below launch abundance")
        w = (U - O) * a0 / n
        hw = I * a0 / n
        values = [
            mu0 * H / (S * STELLAR_DENSITY),
            mean_count,
            t_med,
            T0 - t_birth,
            mean_mass,
            T0 - t_arr,
            (mu0 / mu) * claimed / survive,
            distance * 1000,
        ]
        hists.append(
            np.stack([histogram(value, hw if i in (3, 5, 7) else w, i) for i, value in enumerate(values)])
        )
        moments.append(
            [
                np.mean(arr)
                for arr in (U * a0, U * a1, O * a0, O * a1, I * a0, I * a1, U * a0 * (r <= 0.1), ref * a0)
            ]
        )
    return np.array(moments), np.array(hists)


def scenarios(j, vec):
    U, Up, O, Op = vec[:4]
    Z, Zp, Zc = exact_zero(j)
    rows = []
    for eps in QPRIORS.values():
        den = eps * U + (1 - eps) * Z
        I = eps * (U - O)
        Ip = eps * (Up - Op)
        outside = eps * O + (1 - eps) * Z
        outside_p = eps * Op + (1 - eps) * Zp
        f1 = np.array([I, eps * (O - Z), Z - Zc, Zc]) / den
        f2 = np.array([I - Ip, Ip, outside - outside_p, outside_p]) / den
        if not (np.min(f1) > 0 and np.min(f2) > 0 and abs(f1.sum() - 1) < 1e-12 and abs(f2.sum() - 1) < 1e-12):
            raise ValueError("Outcome probabilities must be positive and sum to one")
        rows.append(np.r_[f1 * 100, f2 * 100, 100 * eps * vec[6] / den])
    return np.array(rows)


def checked_batches():
    """Only use the exact sample size, model inputs and files from a completed run."""
    from run_posterior import DRAWS, PLAN, digest

    if not PLAN.is_file():
        raise ValueError("Missing draws/schedule.json. Run run_posterior.py before summarizing.")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    model = digest(ROOT / "geometry.npz")
    if plan["inputs"]["geometry.npz"] != model or len(plan["batches"]) < 8:
        raise ValueError("Incomplete simulation or incompatible geometry")
    source = digest(Path(__file__))
    batches = []
    for i, record in enumerate(plan["batches"]):
        path = DRAWS / f"batch-{i:03d}.bin"
        if path.stat().st_size != 2**plan["power"] * 11 * 8 or digest(path) != record["sha256"]:
            raise ValueError(f"Batch does not match the simulation schedule: {path.name}")
        batches.append((path, ":".join([record["sha256"], model, source])))
    return batches


def load_batch(path: Path, signature: str, out: Path) -> tuple[np.ndarray, np.ndarray]:
    """Reuse a histogram only for identical data, geometry and analysis code."""
    save = out / (path.stem + ".npz")
    if save.exists():
        with np.load(save) as cached:
            if cached.get("signature") == signature:
                return cached["mom"], cached["hist"]
    m, h = batch(path)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / save.name
        np.savez_compressed(staged, hist=h, mom=m, signature=signature)
        staged.replace(save)
    return m, h


def main():
    draws = checked_batches()
    out = ROOT / "intermediates"
    out.mkdir(exist_ok=True)
    mom = []
    bygroup = np.zeros((8, 2, 8, bins))

    for k, (path, signature) in enumerate(draws):
        m, h = load_batch(path, signature, out)
        bygroup[k % 8] += h
        mom.append(m)
    mom = np.array(mom)
    ms = mom.mean(axis=0)
    meansh = bygroup.sum(axis=0) / len(draws)
    stats = np.array([[quantile(row, i) for i, row in enumerate(hp)] for hp in meansh])
    posterior = np.array([scenarios(j, ms[j]) for j in range(2)])
    pb = np.array([[scenarios(j, m[j]) for j in range(2)] for m in mom])
    qb = np.array([[[quantile(row, i) for i, row in enumerate(hp)] for hp in h] for h in bygroup])
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        summary = Path(tmp) / "summary.npz"
        np.savez(
            summary,
            mom=mom,
            hist=meansh,
            group_hist=bygroup,
            quantiles=stats,
            posterior=posterior,
            p_se=pb.std(axis=0, ddof=1) / np.sqrt(len(pb)),
            q_se=qb.std(axis=0, ddof=1) / np.sqrt(len(qb)),
        )
        # Only equal-sized groups support the delete-one-group estimate.
        # Retire an earlier run's groups before making the new summary visible.
        groups = ROOT / "proxy_groups.npz"
        if len(draws) % len(bygroup) == 0:
            from quantile_inversion import save_groups
            staged = Path(tmp) / groups.name
            save_groups(staged, bygroup, stats, histogram_specs())
            staged.replace(groups)
        elif groups.exists():
            groups.replace(out / "previous_proxy_groups.npz")
        summary.replace(ROOT / summary.name)
    for j, prior in enumerate(PRIORS):
        print(prior, "figures 1 and 2, q>=.9; rows Uniform,A,B,C")
        print(posterior[j].round(6))
        print("first-controller integral vs U-O, relative", ms[j, 4] / (ms[j, 0] - ms[j, 2]) - 1)
        print("inside-conditional model/host percentiles")
        print(stats[j].round(4))
    print(
        "randomized runs",
        len(draws),
        "max probability s.e. (points)",
        np.max(pb.std(axis=0, ddof=1) / np.sqrt(len(pb))),
    )


if __name__ == "__main__":
    main()
