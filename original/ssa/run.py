"""Calculate SSA posteriors for quiet expansion using the essay's common-speed model."""
import argparse
import csv
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache, partial
from pathlib import Path

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
from scipy.integrate import cumulative_simpson, solve_ivp
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.special import hyp1f1, ndtr, roots_legendre
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from analysis.common import LN10, MAIN, PRIORS, Q_PRIORS, ROOT, SOFT_NORM, compile_sampler, executable_path
from analysis.paths import is_protected
from model import geometry
from model.shapes import BY_KEY, raw

P_MODES = ("uniform", "one")
SPEED_MODES = ("uniform", "half")
METRICS = (
    "evidence", "q_ge_0.9", "inside_quiet", "we_expand", "p_le_0.1",
    "mu0_le_10", "mu0_le_1", "v_gt_0.5",
)


def tail_moment(k, lower, soft):
    """Integral of 10^(-k x) against the prior on x = log10(mu0), x >= lower."""
    a = k * LN10
    lo = np.clip(lower, -1., 10.)
    if not soft:
        return np.exp(-a * lo) * (-np.expm1(-a * (10. - lo))) / (a * 11.)
    boundary = np.exp(-a * lo) * ndtr(7. - lo) - np.exp(-a * 10.) * ndtr(-3.)
    gauss = np.exp(-7. * a + a * a / 2) * (ndtr(7. - lo - a) - ndtr(-3. - a))
    return np.maximum(0., (boundary - gauss) / (a * SOFT_NORM))


def prior_factors(mu, soft, p_mode):
    """Densities in dmu, including conditional moments and parameter indicators."""
    x = np.log10(mu)
    if p_mode == "one":
        density = (ndtr(7. - x) / SOFT_NORM if soft else 1. / 11.) / (LN10 * mu)
        density = np.where((x >= -1.) & (x <= 10.), density, 0.)
        return density, density, 0. * mu, density * (x <= 1.), density * (x <= 0.)
    density = tail_moment(1, x, soft)
    mean_p = mu * tail_moment(2, x, soft)
    low_p = tail_moment(1, x + 1., soft)
    low_abundance = np.maximum(0., density - tail_moment(1, np.maximum(x, 1.), soft))
    very_low_abundance = np.maximum(0., density - tail_moment(1, np.maximum(x, 0.), soft))
    return density, mean_p, low_p, low_abundance, very_low_abundance


def horizons(key):
    if key == "hanson":
        return {"through_20_Gyr": 20., "through_50_Gyr": 50.}
    return {"all_dates": 240.}


def survival_table(key, end, today, node_count=None, *, logz=None):
    """Time-weighted unclaimed fraction B(z), z = mu v³, for equal comoving volumes."""
    shape = BY_KEY[key]
    start = shape.start
    # Composite Simpson quadrature uses an odd number of equally spaced nodes.
    n = node_count or 2 * int(np.ceil((end - start) / .006)) + 1
    t = np.linspace(start, end, n)
    scale, age, _ = geometry.cosmology(65537)
    a0 = PchipInterpolator(age, scale)(start)

    def hubble(_, loga):
        x = np.exp(-loga)
        return geometry.H0 * np.sqrt(geometry.OL + geometry.OM * x**3 + geometry.OR * x**4)

    loga = solve_ivp(hubble, (start, end), [np.log(a0)], method="DOP853",
                     t_eval=t, rtol=2e-12, atol=2e-14).y[0]
    h = np.maximum(0., raw(t, shape) / raw(today, shape)[0])
    integrated_h = cumulative_simpson(h, x=t, initial=0.)
    moment = integrated_h
    for k in (1, 2, 3):
        moment = cumulative_simpson(k * moment * np.exp(-loga), x=t, initial=0.)
    today_cone = float(PchipInterpolator(t, moment)(today))
    clock = np.maximum(0., moment / today_cone)
    weights = np.ones(n)
    weights[1:-1:2] = 4.
    weights[2:-1:2] = 2.
    weights *= h
    weights /= weights.sum()
    if logz is None:
        logz = np.linspace(-19., 10., 4641)
    survival = np.concatenate([
        np.exp(-10.**x[:, None] * clock) @ weights for x in np.array_split(logz, 400)
    ])
    return logz, np.log(survival), float(integrated_h[-1]), geometry.FOUR_PI_3 * today_cone


def prepare(work, key):
    """Prepare the common spatial geometry and the supplementary across-date integrals."""
    lookup.cache_clear()
    folder = work / key
    info = geometry.prepare(BY_KEY[key], folder)
    for label, horizon in horizons(key).items():
        x, log_b, total, cone = survival_table(key, horizon, info["t0"])
        if not (abs(cone / info["S"] - 1.) < 3e-7):
            raise ValueError("Survival cone differs from reference geometry")
        if not (np.all(np.diff(log_b) < 1e-12) and np.min(log_b) > -700):
            raise ValueError("Invalid survival function")
        np.savez(folder / (label + ".npz"), x=x, logB=log_b, total_h=total, S=cone)
    return info


@lru_cache(maxsize=8)
def lookup(folder, label):
    with np.load(folder / (label + ".npz")) as data:
        return CubicSpline(data["x"], data["logB"])


def unclaimed(folder, label, z):
    if label == "our_date":
        return np.exp(-z)
    curve = lookup(folder, label)
    # Interpolate log survival in log exposure. Clamp the negligible low-z
    # tail to the first knot and guard roundoff when survival is one.
    x = np.clip(np.log10(np.maximum(1e-300, z)), curve.x[0], curve.x[-1])
    return np.exp(np.minimum(0., curve(x)))


def mu_quadrature(order=20):
    """Nodes in dmu, split at the boundaries of the abundance priors and indicators."""
    nodes, weights = roots_legendre(order)
    low_mu = .01 * (1. + nodes) / 2
    low_weights = .01 * weights / 2
    edges = np.linspace(-2., 10., 193)
    dx = np.diff(edges)[:, None]
    x = (edges[:-1, None] + dx * (nodes + 1.) / 2).ravel()
    mu = 10.**x
    return np.r_[low_mu, mu], np.r_[low_weights, (dx * weights / 2).ravel() * LN10 * mu]


def atom_sky(folder, label, speed_mode, mu, speed_order=48):
    """All-grabby likelihood and its contribution from v > 0.5, integrated over v."""
    if label == "our_date":
        # At fixed speed F/D = exp[-mu (1-v³)]. Integrate its narrow high-v tail exactly.
        if speed_mode == "half":
            return np.exp(-mu * (1. - .5**3)), np.zeros_like(mu)
        sky = hyp1f1(1., 4. / 3., -mu)
        low_v = .5 * np.exp(-mu * (1. - .5**3)) * hyp1f1(1., 4. / 3., -mu * .5**3)
        return sky, sky - low_v
    if speed_mode == "half":
        return np.exp(-mu) / unclaimed(folder, label, mu * .5**3), np.zeros_like(mu)
    nodes, weights = roots_legendre(speed_order)
    bands = []
    for start in (0., .5):
        v = start + (nodes + 1.) / 4
        survival = unclaimed(folder, label, mu[:, None] * v**3)
        bands.append(np.exp(-mu) * ((1. / survival) @ (weights / 4)))
    return bands[0] + bands[1], bands[1]


def atom(folder, label, speed_mode, p_mode, prior, order=20, speed_order=48):
    mu, weights = mu_quadrature(order)
    d, p, low_p, low_m, very_low_m = prior_factors(mu, prior == PRIORS[1], p_mode)
    sky, high_v = atom_sky(folder, label, speed_mode, mu, speed_order)
    integrands = (sky*d, sky*0., sky*0., sky*p, sky*low_p, sky*low_m, sky*very_low_m, high_v*d)
    return np.stack(integrands) @ weights


def sample_batch(work, key, speed_mode, power, batch):
    sample = qmc.Sobol(7, scramble=True, bits=52, seed=732019 + 104729 * batch).random_base2(power)
    if speed_mode == "half":
        sample[:, 1] = .5
    seed = 8919931 + 3124999 * batch + (23 if speed_mode == "half" else 0)
    folder = work / key
    result = subprocess.run(
        [str(executable_path(work, "spatial")), str(seed), "uniform"], cwd=folder,
        input=sample.astype("<f8").tobytes(), stdout=subprocess.PIPE, check=True,
    )
    mu, v, _, plain, outside, inside, _, _, _, loud, _ = np.frombuffer(
        result.stdout, dtype="<f8"
    ).reshape(len(sample), 11).T
    q, z = 1. - loud, mu * v**3
    # The spatial estimator includes the proposal Jacobians. Individual coupled
    # control-variate draws may have either sign.
    sky = outside + inside
    answers = {}
    for label in ("our_date", *horizons(key)):
        # D is the fraction of potential stage observers admitted to this reference class.
        denominator = q + loud * unclaimed(folder, label, z)
        for p_mode in P_MODES:
            for prior in PRIORS:
                d, mean_p, low_p, low_m, very_low_m = prior_factors(mu, prior == PRIORS[1], p_mode)
                w = d / denominator
                vals = (sky*w, sky*w*(loud <= .1), inside*w, outside*mean_p/denominator,
                        sky*low_p/denominator, sky*low_m/denominator, sky*very_low_m/denominator,
                        sky*w*(v > .5))
                # The last column estimates the same evidence with the unconditioned sampler.
                answers[label, p_mode, prior] = [np.mean(a) for a in (*vals, plain*w)]
    return answers


def mixture_metrics(continuous, all_grabby, positive_mass):
    """Combine the two prior-weighted joint probabilities before dividing by evidence."""
    mix = (1. - positive_mass) * all_grabby + positive_mass * continuous[..., :len(METRICS)]
    evidence = mix[..., 0]
    positive_share = positive_mass * continuous[..., 0] / evidence
    bayes_factor = continuous[..., 0] / all_grabby[0]
    return np.concatenate((
        mix[..., 1:] / evidence[..., None], positive_share[..., None], bayes_factor[..., None]
    ), axis=-1)


def summarize(work, results, key, speed_mode):
    rows = []
    batches = len(results)
    for label, p_mode, prior in results[0]:
        continuous = np.array([b[label, p_mode, prior] for b in results])
        args = (work / key, label, speed_mode, p_mode, prior)
        all_grabby = atom(*args)
        if not (np.allclose(all_grabby, atom(*args, order=12), rtol=2e-6, atol=5e-10)):
            raise ValueError("All-grabby quadrature failed to converge")
        avg = continuous.mean(axis=0)
        leave_one_out = (batches * avg[None, :] - continuous) / (batches - 1)
        for name, eps in Q_PRIORS.items():
            center = mixture_metrics(avg, all_grabby, eps)
            errors = mixture_metrics(leave_one_out, all_grabby, eps).std(axis=0, ddof=1)
            errors = errors * (batches - 1) / np.sqrt(batches)
            if not (np.all((center[:-1] >= -1e-10) & (center[:-1] <= 1. + 1e-10))):
                raise ValueError("SSA probability outside [0, 1]")
            row = dict(shape=key, reference=label, speed=speed_mode, p_prior=p_mode,
                       mu0_prior=prior, q_prior=name)
            for metric, val, err in zip((*METRICS[1:], "q_positive", "BF_positive_vs_zero"),
                                        center, errors, strict=True):
                factor = 1. if metric.startswith("BF_") else 100.
                row[metric] = val * factor
                row[metric + "_se"] = err * factor
            row["relative_evidence"] = (1. - eps) * all_grabby[0] + eps * avg[0]
            row["atom_evidence"] = all_grabby[0]
            row["uniform_q_evidence"] = avg[0]
            row["plain_minus_stratified"] = avg[-1] - avg[0]
            row["crosscheck_se"] = np.std(continuous[:, -1] - continuous[:, 0], ddof=1) / np.sqrt(batches)
            rows.append(row)
    return rows


def output_path(path):
    if is_protected(path):
        raise ValueError(f"Choose an output path outside bundled sources and results: {path}")
    return path


@contextmanager
def output_file(path):
    """Replace the requested output only after the complete file has been written."""
    output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            yield handle
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=64)
    parser.add_argument("--power", type=int, default=17, help="base-2 log of draws per batch")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shapes", nargs="+", choices=MAIN, default=MAIN)
    parser.add_argument("--speeds", nargs="+", choices=SPEED_MODES, default=SPEED_MODES)
    parser.add_argument("--output", type=Path, default=ROOT / "fresh/ssa/results.csv")
    args = parser.parse_args()
    try:
        output_path(args.output)
    except ValueError as error:
        parser.error(str(error))
    if args.batches < 2:
        parser.error("at least two independent batches are needed for numerical errors")
    if args.workers < 1 or not 1 <= args.power <= 52:
        parser.error("use at least one worker and a Sobol power between 1 and 52")

    rows = []
    with tempfile.TemporaryDirectory(prefix="quiet-ssa-") as directory:
        work = Path(directory)
        compile_sampler(ROOT / "model/spatial.cpp", executable_path(work, "spatial"))
        # Initialize the shared Sobol direction numbers before workers start.
        qmc.Sobol(7, scramble=False, bits=52, seed=1)
        for key in args.shapes:
            prepare(work, key)
            for speed in args.speeds:
                sample = partial(sample_batch, work, key, speed, args.power)
                with ThreadPoolExecutor(args.workers) as pool:
                    batches = list(pool.map(sample, range(args.batches)))
                rows.extend(summarize(work, batches, key, speed))
                print(f"{key} / {speed} finished", flush=True)
    with output_file(args.output) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
