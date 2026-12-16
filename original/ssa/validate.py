"""Check SSA prior integration and compare SSA and SIA to forward simulations."""
import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
from scipy.special import ndtr, roots_legendre
from scipy.stats import qmc

if __package__:
    from . import run as s
    from .forward_geometry import light_cone
else:
    import run as s
    from forward_geometry import light_cone

from analysis.common import prior_tail
from analysis.fixed import likelihood

FORWARD_BATCHES = 24
FORWARD_POWER = 16
FORWARD_LIMIT = 4.5
METRICS = ("evidence", "joint_high_q", "joint_inside")


def original_prior_atom(p_mode, soft, fixed):
    """Integrate the q=0 likelihood directly over the original abundance and speed priors."""
    x, w = roots_legendre(24)

    def mesh(edges):
        steps = np.diff(edges)[:, None]
        return (edges[:-1, None] + (x + 1) * steps / 2).ravel(), (w * steps / 2).ravel()

    y, wy = mesh(np.arange(-1., 10.5, .5))
    abundance = 10.**y
    wy *= ndtr(7. - y) / s.SOFT_NORM if soft else 1. / 11
    # delta = 1-v. Fine cells next to v=1 resolve the high-abundance boundary layer.
    if fixed:
        delta, wv = np.array([.5]), np.array([1.])
    else:
        delta, wv = mesh(np.r_[0., 10.**np.arange(-13., .01, .5)])
    exposure = abundance[:, None] * delta * (3. - 3. * delta + delta * delta)
    sky = np.exp(-exposure) if p_mode == "one" else -np.expm1(-exposure) / exposure
    return float(wy @ sky @ wv)


def write_radius_quantiles(folder, key, info):
    """Check the independent conversion from emergence rate to count before sampling."""
    age, cone, radii = light_cone(key)
    if not (abs(age - info["t0"]) < 1e-7 and abs(cone / info["S"] - 1) < 1e-7):
        raise ValueError(f"{key} forward geometry disagrees with primary age or cone volume")
    if not (np.isfinite(radii).all() and (np.diff(radii) <= 0).all() and radii[-1] == 0):
        raise ValueError(f"{key} invalid forward radius distribution")
    radii.astype("<f8").tofile(folder / "forward_radii.bin")
    return float(cone / info["S"] - 1)


def forward_integrals(mu, v, jacobian, k, reached):
    """Integrate over the uniform quiet fraction for directly sampled launch histories."""
    unclaimed = np.exp(-mu * v**3)
    claimed = -np.expm1(-mu * v**3)
    # Integrate out uniform p directly. At fixed mu, SSA integrates 1/mu0^2,
    # whereas SIA's extra factor of mu0 leaves 1/mu0.
    lower = np.maximum(.1, mu)
    weights = jacobian * (1 / lower - 1e-10) / np.log(1e11)
    sia_weights = jacobian * np.log(1e10 / lower) / np.log(1e11)
    # The K=0 contribution is known exactly. Integrate the remaining histories over q.
    zero = np.exp(-mu)
    total = zero * np.divide(mu * v**3, claimed, out=np.ones_like(mu), where=claimed > 0)
    high = zero * np.divide(-np.log1p(-.1 * claimed), claimed, out=np.full_like(mu, .1), where=claimed > 0)
    inside = np.zeros_like(mu)
    nodes, gauss = roots_legendre(16)
    for lo, hi in ((0., .0001), (.0001, .01), (.01, .1), (.1, .9), (.9, 1.)):
        for q, w in zip(lo + (hi - lo) * (1. + nodes) / 2., (hi - lo) * gauss / 2., strict=True):
            term = w * (k > 0) * q**k / (q + (1. - q) * unclaimed)
            total += term
            inside += reached * term
            if lo >= .9:
                high += term
    direct_ssa = [np.mean(weights * x) for x in (total, high, inside)]
    # Under SIA integrate q^K exactly over [0,1] and [0.9,1].
    sky = 1. / (k + 1.)
    direct_sia = [np.mean(sia_weights * sky * x) for x in (1., 1. - .9**(k + 1.), reached)]
    return direct_ssa, direct_sia


def forward_counts(work, key, seed, mu, speed):
    """Simulate every candidate, returning actual launch counts and reached flags."""
    params = np.column_stack((mu, speed)).astype("<f8")
    result = subprocess.run(
        [str(s.executable_path(work, "forward_check")), "forward_radii.bin", str(seed)],
        cwd=work / key, input=params.tobytes(), stdout=subprocess.PIPE, check=True,
    )
    return np.frombuffer(result.stdout, dtype="<i4").reshape(len(params), 2).T


def forward_batch(work, key, idx):
    """Pair batches on the same abundance and speed draws, with separate simulation seeds."""
    sample = qmc.Sobol(7, scramble=True, bits=52, seed=510908 + 65537 * idx).random_base2(FORWARD_POWER)
    width = (np.log10(30.) + 2.) / 12.
    sample[:, 0] *= width
    y = 12. * sample[:, 0] - 2.
    mu = np.where(y < -1., .1 * (y + 2.), 10.**y)
    jacobian = width * np.where(y < -1., 1.2, 12. * np.log(10.) * mu)
    v = sample[:, 1]
    k, reached = forward_counts(work, key, 1421009 + 74131 * idx, mu, v)
    direct_ssa, direct_sia = forward_integrals(mu, v, jacobian, k, reached)

    result = subprocess.run(
        [str(s.executable_path(work, "spatial")), str(85629 + 89999 * idx), "uniform"], cwd=work / key,
        input=sample.astype("<f8").tobytes(), stdout=subprocess.PIPE, check=True,
    )
    m, speed, _, empty, out, ins, _, _, _, loud, _ = np.frombuffer(result.stdout, dtype="<f8").reshape(len(sample), 11).T
    if not (np.allclose(mu, m, rtol=1e-12, atol=0.) and np.array_equal(v, speed)):
        raise ValueError(f"{key} forward and primary simulations sampled different abundances or speeds")
    unclaimed = s.unclaimed(work / key, "our_date", m * speed**3)
    w = width * s.prior_factors(m, False, "uniform")[0] / (1. - loud + loud * unclaimed)
    primary_ssa = [np.mean(w * x) for x in (ins + out, (ins + out) * (loud <= .1), ins)]
    w_sia = width * prior_tail(np.log10(m), s.PRIORS[0])
    primary_sia = [np.mean(w_sia * x) for x in (empty, empty * (loud <= .1), ins)]
    return (direct_ssa, primary_ssa), (direct_sia, primary_sia)


def paired_comparison(label, data):
    """Report each paired difference in units of its across-batch standard error."""
    diff = data[:, 0, :] - data[:, 1, :]
    se = diff.std(axis=0, ddof=1) / np.sqrt(len(data))
    if not (np.isfinite(data).all() and np.isfinite(se).all() and (se > 0).all()):
        raise ValueError(f"{label} invalid forward estimates or standard errors")
    z = diff.mean(axis=0) / se
    for metric, score in zip(METRICS, z, strict=True):
        if not abs(score) < FORWARD_LIMIT:
            raise ValueError(f"{label} {metric} differs by {score:.3f} standard errors")
    return {
        "columns": list(METRICS),
        "independent": data[:, 0, :].mean(axis=0).tolist(),
        "primary": data[:, 1, :].mean(axis=0).tolist(),
        "difference_SE": se.tolist(),
        "z_scores": z.tolist(),
    }


def compare_high_mu(label, k, mean_k, grid, spatial):
    """Compare direct K and uniform-q sky estimates with three numerical targets."""

    def compare(metric, draws, target, target_se=0.):
        mean = draws.mean()
        se = np.hypot(draws.std(ddof=1) / np.sqrt(len(draws)), target_se)
        if not (np.isfinite(se) and se > 0 and abs(mean - target) < FORWARD_LIMIT * se):
            raise ValueError(f"{label} {metric}: forward {mean}, target {target}, difference SE {se}")
        return {
            "forward": float(mean),
            "target": float(target),
            "difference_SE": float(se),
            "z_score": float((mean - target) / se),
        }

    # Integrate q^K exactly for each forward history. The stored simulation
    # grid is a fixed regression target, so its original MC error is excluded.
    sky = 1. / (k + 1.)
    return {
        "histories": len(k),
        "mean_K": compare("mean_K", k, mean_k),
        "uniform_q_grid": compare("uniform_q_grid", sky, grid),
        "uniform_q_spatial": compare(
            "uniform_q_spatial", sky, spatial.mean(), spatial.std(ddof=1) / np.sqrt(len(spatial))
        ),
    }


def spatial_batches(work, key, mu, proposal_seed, sampler_seed):
    """Estimate the uniform-q likelihood at fixed abundance and half speed."""
    batches, draws = 32, 8192
    rng = np.random.default_rng(proposal_seed)
    samples = np.zeros((batches, draws, 7), dtype="<f8")
    samples[:, :, 0] = (np.log10(mu) + 2.) / 12.
    samples[:, :, 2] = (np.arange(draws) + rng.random((batches, draws))) / draws
    result = subprocess.run(
        [str(s.executable_path(work, "spatial")), str(sampler_seed), "fixed"],
        cwd=work / key, input=samples.tobytes(), stdout=subprocess.PIPE, check=True,
    )
    values = np.frombuffer(result.stdout, dtype="<f8").reshape(batches, draws, 3)
    if not np.allclose(values[:, :, 0], mu, rtol=1e-12, atol=0):
        raise ValueError(f"{key} spatial check sampled the wrong abundance for mu={mu}")
    # The weights include the Jacobian for the stratified quiet-fraction
    # proposal. Divide out just the abundance Jacobian dmu/du = 12 ln(10) mu.
    return values[:, :, 1].mean(axis=1) / (12 * np.log(10.) * mu)


def high_mu_checks(work, key):
    """Generate full histories at v=0.5 and check two high-abundance points."""
    grid = likelihood(key, for_integration=True)
    index = s.MAIN.index(key)
    with np.load(work / key / "geometry.npz") as geometry:
        logz, logf = geometry["logz"], geometry["logf"]
    speed = .5
    report = {}
    for power, count in ((3, 2048), (5, 128)):
        mu = 10**power
        seed = 71009 + index * 701 + power
        k, _ = forward_counts(work, key, seed, np.full(count, mu), np.full(count, speed))
        mean_k = mu * np.exp(np.interp(np.log10(mu * speed**3), logz, logf))
        integrated = grid(np.array([power], dtype=float)).sum()
        spatial = spatial_batches(work, key, mu, 95461 + index * 919 + power, 73119 + index * 557 + power)
        report[str(mu)] = compare_high_mu(f"{key} mu={mu}", k, mean_k, integrated, spatial)
    return report


def check_between_knots(work, key, info):
    """Test the actual lookup at every midpoint and refine the atom separately."""
    folder = work / key
    checks = {}
    for label, horizon in s.horizons(key).items():
        x = s.lookup(folder, label).x
        mid = (x[:-1] + x[1:]) / 2
        _, direct, _, _ = s.survival_table(key, horizon, info["t0"], logz=mid)
        fitted = s.unclaimed(folder, label, 10.**mid)
        error = float(np.max(np.abs(np.expm1(np.log(fitted) - direct))))
        if not (error < 1e-8 and np.all((0 < fitted) & (fitted <= 1))):
            raise ValueError(f"{key} {label} survival interpolation failed")
        atom_error = 0.
        for speed in s.SPEED_MODES:
            for p_mode in s.P_MODES:
                for prior in s.PRIORS:
                    args = folder, label, speed, p_mode, prior
                    ordinary = s.atom(*args)
                    refined = s.atom(*args, order=40, speed_order=96)
                    atom_error = max(atom_error, float(np.max(np.abs(ordinary - refined) / refined[0])))
        if not atom_error < 1e-8:
            raise ValueError(f"{key} {label} atom quadrature failed to converge ({atom_error})")
        checks[label] = dict(max_relative_midpoint_error_B=error,
                             max_atom_change_as_fraction_of_evidence=atom_error)
    return checks


def validate(work):
    atoms = []
    for soft in (False, True):
        for p_mode in s.P_MODES:
            for speed in s.SPEED_MODES:
                direct = original_prior_atom(p_mode, soft, speed == "half")
                main = s.atom(work / "hanson", "our_date", speed, p_mode, s.PRIORS[int(soft)])[0]
                atoms.append(abs(float(main) - direct))
    if not (max(atoms) < 2e-8):
        raise ValueError("Independent all-grabby evidence differs from the main calculation")
    geometry = {key: s.prepare(work, key) for key in s.MAIN}
    interpolation = {key: check_between_knots(work, key, info) for key, info in geometry.items()}
    clocks = {}
    for key in ("olson", "cook"):
        info = geometry[key]
        _, log_b, total, cone = s.survival_table(key, 320., info["t0"], 200001)
        with np.load(work / key / "all_dates.npz") as production:
            clocks[key] = dict(
                fraction_through_today=info["H"] / total,
                relative_change_total=float(total / production["total_h"] - 1.),
                max_relative_change_B=float(np.max(np.abs(np.expm1(log_b - production["logB"])))),
                relative_change_in_cone_S=float(cone / info["S"] - 1.),
            )
        if not (clocks[key]["max_relative_change_B"] < 2e-6):
            raise ValueError("Refined survival integral failed to converge")

    s.compile_sampler(s.ROOT / "model/spatial.cpp", s.executable_path(work, "spatial"))
    s.compile_sampler(s.HERE / "forward_check.cpp", s.executable_path(work, "forward_check"))
    volume_errors = {}
    forward = {}
    # Initialize the shared Sobol direction numbers before workers start.
    qmc.Sobol(7, scramble=False, bits=52, seed=1)
    with ThreadPoolExecutor(4) as pool:
        for key, info in geometry.items():
            volume_errors[key] = write_radius_quantiles(work / key, key, info)
            data = np.asarray(list(pool.map(partial(forward_batch, work, key), range(FORWARD_BATCHES))))
            forward[f"forward_check_{key}_mu_le_30"] = paired_comparison(f"{key} SSA", data[:, 0])
            forward[f"sia_forward_check_{key}_mu_le_30"] = paired_comparison(f"{key} SIA", data[:, 1])
            forward[f"high_mu_half_speed_{key}"] = high_mu_checks(work, key)
    return {
        "largest_absolute_atom_evidence_difference": max(atoms),
        "between_knots_and_doubled_atom_orders": interpolation,
        "future_horizon_240_to_320_Gyr_and_finer_grid": clocks,
        "forward_relative_cone_errors": volume_errors,
        "forward_batches": FORWARD_BATCHES,
        "forward_draws_per_batch": 2**FORWARD_POWER,
        **forward,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=s.ROOT / "fresh/ssa/validation.json")
    args = parser.parse_args()
    try:
        s.output_path(args.output)
    except ValueError as error:
        parser.error(str(error))
    with tempfile.TemporaryDirectory(prefix="quiet-ssa-check-") as directory:
        checks = validate(Path(directory))
    report = json.dumps(checks, indent=2)
    with s.output_file(args.output) as stream:
        stream.write(report + "\n")
    print(report)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
