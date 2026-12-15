"""Cross-check SSA with direct prior integration and a small-cone forward simulation."""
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

import run as s
import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr, roots_legendre
from scipy.stats import qmc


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


def write_radius_quantiles(work):
    _, age, eta = s.geometry.cosmology(131073)
    t = np.linspace(5., age[-1], 131073)
    r = eta[-1] - PchipInterpolator(age, eta)(t)
    cumulative = cumulative_simpson(s.raw(t, s.BY_KEY["hanson"]) * r**3, x=t, initial=0.)
    cumulative /= cumulative[-1]
    keep = np.r_[True, np.diff(cumulative) > 0.]
    target = work / "forward_radii.bin"
    np.interp(np.linspace(0., 1., 131073), cumulative[keep], r[keep]).astype("<f8").tofile(target)
    return target


def forward_batch(work, radii, idx, power=16):
    sample = qmc.Sobol(7, scramble=True, bits=52, seed=510908 + 65537 * idx).random_base2(power)
    width = (np.log10(30.) + 2.) / 12.
    sample[:, 0] *= width
    y = 12. * sample[:, 0] - 2.
    mu = np.where(y < -1., .1 * (y + 2.), 10.**y)
    jacobian = width * np.where(y < -1., 1.2, 12. * s.LN10 * mu)
    v = sample[:, 1]
    result = subprocess.run(
        [str(s.executable_path(work, "forward_check")), str(radii), str(1421009 + 74131 * idx)],
        input=np.column_stack((mu, v)).astype("<f8").tobytes(), stdout=subprocess.PIPE, check=True,
    )
    k, reached = np.frombuffer(result.stdout, dtype="<i4").reshape(len(sample), 2).T
    unclaimed = np.exp(-mu * v**3)
    claimed = -np.expm1(-mu * v**3)
    weights = jacobian * s.prior_factors(mu, False, "uniform")[0]
    # The K=0 contribution is known exactly. Integrate the remaining histories over q.
    zero = np.exp(-mu)
    total = zero * (mu * v**3 / claimed)
    high = zero * (-np.log1p(-.1 * claimed) / claimed)
    inside = np.zeros_like(mu)
    nodes, gauss = roots_legendre(16)
    for lo, hi in ((0., .0001), (.0001, .01), (.01, .1), (.1, .9), (.9, 1.)):
        for q, w in zip(lo + (hi - lo) * (1. + nodes) / 2., (hi - lo) * gauss / 2., strict=True):
            term = w * (k > 0) * q**k / (q + (1. - q) * unclaimed)
            total += term
            inside += reached * term
            if lo >= .9:
                high += term
    direct = np.array([np.mean(weights * x) for x in (total, high, inside)])

    result = subprocess.run(
        [str(s.executable_path(work, "spatial")), str(85629 + 89999 * idx), "uniform"], cwd=work / "hanson",
        input=sample.astype("<f8").tobytes(), stdout=subprocess.PIPE, check=True,
    )
    m, _, _, _, out, ins, _, _, _, loud, _ = np.frombuffer(result.stdout, dtype="<f8").reshape(len(sample), 11).T
    if not (np.allclose(mu, m)):
        raise ValueError("Forward and primary simulations sampled different abundances")
    w = width * s.prior_factors(mu, False, "uniform")[0] / (1. - loud + loud * unclaimed)
    primary = np.array([np.mean(w * x) for x in (ins + out, (ins + out) * (loud <= .1), ins)])
    return direct, primary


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
    interpolation = {"hanson": check_between_knots(work, "hanson", s.prepare(work, "hanson"))}
    clocks = {}
    for key in ("olson", "cook"):
        info = s.prepare(work, key)
        interpolation[key] = check_between_knots(work, key, info)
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
    radii = write_radius_quantiles(work)
    batches = 24
    # Initialize the shared Sobol direction numbers before workers start.
    qmc.Sobol(7, scramble=False, bits=52, seed=1)
    with ThreadPoolExecutor(4) as pool:
        data = np.asarray(list(pool.map(partial(forward_batch, work, radii), range(batches))))
    diff = data[:, 0, :] - data[:, 1, :]
    se = diff.std(axis=0, ddof=1) / np.sqrt(batches)
    z = diff.mean(axis=0) / se
    if not (np.max(np.abs(z)) < 4.5):
        raise ValueError("Forward and primary estimates disagree by at least 4.5 standard errors")
    return {
        "largest_absolute_atom_evidence_difference": max(atoms),
        "between_knots_and_doubled_atom_orders": interpolation,
        "future_horizon_240_to_320_Gyr_and_finer_grid": clocks,
        "forward_check_hanson_mu_le_30": {
            "columns": ["evidence", "joint_high_q", "joint_inside"],
            "independent": data[:, 0, :].mean(axis=0).tolist(),
            "primary": data[:, 1, :].mean(axis=0).tolist(),
            "difference_SE": se.tolist(),
            "z_scores": z.tolist(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=s.ROOT / "fresh/ssa/validation.json")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="quiet-ssa-check-") as directory:
        checks = validate(Path(directory))
    report = json.dumps(checks, indent=2)
    with s.output_file(args.output) as stream:
        stream.write(report + "\n")
    print(report)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
