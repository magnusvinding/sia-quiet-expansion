"""Recalculate the smooth figure from the archived Olson & Ord simulation histories."""
from pathlib import Path
import argparse
import csv
import sys

import numpy as np
from scipy.integrate import simpson
from scipy.special import logsumexp
from scipy.stats import poisson


HERE = Path(__file__).resolve().parent


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_histograms(path, key, convert):
    grouped = {}
    for row in read_rows(path):
        counts = grouped.setdefault(convert(row[key]), {})
        k = int(row["actual_K"])
        counts[k] = counts.get(k, 0) + int(row["histories"])
    return {level: (np.array(list(counts)), np.array(list(counts.values())) / sum(counts.values()))
            for level, counts in grouped.items()}


def fixed_count_probabilities(histograms, residual, t, measure, volume, tau):
    """Return P(empty) and its complement conditional on each potential count N."""
    n_total = max(histograms) + 1
    log_q = np.log1p(-residual)
    empty = np.ones((n_total, len(residual)))
    visible = np.zeros_like(empty)
    empty[1] = 1 - residual
    visible[1] = residual
    for n, (k, freq) in histograms.items():
        known_mean = n * simpson(measure * np.exp((n - 1) * np.log1p(-tau)), x=t) / volume
        pivot = int(np.ceil(known_mean))
        # This is the same discrete linear control variate as the published table.
        correction = residual * np.exp((pivot - 1) * log_q) * (freq @ k - known_mean)
        exponent = k[:, None] * log_q
        empty[n] = freq @ np.exp(exponent) + correction
        visible[n] = freq @ (-np.expm1(exponent)) - correction
    return empty, visible


def log_direct_probability(k, freq, mean, residual):
    log_q = np.log1p(-residual)
    result = np.empty_like(log_q)
    use_mean = -log_q * np.sqrt(mean) < 1.4
    x = (k[:, None] - mean) * log_q[use_mean]
    result[use_mean] = mean * log_q[use_mean] + np.log1p(freq @ (np.expm1(x) - x))
    result[~use_mean] = logsumexp(
        np.log(freq)[:, None] + k[:, None] * log_q[~use_mean], axis=0
    )
    return result


def build(simulation, out):
    sys.path.insert(0, str(simulation))
    from rates import load_rate

    source = simulation / "results"
    # These are the reference figure's 622 residual values, including exact endpoints.
    residual = np.load(HERE / "residual_grid.npy")
    interior = residual[1:-1]
    diagnostics = read_rows(source / "launch_diagnostics.csv")
    mu = np.array([float(row["mu"]) for row in diagnostics])
    mean = np.array([float(row["exact_mean_K"]) for row in diagnostics])
    direct = read_histograms(source / "launch_histories.csv", "mu", float)
    fixed = read_histograms(source / "fixed_count_histories.csv", "potential_N", int)
    t, _, _, _, _, measure, _, volume, tau = load_rate()
    empty, visible = fixed_count_probabilities(fixed, interior, t, measure, volume, tau)

    log_s = np.zeros((len(mu), len(residual)))
    log_s[:, 0] = -mu
    for i, level in enumerate(mu):
        if level <= 100:
            p = poisson.pmf(np.arange(len(empty)), level)
            s = p @ empty
            miss = p @ visible
            # Use the complement only when it is small, to keep fine q resolution
            # at the high-quiet endpoint without subtracting two nearly equal numbers.
            use_complement = miss < 0.125
            log_s[i, 1:-1] = np.log(s)
            log_s[i, 1:-1][use_complement] = np.log1p(-miss[use_complement])
        else:
            k, freq = direct[level]
            log_s[i, 1:-1] = log_direct_probability(k, freq, mean[i], interior)

    # The original renderer interpolates log[-log P(empty)/(1-q)] over log mu.
    # This quantity tends to log E[K] as q reaches 1.
    # K cannot exceed the Poisson number of potential launches. Where a
    # finite run misses this floor, show the floor and flag the unresolved cell.
    floor = -mu[:, None] * residual
    unresolved = log_s < floor - 1e-10
    log_s = np.maximum(log_s, floor)
    if np.any(np.diff(log_s, axis=1) < -1e-10):
        raise ValueError("Nonmonotone Olson surface after applying the Poisson bound")
    log_t = np.empty_like(log_s)
    log_t[:, :-1] = np.log(-log_s[:, :-1] / residual[:-1])
    log_t[:, -1] = np.log(mean)
    if not (np.isfinite(log_t).all()):
        raise ValueError("Nonfinite log weight")
    out.mkdir(parents=True, exist_ok=True)
    output = out / "continuous_weights.npz"
    np.savez_compressed(output, mu=mu, residual=residual, logS=log_s, logT=log_t, EK=mean, unresolved=unresolved)

    # Check the actual rendered heights, including interpolation and its physical bound.
    sys.path.insert(0, str(HERE / "continuous_work"))
    from plot_figures import quiet_grid

    with np.load(output) as grid:
        y, r, z = quiet_grid(grid)
    table = read_rows(source / "weights.csv")
    max_log_height_error = 0.0
    for row in table:
        level = float(row["mu"])
        q = float(row["q"])
        i = np.abs(y - np.log10(level)).argmin()
        j = np.abs(r - (1 - q)).argmin()
        if not (abs(y[i] - np.log10(level)) < 1e-12 and abs(r[j] - (1 - q)) < 1e-12):
            raise ValueError("Surface node coordinates differ from the original grid")
        if row["weight"]:
            expected = np.log1p(float(row["weight"])) / np.log(10)
            max_log_height_error = max(max_log_height_error, abs(expected - z[i, j]))
        else:
            if not (np.expm1(z[i, j] * np.log(10)) < 0.0001):
                raise ValueError("Weight exceeds the reporting threshold")
    if not (len(table) == 530 and len(mu) == 53 and len(r) == 622):
        raise ValueError("Incomplete Olson surface")
    if not (np.isfinite(z).all() and (z >= 0).all()):
        raise ValueError("Invalid surface heights")
    if not (max_log_height_error < 1e-9):
        raise ValueError("Surface heights do not match archived values")
    if not (np.allclose(z[:, 0], np.logaddexp(0, 1 + np.log(10) * y - 10**y) / np.log(10))):
        raise ValueError("Invalid all-grabby surface endpoint")
    if not (np.allclose(z[:, -1], np.logaddexp(0, 1 + np.log(10) * y) / np.log(10))):
        raise ValueError("Invalid all-quiet surface endpoint")
    print(f"Verified {len(table)} table entries. Maximum log-height error {max_log_height_error:.3g}.")
    print(f"Interpolated surface dimensions {z.shape}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulation", type=Path, nargs="?", default=HERE.parent / "olson_grid",
                        help="Olson simulation directory (default: the included original/olson_grid)")
    parser.add_argument("--out", type=Path, default=HERE / "outputs", help="directory for the rebuilt grid")
    args = parser.parse_args()
    if args.out.resolve() == HERE / "continuous_work":
        parser.error("Choose an output directory separate from the bundled Olson grid.")
    build(args.simulation.resolve(), args.out)
