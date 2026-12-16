"""Recompute the independent-launch posterior and batch error at all 199 ages."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from inputs.histograms import SEEDS, read_schedule

SHAPES = ("hanson", "olson", "cook")
PRIORS = ("Log-uniform", "Soft cutoff")


def schedule():
    # The simulation loops over batches, then the three seeds. Above 9,600
    # only the asymptote is used, but the interpolant needs one more slope.
    jobs = read_schedule(HERE.parent)
    counts = np.array([n for n in jobs if n <= 11882])
    reps = np.array([jobs[n] for n in counts])
    scales = np.tile([scale for _, scale in SEEDS], 12)
    sizes = np.maximum(2, np.ceil(reps[:, None] * scales / 12)).astype(int)
    return counts, sizes


def fit_corrections(counts, sizes, sums):
    """Fit the full sample and the 36 leave-one-batch-out samples together."""
    total = sizes.sum(axis=1, keepdims=True)[:, :, None]
    pooled = sums.sum(axis=1, keepdims=True)
    raw = np.concatenate((pooled / total, (pooled - sums) / (total - sizes[:, :, None])), axis=1)
    raw[raw < 1e-130] = 0.0
    # No blocking correction with zero or one candidate.
    knots = np.concatenate([np.zeros((2, raw.shape[1], 2)), raw])
    return PchipInterpolator(np.log1p(np.r_[0, 1, counts]), knots, axis=0)


def integrate(fit, moments, baseline):
    """Apply the two prior integrals to the fitted piecewise cubic."""
    corrections = np.einsum("abi,abjp->ijp", moments, fit.c)
    total = baseline[:, 0, None] + corrections[:, :, 0]
    below = baseline[:, 1, None] + corrections[:, :, 1]
    if not ((below >= 0) & (below <= total) & (total > 0)).all():
        raise ValueError("Invalid decision-date evidence weights")
    estimates = 100 * (1 - below / total)
    deletions = estimates[:, 1:]
    se = np.std(deletions, axis=1) * np.sqrt(deletions.shape[1] - 1)
    return estimates[:, 0], se, total[:, 0] - below[:, 0], total[:, 0]


def replay():
    counts, sizes = schedule()
    rows = []
    for shape in SHAPES:
        with np.load(HERE / f"{shape}.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["counts"], counts)
            np.testing.assert_array_equal(archive["sizes"], sizes)
            dates, ratios = archive["dates"], archive["ratios"]
            batches, moments, baseline = archive["batches"], archive["moments"], archive["baseline"]
        if batches.shape != (*sizes.shape, 2, 199) or not np.isfinite(batches).all() or batches.min() < 0:
            raise ValueError(f"Invalid decision-date batch sums for {shape}")
        for i, (age, ratio) in enumerate(zip(dates, ratios, strict=True)):
            fit = fit_corrections(counts, sizes, batches[..., i])
            p, se, high, total = integrate(fit, moments[i], baseline[i])
            for j, prior in enumerate(PRIORS):
                rows.append(
                    dict(
                        date_Gyr=age,
                        shape=shape,
                        mu0_prior=prior,
                        posterior_percent=p[j],
                        batch_SE_pp=se[j],
                        high_q_weight=high[j],
                        total_weight=total[j],
                        cone_ratio_to_today=ratio,
                    )
                )
    return pd.DataFrame(rows).sort_values(["date_Gyr", "shape", "mu0_prior"])


if __name__ == "__main__":
    output = HERE.parent / "outputs"
    output.mkdir(exist_ok=True)
    replay().to_csv(output / "decision_dates_dense.csv", index=False)
