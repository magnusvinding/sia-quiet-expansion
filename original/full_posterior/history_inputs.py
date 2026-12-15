"""Validate the direct-sampling schedule and the native sampler's five-field records."""

from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

JOB_FIELDS = "id j metric ip target rep v mu m med med_u seed jac".split()
DRAW_FIELDS = "id K J tmed seconds".split()


def write_jobs(directory: Path, jobs: pd.DataFrame) -> None:
    """Keep the original schedule alongside any draws that may be resumed."""
    plan = directory / "quantile_jobs.csv"
    draws = directory / "spatial_draws.txt"
    updated = jobs.to_csv(index=False, lineterminator="\n")
    if draws.is_file() and draws.stat().st_size:
        if not plan.is_file() or plan.read_text(encoding="utf-8") != updated:
            raise ValueError("Existing draws require their original job schedule. Use a fresh directory.")
        return
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp) / plan.name
        staged.write_text(updated, encoding="utf-8", newline="")
        staged.replace(plan)


def read_jobs(directory: Path, geometry: dict) -> pd.DataFrame:
    """Check the twelve balanced proposal groups per replicate against this model."""
    from rates import load_rate

    # Recompute the rate integral independently of the cache label. The smaller
    # grid agrees with the production integral within 5e-7 for all three models.
    t, _, _, _, _, _, _, volume, _ = load_rate(4097)
    if not (np.isclose(geometry["S"], volume, rtol=1e-6, atol=0)
            and np.allclose(geometry["t"][[0, -1]], t[[0, -1]], rtol=1e-6, atol=0)):
        raise ValueError("Cache geometry does not match the requested emergence model")

    jobs = pd.read_csv(directory / "quantile_jobs.csv")
    if (list(jobs) != JOB_FIELDS or not isinstance(jobs.index, pd.RangeIndex)
            or not np.isfinite(jobs.to_numpy(dtype=float)).all()):
        raise ValueError("Malformed quantile_jobs.csv")
    for field in ("id", "j", "metric", "ip", "rep", "seed"):
        if not pd.api.types.is_integer_dtype(jobs[field]):
            raise ValueError(f"Expected integers in quantile_jobs.csv column {field}")
    reps = jobs.rep.nunique()
    per, remainder = divmod(len(jobs), 12 * max(1, reps))
    if (reps < 2 or remainder or not per or per & (per - 1)
            or not np.array_equal(np.sort(jobs.id), np.arange(len(jobs)))
            or not jobs.rep.between(0, reps - 1).all()
            or not jobs.j.isin([0, 1]).all() or not jobs.metric.isin([1, 2]).all()
            or not jobs.ip.between(0, 2).all()
            or not (jobs.id // per == jobs.rep * 12 + 6 * jobs.j + 3 * (jobs.metric - 1) + jobs.ip).all()):
        raise ValueError("Incomplete or unbalanced quantile job schedule")
    if not (jobs.v.between(0, 1, inclusive="right").all() and jobs.mu.between(0, 1e10).all()):
        raise ValueError("Invalid speed or abundance in quantile_jobs.csv")
    skipped = jobs.mu == 0
    if not (jobs.loc[skipped, ["m", "med", "med_u", "seed", "jac"]] == 0).all().all():
        raise ValueError("Invalid zero-weight placeholder in quantile_jobs.csv")
    if not (jobs.loc[~skipped, ["m", "med", "med_u", "seed", "jac"]] > 0).all().all():
        raise ValueError("Invalid proposal in quantile_jobs.csv")
    with np.load(directory / "summary.npz") as summary:
        targets = summary["quantiles"][jobs.j, jobs.metric, jobs.ip]
    if not np.allclose(jobs.target, targets, rtol=1e-12, atol=0):
        raise ValueError("Launch histories target a different run")
    return jobs


def read_draws(path: Path, jobs: pd.DataFrame, times: np.ndarray, *, partial: bool = False) -> pd.DataFrame:
    """Only an in-progress simulation may omit scheduled IDs."""
    expected = jobs.loc[jobs.mu > 0, "id"]
    if partial and (not path.exists() or path.stat().st_size == 0):
        return pd.DataFrame(columns=DRAW_FIELDS)
    with path.open(encoding="utf-8") as stream:
        for line, text in enumerate(stream, 1):
            if len(text.split()) != len(DRAW_FIELDS):
                raise ValueError(f"Expected five finite fields in {path.name} at line {line}")
        stream.seek(0)
        draws = pd.read_csv(stream, sep=r"\s+", header=None)
    if draws.shape[1] != len(DRAW_FIELDS) or not np.isfinite(draws.to_numpy(dtype=float)).all():
        raise ValueError(f"Expected five finite fields per record in {path.name}")
    draws.columns = DRAW_FIELDS
    if not all(pd.api.types.is_integer_dtype(draws[field]) for field in ("id", "K", "J")):
        raise ValueError(f"Expected integer id, K and J in {path.name}")
    if not draws.id.is_unique or not draws.id.isin(expected).all():
        raise ValueError(f"Duplicate or unscheduled simulation ID in {path.name}")
    if not partial and len(draws) != len(expected):
        raise ValueError(f"Incomplete {path.name}. Expected {len(expected)} draws, found {len(draws)}")
    valid_date = np.where(draws.K == 0, draws.tmed == 0, draws.tmed.between(times[0], times[-1]))
    valid = draws.J.isin([0, 1]) & (draws.K >= draws.J) & valid_date & (draws.seconds >= 0)
    if not valid.all():
        raise ValueError(f"Invalid record in {path.name} for simulation {draws.id[~valid].iloc[0]}")
    return draws
