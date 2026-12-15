"""Validate the published decision-date grid before replacing or using histories."""
from math import ceil

import pandas as pd

SPEEDS = (("0.9", 35), ("0.5", 400), ("0.1", 65536), ("uniform", 65536))
SEEDS = ((927731, 1.5), (8104973, 1.5), (29450291, 2.0))


def read_schedule(root):
    path = root / "inputs/jobs.csv"
    # A cut between jobs or within the final repeat count (24 -> 2) can
    # still leave a syntactically valid schedule.
    try:
        rows = [tuple(map(int, line.split())) for line in path.read_text(encoding="utf-8").splitlines()]
        jobs = {n: repeats for n, repeats in rows}
    except ValueError as exc:
        raise ValueError(f"Expected two integers per line in {path}") from exc
    if (len(rows) != 55 or len(jobs) != 55 or list(jobs) != sorted(jobs)
            or min(jobs) != 2 or rows[-1] != (65536, 24) or min(jobs.values()) <= 0):
        raise ValueError(f"Expected all 55 decision-date jobs in {path}")
    return jobs


def read_histogram(path, jobs):
    speed, seed = path.stem.split("-")
    cap, scale = dict(SPEEDS)[speed], dict(SEEDS)[int(seed)]
    expected = {n: max(2, ceil(repeats * scale / 12)) for n, repeats in jobs.items() if n <= cap}
    data = pd.read_csv(path)
    keys = ["n", "batch", "scenario", "k"]
    if (list(data) != keys + ["histories"] or data.empty or not isinstance(data.index, pd.RangeIndex)
            or not all(pd.api.types.is_integer_dtype(dtype) for dtype in data.dtypes)
            or data.duplicated(keys).any() or not data.k.between(1, data.n).all()
            or not (data.histories > 0).all()):
        raise ValueError(f"Missing or invalid histogram data in {path.name}")
    totals = data.groupby(keys[:3]).histories.sum()
    grid = pd.MultiIndex.from_product([list(expected), range(12), range(15)])
    if not totals.index.equals(grid) or not (totals == totals.index.get_level_values("n").map(expected)).all():
        raise ValueError(f"Incomplete decision-date counts in {path.name}. Check inputs/jobs.csv.")
    return data
