"""Validate and atomically publish complete Hanson K, J, N histories."""

from pathlib import Path
import subprocess
import tempfile

import numpy as np


MIDDLE_SEEDS = (20261111021, 20261111087)
HIGH_SEEDS = (20261111103, 20261111197)
SURFACE_SEEDS = (20261113017, 20261113053)


def production_histories(directory: Path, mu: float):
    """Read both production halves in seed order, ignoring unrelated local files."""
    seeds, count = (MIDDLE_SEEDS, 3000) if mu <= 1e7 else (HIGH_SEEDS, 200)
    for seed in seeds:
        path = directory / f"production_{mu:g}_{seed}.tsv"
        yield path, read_history(path, count)


def read_history(path: Path, count: int) -> np.ndarray:
    with path.open(encoding="utf-8") as stream:
        if stream.readline().split() != ["K", "J", "N"]:
            raise ValueError(f"Missing K J N header in {path}")
        data = np.loadtxt(stream, ndmin=2, comments=None)
    if data.shape != (count, 3) or not np.isfinite(data).all() or not (np.floor(data) == data).all():
        raise ValueError(f"Expected {count} integer rows of K J N in {path}")
    k, j, n = data.T
    if not (np.isin(j, [0, 1]) & (j <= k) & (k <= n)).all():
        raise ValueError(f"Invalid launch history in {path}")
    return data


def sample_history(path: Path, count: int, command: list, *, log=None, resume=True) -> np.ndarray:
    """Replace a missing or damaged history only after its replacement validates."""
    if resume and path.is_file():
        try:
            return read_history(path, count)
        except ValueError as error:
            print(f"Regenerating {path.name}. {error}", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        if command[8] != path or int(command[5]) != count:
            raise ValueError("Sampler arguments disagree with the requested history")
        subprocess.run([*command[:8], staged, *command[9:]], stdout=log, stderr=log, check=True)
        data = read_history(staged, count)
        staged.replace(path)
        return data
