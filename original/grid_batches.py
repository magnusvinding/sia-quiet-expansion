"""Identify and resume Cook and Olson batches only when their inputs match."""

import csv
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


# The fixed-count mixture treats N=0,1 analytically and simulates N=2,...,207.
OLSON_STRATA = {
    n: count
    for start, stop, count in (
        (2, 13, 240000), (13, 31, 90000), (31, 61, 25000),
        (61, 91, 10000), (91, 147, 6000), (147, 208, 1000),
    )
    for n in range(start, stop)
}


def read_cook_shell(stream, half):
    """Check one shell half against the native sampler's fixed-count schedule before pooling."""
    rows = csv.reader(stream)
    if next(rows, []) != ["N", "K", "histories", "batch"]:
        raise ValueError(f"Invalid Cook shell header for batch {half}")
    expected = {n: reps for start, stop, reps in
                ((2, 13, 30000), (13, 33, 10000), (33, 65, 4400), (65, 111, 1600), (111, 209, 400))
                for n in range(start, stop)}
    remaining = expected.copy()
    seen = set()
    result = []
    for row in rows:
        n, k, count, batch = map(int, row)
        if (n not in expected or not 1 <= k <= n or not 0 < count <= remaining[n]
                or batch != half or (n, k) in seen):
            raise ValueError(f"Invalid Cook shell histogram at N={n}, K={k}, batch {half}")
        seen.add((n, k))
        remaining[n] -= count
        result.append((n, k, count, batch))
    for n, missing in remaining.items():
        if missing:
            raise ValueError(f"Incomplete Cook shell batch {half} at N={n}: missing {missing} histories")
    return np.array(result, dtype=np.int64)


def check_olson_strata(rows):
    """Require the scheduled number of histories at every potential count."""
    totals = dict.fromkeys(OLSON_STRATA, 0)
    seen = set()
    for n, k, reached, count in rows:
        key = (n, k, reached)
        if not all(type(x) is int for x in (*key, count)):
            raise ValueError("Expected integer values in Olson fixed-count histories")
        if (n not in totals or not 1 <= k <= n or reached not in (0, 1)
                or count <= 0 or key in seen):
            raise ValueError(f"Invalid or duplicate Olson fixed-count history {key}")
        seen.add(key)
        totals[n] += count
    for n, expected in OLSON_STRATA.items():
        if totals[n] != expected:
            raise ValueError(f"Olson stratum N={n}: expected {expected} histories, found {totals[n]}")


def read_grid(folder):
    """IDs in run filenames and C++ row offsets must describe the same abundance."""
    rows = np.loadtxt(folder / "grid.txt", ndmin=2, encoding="utf-8")
    if (rows.shape[1] != 6 or not len(rows) or not np.isfinite(rows).all()
            or not np.array_equal(rows[:, 0], np.arange(len(rows)))
            or not (np.diff(rows[:, 1]) > 0).all()
            or not np.allclose(rows[:, 2], 10. ** rows[:, 1], rtol=1e-12, atol=0)):
        raise ValueError("Invalid grid.txt. Expected ordered, zero-based IDs and matching abundances.")
    return rows


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_batch(folder, mode, index, count, seed, batch):
    """Authenticate input and output bytes even when a previous run has the same length."""
    executable = folder / ("simulate.exe" if os.name == "nt" else "simulate")
    target = folder / "runs" / f"{mode}_{index:03d}_{batch:02d}.bin"
    manifest = target.with_suffix(".json")
    inputs = [folder / name for name in ("grid.txt", "split.txt", "inverse.bin")] + [executable]
    command = [mode, str(index), str(count), str(seed)]
    identity = {"command": command, "sha256": {p.name: digest(p) for p in inputs}}
    if target.is_file() and target.stat().st_size == 4 * count and manifest.is_file():
        expected = json.dumps({**identity, "output_sha256": digest(target)}, sort_keys=True)
        if manifest.read_bytes() == expected.encode("utf-8"):
            return
    target.parent.mkdir(exist_ok=True)
    # A crash between replacements cannot validate the new file against an old digest.
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        subprocess.run([str(executable), *command, str(staged)], cwd=folder, check=True)
        if staged.stat().st_size != 4 * count:
            raise ValueError(f"Incomplete {target.name}")
        record = Path(tmp) / manifest.name
        record.write_text(json.dumps({**identity, "output_sha256": digest(staged)}, sort_keys=True),
                          encoding="utf-8")
        staged.replace(target)
        record.replace(manifest)
