from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess

import numpy as np
import pandas as pd

FIRST_JOBS = [(i, b) for b in range(4) for i in range(13, 18)]
FIRST_REPEATS = 200
# The sampler in first_origin.cpp stratifies the birth CDF and radial volume.
TIME_EDGES = (0, 1e-5, 1e-4, .001, .005, .02, .08, .25, .6, 1)
RADIUS_EDGES = (0, .0005, .003, .015, .05, .125, .3, .6, 1)
STRATUM_MASS = np.outer(np.diff(TIME_EDGES), np.diff(RADIUS_EDGES))


def read_first_batch(path):
    """Validate each batch separately before pooling first-origin histograms."""
    data = pd.read_csv(path)
    fields = ["time_bin", "radius_bin", "K", "J", "count"]
    if (list(data) != ["time_bin", "radius_bin", "stratum_mass", "K", "J", "count"]
            or not isinstance(data.index, pd.RangeIndex) or data.empty
            or not all(pd.api.types.is_integer_dtype(data[col]) for col in fields)):
        raise ValueError(f"{path}: malformed first-origin histogram")
    nt, nr = STRATUM_MASS.shape
    if (not data.time_bin.between(0, nt - 1).all() or not data.radius_bin.between(0, nr - 1).all()
            or not data.K.ge(1).all() or not data.J.isin([0, 1]).all()
            or not data["count"].between(1, FIRST_REPEATS).all()
            or data.duplicated(["time_bin", "radius_bin", "K", "J"]).any()):
        raise ValueError(f"{path}: invalid or duplicated first-origin record")
    bins = data.time_bin.to_numpy(), data.radius_bin.to_numpy()
    totals = np.zeros(STRATUM_MASS.shape, dtype=np.int64)
    np.add.at(totals, bins, data["count"].to_numpy())
    if (totals != FIRST_REPEATS).any():
        t, r = np.argwhere(totals != FIRST_REPEATS)[0]
        raise ValueError(f"{path}: expected {FIRST_REPEATS} samples in time bin {t}, "
                         f"radius bin {r}, found {totals[t, r]}")
    if not np.allclose(data.stratum_mass.to_numpy(dtype=float), STRATUM_MASS[bins], rtol=1e-12, atol=0):
        raise ValueError(f"{path}: incorrect first-origin stratum mass")
    return data


def run(task):
    i,b=task
    dest=Path(f'runs/first_{i:02d}_{b}.csv')
    if dest.exists():
        read_first_batch(dest)
        return
    temp = dest.with_suffix('.part')
    executable = Path.cwd() / ("first_origin.exe" if os.name == "nt" else "first_origin")
    subprocess.run([executable, str(i), str(FIRST_REPEATS), str(27547791+40147*i+71139319*b), str(temp)],check=True)
    read_first_batch(temp)
    temp.replace(dest)

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(run,FIRST_JOBS))
