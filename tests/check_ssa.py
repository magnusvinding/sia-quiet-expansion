"""Compare the complete fresh SSA run against the archived probabilities and errors."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ARCHIVE = Path(__file__).resolve().parents[1] / "original/ssa/results.csv"
KEYS = ["shape", "reference", "speed", "p_prior", "mu0_prior", "q_prior"]


def check(path: Path) -> None:
    if path.samefile(ARCHIVE):
        raise ValueError("Choose a freshly generated SSA table")
    fresh, saved = (
        pd.read_csv(p).set_index(KEYS, verify_integrity=True).sort_index() for p in (path, ARCHIVE)
    )
    if len(fresh) != 224 or not fresh.index.equals(saved.index) or not fresh.columns.equals(saved.columns):
        raise ValueError("Unexpected SSA columns or parameter combinations")
    if not np.isfinite(fresh.to_numpy()).all() or not np.isfinite(saved.to_numpy()).all():
        raise ValueError("Nonfinite SSA estimates")
    for col in saved:
        # Jackknife errors subtract near-identical percentages. Absolute
        # roundoff in this diagnostic can exceed the tiny error itself.
        atol = 2e-12 if col.endswith("_se") else 0
        np.testing.assert_allclose(fresh[col], saved[col], rtol=1e-8, atol=atol, err_msg=col)
    print("All 224 SSA rows match the archived estimates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    check(parser.parse_args().table)
