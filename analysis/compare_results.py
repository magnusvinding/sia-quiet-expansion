"""Compare all regenerated scientific tables with the published ones."""

import argparse
import csv
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if not TYPE_CHECKING and __spec__ is None:  # Also support python analysis/compare_results.py
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .common import ROOT
from .paths import is_published
from .result_tables import EXACT_COORDINATES, LAYOUT, read_table


def absolute_tolerance(column: str, published: pd.DataFrame) -> float | np.ndarray:
    """Allow absolute roundoff only in diagnostics that subtract nearly equal values."""
    # Subtracting nearly equal results leaves roundoff on the scale of the
    # operands. Only these diagnostics need an absolute tolerance.
    if column == "absolute_quadrature_change":
        # Both log bounds subtract mu/8. Allow roundoff on that scale.
        return 2e-15 * published["mu"].to_numpy()
    if column in {"independent_q_bin_closure", "quadrature_relative_change"}:
        return 1e-14
    if column == "difference_percentage_points":
        # Two estimates near 100% can differ by only a few millionths of a
        # percentage point. Reusing the same estimate must still give exact zero.
        return np.where(published["separate_estimate"].to_numpy(), 1e-12, 0.0)
    if column == "batch_SE_pp":
        # The jackknife centers 36 nearly identical posterior percentages.
        return 1e-12
    if column.endswith("_diff_pp"):
        return 1e-12
    # A nonzero probability can be far smaller than machine epsilon.
    return 0.0


def compare_table(name: str, fresh: pd.DataFrame, published: pd.DataFrame) -> None:
    """Align parameter keys and report the first differing cell in the table."""
    keys = LAYOUT[name][1].split()
    if not fresh.columns.equals(published.columns):
        raise ValueError("column names or order differ")
    fresh, published = (table.sort_values(keys, ignore_index=True) for table in (fresh, published))
    for column in published.columns:
        got, expected = fresh[column], published[column]
        if got.dtype != expected.dtype:
            raise ValueError(f"{column} changed type from {expected.dtype} to {got.dtype}")
        if expected.dtype.kind == "f" and column not in EXACT_COORDINATES:
            same = np.isclose(
                got, expected, rtol=1e-8, atol=absolute_tolerance(column, published), equal_nan=True
            )
        else:
            same = got.eq(expected).to_numpy()
        if not same.all():
            i = np.flatnonzero(~same)[0]
            key = ", ".join(f"{k}={published.at[i, k]}" for k in keys)
            raise ValueError(f"{column} at {key}: published {expected[i]}, regenerated {got[i]}")


def compare_results(fresh: Path) -> None:
    """Compare distinct copies, including when either directory contains links."""
    baseline = ROOT / "replication_results"
    if not fresh.is_dir():
        raise ValueError(f"Results directory does not exist or is not a directory: {fresh}")
    if fresh.samefile(baseline) or is_published(fresh):
        raise ValueError(
            "Cannot compare the published directory with itself or use bundled results as fresh output. "
            "Use reproduce.py --out reproduced."
        )
    failures = []
    for name in LAYOUT:
        filename = f"{name}.csv"
        try:
            if (fresh / filename).samefile(baseline / filename):
                raise ValueError("the regenerated and published files are the same file")
            compare_table(name, read_table(fresh / filename), read_table(baseline / filename))
        except (OSError, ValueError, KeyError, csv.Error) as error:
            failures.append(f"{filename}: {error}")
    if failures:
        raise SystemExit("Published table comparison failed:\n" + "\n".join(failures))
    print(f"All {len(LAYOUT)} published tables match the regenerated ones.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory of tables written by reproduce.py")
    try:
        compare_results(parser.parse_args().directory)
    except ValueError as error:
        parser.error(str(error))
