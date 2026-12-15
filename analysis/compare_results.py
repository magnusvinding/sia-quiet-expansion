"""Compare all 51 regenerated scientific tables with the published ones."""

import argparse
import csv
from pathlib import Path

import numpy as np

from common import ROOT
from result_tables import LAYOUT, read_table


def absolute_tolerance(column, published):
    # Subtracting nearly equal results leaves roundoff on the scale of the
    # operands. Only these diagnostics need an absolute tolerance.
    if column == "absolute_quadrature_change":
        # Both log bounds subtract mu/8. Allow roundoff on that scale.
        return 2e-15 * published["mu"].to_numpy()
    if column in {"independent_q_bin_closure", "quadrature_relative_change"}:
        return 1e-14
    if column.endswith("_diff_pp"):
        return 1e-12
    # A nonzero probability can be far smaller than machine epsilon.
    return 0.0


def compare_table(name, fresh, published):
    keys = LAYOUT[name][1].split()
    if not fresh.columns.equals(published.columns):
        raise ValueError("column names or order differ")
    fresh, published = (table.sort_values(keys, ignore_index=True) for table in (fresh, published))
    for column in published:
        got, expected = fresh[column], published[column]
        if got.dtype != expected.dtype:
            raise ValueError(f"{column} changed type from {expected.dtype} to {got.dtype}")
        if expected.dtype.kind == "f":
            same = np.isclose(got, expected, rtol=1e-8, atol=absolute_tolerance(column, published),
                              equal_nan=True)
        else:
            same = got.eq(expected).to_numpy()
        if not same.all():
            i = np.flatnonzero(~same)[0]
            key = ", ".join(f"{k}={published.at[i, k]}" for k in keys)
            raise ValueError(f"{column} at {key}: published {expected[i]}, regenerated {got[i]}")


def compare_results(fresh):
    failures = []
    for name in LAYOUT:
        filename = f"{name}.csv"
        try:
            compare_table(name, read_table(fresh / filename), read_table(ROOT / "replication_results" / filename))
        except (OSError, ValueError, KeyError, csv.Error) as error:
            failures.append(f"{filename}: {error}")
    if failures:
        raise SystemExit("Published table comparison failed:\n" + "\n".join(failures))
    print(f"All {len(LAYOUT)} published tables match the regenerated ones.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory of tables written by reproduce.py")
    compare_results(parser.parse_args().directory)
