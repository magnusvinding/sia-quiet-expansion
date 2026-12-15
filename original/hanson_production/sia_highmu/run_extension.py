"""Reproduce the added high-abundance simulation (8 CPU threads by default)."""

import os
from pathlib import Path
import subprocess
import sys
from prepare_extension import main as prepare

ROOT = Path(__file__).resolve().parent


def run():
    rows = prepare()
    threads = sys.argv[1] if len(sys.argv) > 1 else "8"
    subprocess.run(
        [
            os.environ.get("CXX") or "c++",
            "-O3",
            "-std=c++17",
            "-fopenmp",
            str(ROOT / "simulate_tree.cpp"),
            "-o",
            str(ROOT / "simulate_tree"),
        ],
        check=True,
    )
    for mu in [1e5, 1e6, 1e7]:
        row = next(r for r in rows if r["mu"] == mu)
        for seed in [20261111021, 20261111087]:
            subprocess.run(
                [
                    str(ROOT / "simulate_tree"),
                    str(ROOT / "prior/extracted/sia_shifted_run/birth_cdf.tsv"),
                    str(mu),
                    ".5",
                    str(row["cut_cdf"]),
                    "3000",
                    str(seed),
                    threads,
                    str(ROOT / f"production_{mu:g}_{seed}.tsv"),
                    "0",
                ],
                check=True,
            )
    subprocess.run([sys.executable, str(ROOT / "analyze_extension.py")], check=True)


if __name__ == "__main__":
    run()
