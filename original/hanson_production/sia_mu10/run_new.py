"""Regenerate new production samples; eight threads by default."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from prepare_new import main

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "sia_highmu/prior/extracted/sia_shifted_run"


def run():
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or "c++"
    binary = ROOT / ("simulate_fast.exe" if os.name == "nt" else "simulate_fast")
    threads = sys.argv[1] if len(sys.argv) > 1 else "8"
    subprocess.run(
        [
            compiler,
            "-O3",
            "-std=c++17",
            "-fopenmp",
            str(ROOT / "simulate_fast.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    rows = main()
    for row in rows:
        for seed in [20261111103, 20261111197]:
            subprocess.run(
                [
                    str(binary),
                    str(PRIOR / "birth_cdf.tsv"),
                    str(row["mu"]),
                    ".5",
                    str(row["cut_cdf"]),
                    "200",
                    str(seed),
                    threads,
                    str(ROOT / f"production_{row['mu']:g}_{seed}.tsv"),
                    "0",
                    str(row["EK"]),
                ],
                check=True,
            )
    subprocess.run([sys.executable, str(ROOT / "analyze_tables.py")], check=True)


if __name__ == "__main__":
    run()
