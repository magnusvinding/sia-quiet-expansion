"""Reproduce the added high-abundance simulation (8 CPU threads by default)."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from prepare_extension import main as prepare

ROOT = Path(__file__).resolve().parent


def run():
    sys.path.insert(0, str(ROOT.parent))
    from history_files import sample_history, MIDDLE_SEEDS

    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or "c++"
    binary = ROOT / ("simulate_tree.exe" if os.name == "nt" else "simulate_tree")
    rows = prepare()
    threads = sys.argv[1] if len(sys.argv) > 1 else "8"
    subprocess.run(
        [
            compiler,
            "-O3",
            "-std=c++17",
            "-fopenmp",
            str(ROOT / "simulate_tree.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    for mu in [1e5, 1e6, 1e7]:
        row = next(r for r in rows if r["mu"] == mu)
        for seed in MIDDLE_SEEDS:
            target = ROOT / f"production_{mu:g}_{seed}.tsv"
            sample_history(
                target, 3000,
                [
                    str(binary),
                    str(ROOT / "prior/extracted/sia_shifted_run/birth_cdf.tsv"),
                    str(mu),
                    ".5",
                    str(row["cut_cdf"]),
                    "3000",
                    str(seed),
                    threads,
                    target,
                    "0",
                ],
                resume=False,
            )
    subprocess.run([sys.executable, str(ROOT / "analyze_extension.py")], check=True)


if __name__ == "__main__":
    run()
