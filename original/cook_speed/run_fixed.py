"""Run four independent sets of the common-speed fixed-count simulation."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def run(i):
    target = ROOT / "fixed_runs" / f"batch-{i}.csv"
    temp = target.with_suffix(".partial")
    subprocess.run(["./small_counts", str(i), str(temp)], cwd=ROOT, check=True)
    temp.replace(target)


def main():
    (ROOT / "fixed_runs").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, range(4)))


if __name__ == "__main__":
    main()
