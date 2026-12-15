"""Run each independent job and verify the output size before publishing it."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import os
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
data = ROOT / "direct_runs"


def run(row):
    i = int(row[0])
    dest = data / f"{i:03d}.bin"
    expected = 4 * 4 * int(row[-2])
    if dest.exists() and dest.stat().st_size == expected and "--fresh" not in sys.argv:
        return
    temp = dest.with_suffix(".partial")
    executable = ROOT / ("direct.exe" if os.name == "nt" else "direct")
    subprocess.run([executable, "jobs.txt", str(i), str(temp)], cwd=ROOT, check=True)
    if temp.stat().st_size != expected:
        raise RuntimeError(f"incomplete job {i}")
    temp.replace(dest)


def main():
    data.mkdir(exist_ok=True)
    jobs = np.loadtxt(ROOT / "jobs.txt")
    rng = np.random.default_rng(191106)
    rng.shuffle(jobs)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=int(os.getenv("COOK_WORKERS", "7"))) as pool:
        tasks = [pool.submit(run, row) for row in jobs]
        for i, future in enumerate(as_completed(tasks), 1):
            future.result()
            if i % 40 == 0 or i == len(jobs):
                print(i, len(jobs), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
