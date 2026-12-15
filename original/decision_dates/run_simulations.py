"""Generate independent batches of outside-conditioned geometric histories."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import tempfile

if __spec__ is not None and __spec__.parent:
    from .inputs.histograms import SEEDS, SPEEDS, read_histogram, read_schedule
else:
    from inputs.histograms import SEEDS, SPEEDS, read_histogram, read_schedule

ROOT=Path(__file__).resolve().parent


def run(spec, staging, jobs):
    speed, cap, seed, fraction = spec
    target = staging / f"{speed}-{seed}.csv"
    environment = dict(os.environ, OMP_NUM_THREADS="4")
    executable = ROOT / ("outside_histograms.exe" if os.name == "nt" else "outside_histograms")
    args = [str(executable), str(fraction), str(seed), str(target), speed, str(cap)]
    subprocess.run(args, check=True, cwd=ROOT, env=environment)
    read_histogram(target, jobs)
    print(f"Finished v={speed}, seed {seed}",flush=True)
    return target


def main():
    jobs = read_schedule(ROOT)
    histories = ROOT / "histories"
    histories.mkdir(exist_ok=True)
    specs = [(speed,cap,seed,fraction) for seed,fraction in SEEDS for speed,cap in SPEEDS]
    # Keep the existing set intact if any seed or speed fails.
    with tempfile.TemporaryDirectory(dir=histories) as tmp:
        with ThreadPoolExecutor(max_workers=2) as pool:
            files = list(pool.map(lambda spec: run(spec, Path(tmp), jobs), specs))
        for file in files:
            file.replace(histories / file.name)


if __name__=="__main__":
    main()
