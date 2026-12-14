"""Generate independent batches of outside-conditioned geometric histories."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parent
SPEEDS=(("0.9",35),("0.5",400),("0.1",65536),("uniform",65536))
SEEDS=((927731,1.5),(8104973,1.5),(29450291,2.0))


def run(spec, staging):
    speed, cap, seed, fraction = spec
    target = staging / f"{speed}-{seed}.csv"
    environment = dict(os.environ, OMP_NUM_THREADS="4")
    args=[str(ROOT/"outside_histograms"), str(fraction), str(seed), str(target),
          speed, str(cap)]
    subprocess.run(args, check=True, cwd=ROOT, env=environment)
    # Older binaries can report success after writing just the header.
    with target.open() as stream:
        if stream.readline().strip() != "n,batch,scenario,k,histories" or not stream.readline().strip():
            raise ValueError(f"Missing histogram data in {target.name}. Check inputs/jobs.csv.")
    print(f"Finished v={speed}, seed {seed}",flush=True)
    return target


def main():
    histories = ROOT / "histories"
    histories.mkdir(exist_ok=True)
    specs = [(speed,cap,seed,fraction) for seed,fraction in SEEDS for speed,cap in SPEEDS]
    # Keep the existing set intact if any seed or speed fails.
    with tempfile.TemporaryDirectory(dir=histories) as tmp:
        with ThreadPoolExecutor(max_workers=2) as pool:
            files = list(pool.map(lambda spec: run(spec, Path(tmp)), specs))
        for file in files:
            file.replace(histories / file.name)


if __name__=="__main__":
    main()
