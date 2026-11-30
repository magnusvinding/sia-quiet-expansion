"""Generate independent batches of outside-conditioned geometric histories."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess

ROOT=Path(__file__).resolve().parent
SPEEDS=(("0.9",35),("0.5",400),("0.1",65536),("uniform",65536))
SEEDS=((927731,1.5),(8104973,1.5),(29450291,2.0))

def run(spec):
    speed, cap, seed, fraction = spec
    target = ROOT / "histories" / f"{speed}-{seed}.csv"
    staging = target.with_suffix(".part")
    environment = dict(os.environ, OMP_NUM_THREADS="4")
    args=[str(ROOT/"outside_histograms"), str(fraction), str(seed), str(staging),
          speed, str(cap)]
    subprocess.run(args, check=True, cwd=ROOT, env=environment)
    staging.replace(target)
    print(f"Finished v={speed}, seed {seed}",flush=True)

if __name__=="__main__":
    (ROOT/"histories").mkdir(exist_ok=True)
    specs=[(speed,cap,seed,fraction) for seed,fraction in SEEDS for speed,cap in SPEEDS]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,specs))

