"""Re-run the recovered full-posterior and realized-origin estimators for a benchmark shape."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from common import MAIN, ROOT, simulation_compiler

ENGINE = ROOT/"original"/"full_posterior"
CACHE_FILES = ("geometry.npz", "summary.npz", "quantile_jobs.csv", "spatial_draws.txt")


def invoke(directory, *args):
    subprocess.run([sys.executable, *map(str, args)], cwd=directory,
                   env={**os.environ, "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1"}, check=True)


def setup(directory, shape):
    for p in (*ENGINE.glob("*.py"), *ENGINE.glob("*.cpp")):
        shutil.copy(p, directory/p.name)
    if shape == "olson":
        shutil.copy(ROOT/"original"/"olson_grid"/"rates.py", directory/"rates.py")
    elif shape == "hanson":
        shutil.copy(Path(__file__).with_name("hanson_rate.py"), directory/"rates.py")
    shutil.copy(ENGINE/"previous_uniform_speed.csv", directory/"previous_uniform_speed.csv")


def simulate(directory, shape, args):
    setup(directory, shape)
    for filename in ("prepare_speed.py", "geometry_tables.py", "prepare_spatial.py"):
        invoke(directory, filename)
    compiler = simulation_compiler()
    for name in ("full_history", "measure_origins"):
        subprocess.run([compiler, "-O3", "-std=c++17", name+".cpp", "-o", name], cwd=directory, check=True)
    invoke(directory, "run_posterior.py", "--batches", args.batches, "--power", args.power, "--workers", args.workers)
    invoke(directory, "summarize.py")
    invoke(directory, "-c", f"from correct_quantiles import make_jobs; make_jobs({args.direct_batches}, {2**args.direct_power})")
    invoke(directory, "correct_quantiles.py", "simulate", "--workers", args.workers, "--limit", args.direct_batches)
    invoke(directory, "correct_quantiles.py", "correct")


def export(directory, shape, out):
    import numpy as np
    import pandas as pd
    from common import PRIORS, Q_PRIORS
    sys.path.insert(0, str(directory))
    from summarize import labels, units, quantile, scenarios, QPRIORS
    summary = np.load(directory/"summary.npz")
    realized = pd.read_csv(directory/"realized_quantiles.csv")
    summaries = []
    moments = summary["mom"]
    for j, prior in enumerate(PRIORS):
        values = scenarios(j, moments.mean(axis=0)[j])
        for n, qprior in enumerate(QPRIORS):
            for k in range(8):
                summaries.append([shape, prior, qprior, 1+k//4, 1+k%4, values[n,k]])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries, columns=["shape","mu0_prior","q_prior","figure","category","posterior_percent"]).to_csv(
        out/(shape+"_full_outcomes.csv"),index=False)
    rows = []
    for j, prior in enumerate(PRIORS):
        for i, (label, unit) in enumerate(zip(labels, units)):
            values = quantile(summary["hist"][j, i], i)
            if i in (1, 2):
                values = realized[(realized.mu0_prior==prior)&(realized.metric==i)].sort_values("p").estimate
            rows.append([shape, prior, i+1, label, unit, *values])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["shape","mu0_prior","panel","quantity","unit","p05","median","p95"]).to_csv(
        out/(shape+"_conditional_full.csv"),index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("shape", choices=MAIN)
    p.add_argument("--cache", type=Path, default=ROOT/"data"/"full")
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--work", type=Path, help="new directory for intermediate histories")
    p.add_argument("--out", type=Path, default=ROOT/"replication_results")
    p.add_argument("--batches", type=int, default=128)
    p.add_argument("--power", type=int, default=17)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--direct-batches", type=int, default=32)
    p.add_argument("--direct-power", type=int, default=4)
    args=p.parse_args()
    if args.batches<8 or args.direct_batches<2 or min(args.workers,args.direct_power,args.power)<1:
        p.error("Use at least eight spatial batches, two direct batches and positive workers and powers.")
    if args.work:
        args.work.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        work = args.work.resolve() if args.work else Path(tmp)
        cache = args.cache.resolve()/args.shape
        if args.simulate:
            simulate(work, args.shape, args)
            cache.mkdir(parents=True, exist_ok=True)
            for name in CACHE_FILES:
                if name.endswith(".npz"):
                    import numpy as np
                    with np.load(work/name) as saved:
                        np.savez_compressed(cache/name, **{k: saved[k] for k in saved.files if k != "group_hist"})
                else:
                    shutil.copy(work/name,cache/name)
        else:
            setup(work, args.shape)
            source = ENGINE if args.shape == "cook" and not cache.exists() else cache
            for name in CACHE_FILES:
                shutil.copy(source/name, work/name)
            invoke(work, "correct_quantiles.py", "correct")
        export(work, args.shape, args.out)


if __name__=="__main__":
    main()
