"""Re-run the recovered full-posterior and realized-origin estimators for a benchmark shape."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from common import MAIN, PRIORS, ROOT, simulation_compiler

ENGINE = ROOT/"original"/"full_posterior"
CACHE_FILES = ("geometry.npz", "summary.npz", "quantile_jobs.csv", "spatial_draws.txt")
# Padding above the maximum physical age for the two elapsed-time histograms.
# These reproduce the bin edges used in the distributed runs.
AGE_PADDING_GYR = {"hanson": .020, "olson": .020, "cook": .005}


def cache_source(shape, base=ROOT/"data"/"full"):
    path = base/shape
    return ENGINE if shape == "cook" and not path.exists() else path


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
    invoke(directory, "prepare_speed.py")
    invoke(directory, "geometry_tables.py", "--age-padding-gyr", AGE_PADDING_GYR[shape])
    invoke(directory, "prepare_spatial.py")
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
    sys.path.insert(0, str(directory))
    from summarize import labels, units, scenarios, QPRIORS, P05
    # As in original/full_posterior/export_results.py, use each run's own
    # percentiles. Older histograms do not record their bin edges.
    with np.load(directory/"summary.npz") as summary:
        moments = summary["mom"]
        quantiles = summary["quantiles"]
    realized = pd.read_csv(directory/"realized_quantiles.csv")
    jobs = pd.read_csv(directory/"quantile_jobs.csv")
    targets = quantiles[jobs.j, jobs.metric, jobs.ip]
    np.testing.assert_allclose(jobs.target.to_numpy(), targets, rtol=1e-12, atol=0,
                               err_msg=f"{shape}: launch histories target a different run")
    if len(realized) != 12 or not realized.replicates.eq(jobs.rep.nunique()).all():
        raise ValueError(f"{shape}: incomplete realized launch histories")
    summaries = []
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
            values = quantiles[j, i]
            if i in (1, 2):
                # Only launch counts and dates have a second-stage correction.
                direct = realized[(realized.mu0_prior==prior)&(realized.metric==i)].sort_values("p")
                np.testing.assert_array_equal(direct.p.to_numpy(), P05)
                np.testing.assert_allclose(direct.proxy.to_numpy(), values, rtol=1e-12, atol=0,
                                           err_msg=f"{shape} {prior} panel {i+1}: inconsistent histogram scale")
                values = direct.estimate.to_numpy()
            rows.append([shape, prior, i+1, label, unit, *values])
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
            source = cache_source(args.shape, args.cache.resolve())
            for name in CACHE_FILES:
                shutil.copy(source/name, work/name)
            invoke(work, "correct_quantiles.py", "correct")
        export(work, args.shape, args.out)


if __name__=="__main__":
    main()
