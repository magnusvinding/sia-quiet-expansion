"""Regenerate the production calculations and tables.

Usage: python run_all.py [threads] [--extend-small-q]
Use --extend-small-q in a fresh working copy to run only the two extended
mu=10,000 histories. The default command keeps the historical schedules.
The fixed temperature schedules in the archive were chosen in independent
pilot runs; do not adapt them to the production populations when reproducing
the stated unbiased-estimator lower bounds. Full reproduction is expensive.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parent
THREADS = "4"
# particles, moves per stage, replicates, initial seed, seed increment
FIXED_JOBS = {
    1000: (512, 1500, 4, 7259671, 135173),
    10000: (64, 750, 2, 8249671, 295173),
}


def run(args, log=None):
    print("Running", args, flush=True)
    if log:
        with open(ROOT / log, "w", encoding="utf-8") as f:
            subprocess.run(args, cwd=ROOT, stderr=f, check=True)
    else:
        subprocess.run(args, cwd=ROOT, check=True)


# Zero-based, 10,000-draw blocks. These two orders reproduce the archived
# half-sample counts. All other jobs use increasing block indices.
ARCHIVED_BLOCK_ORDER = {
    "base0.1": (*range(49), 50, 49, *range(51, 100)),
    "base1000_more": (0, 1, 2, 3, 5, 4, 6, 7, 8, 9),
}


def program(name):
    return str(ROOT / (name + (".exe" if os.name == "nt" else "")))


def run_ordinary(name, mu, samples, seed):
    job = ROOT / f"{name}.job"
    spec = f"{mu} .5 {samples} {seed} 1 1\n0 1\n0 1\n{mu}\n"
    if name in ARCHIVED_BLOCK_ORDER:
        spec += "block_order " + " ".join(map(str, ARCHIVED_BLOCK_ORDER[name])) + "\n"
    job.write_text(spec, encoding="utf-8")
    run([program("simulate"), "birth_cdf.tsv", job.name, f"{name}.tsv", THREADS, "compact"])


def run_fixed(mu, *, extend=False):
    particles, moves, reps, seed, jump = FIXED_JOBS[mu]
    prefix = "extended" if extend else "fixed"
    for j in range(reps):
        name = f"{prefix}{mu}_{j}"
        args = [
            program("tempered"), "first_birth_cdf.tsv", f"{name}.tsv", str(mu), ".5", "0",
            str(particles), str(moves), str(seed + j * jump), THREADS, f"schedule{mu}_fixed.txt",
        ]
        if extend:
            args.append("--extend-small-q")
        run(args, f"{name}.log")


def compile_sampler(name):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or "c++"
    run([compiler, "-std=c++17", "-O3", "-fopenmp", f"{name}.cpp", "-o", program(name)])


def main(*, extend=False):
    run([sys.executable, "prepare_cosmology.py"])
    compile_sampler("tempered")
    import first_origin as f

    u = np.unique(np.r_[0, np.geomspace(1e-24, 1e-5, 20001), (1 - np.cos(np.linspace(0, np.pi, 200001))) / 2])
    eta = f.inv(u)
    eta[0] = f.eta5
    eta[-1] = f.eta0
    np.savetxt(ROOT / "first_birth_cdf.tsv", np.c_[u, eta], fmt="%.17g")
    if extend:
        run_fixed(10000, extend=True)
        return

    run([sys.executable, "geometry.py"])
    for name in ("simulate", "first_origin", "tempered_v2"):
        compile_sampler(name)
    eg = np.linspace(f.eta5, f.eta0, 100001)
    np.savetxt(ROOT / "first_ha.tsv", np.c_[eg, f.ha(eg)], fmt="%.17g")
    x, w = leggauss(32)
    np.savetxt(ROOT / "first_quadrature.tsv", np.c_[x, w], fmt="%.17g")
    f.references()
    kap = str(f.kap)
    for mu, N in [(0.1, 1000000), (1, 1000000), (10, 1000000), (100, 100000), (1000, 10000), (10000, 1000)]:
        run_ordinary(f"base{mu:g}", mu, N, 71110)
    for mu, N in [(1000, 100000), (10000, 10000)]:
        run_ordinary(f"base{mu}_more", mu, N, 667991)
    for mu, theta, smin, N, seed, name in [
        (10, 0.03, 0, 1000000, 114269, "first10low"),
        (100, 0.03, 0, 500000, 14267, "first100low"),
        (100, 0.5, 0, 2000000, 124269, "first100half"),
        (100, 0.65, 0, 2000000, 542919, "first100half_alt"),
        (100, 0.03, 0.125, 1000000, 671166, "shell100low"),
        (100, 0.5, 0.125, 1000000, 671166, "shell100half"),
    ]:
        cells = f.prepare(mu, theta=theta, smin=smin) + ".cells"
        run(
            [
                program("first_origin"),
                cells,
                name + ".tsv",
                str(mu),
                str(theta),
                str(smin),
                ".5",
                str(N),
                str(seed),
                THREADS,
                kap,
                "./",
            ]
        )
    (ROOT / "shell100high.job").write_text("100 .5 200000 154129 1 1\n0 1\n.125 1\n87.5\n", encoding="utf-8")
    run([program("simulate"), "birth_cdf.tsv", "shell100high.job", "shell100high.tsv", THREADS, "compact"])
    for j in range(6):
        run(
            [
                program("tempered_v2"),
                "first_birth_cdf.tsv",
                f"prod100_{j}.tsv",
                "100",
                ".5",
                "0",
                "1024",
                "5000",
                str(194671 + j * 9173),
                THREADS,
            ],
            f"prod100_{j}.log",
        )
    run(
        [
            program("tempered_v2"),
            "first_birth_cdf.tsv",
            "shell1000.tsv",
            "1000",
            ".5",
            ".125",
            "256",
            "1500",
            "99517",
            THREADS,
        ],
        "shell1000.log",
    )
    run(
        [
            program("tempered_v2"),
            "first_birth_cdf.tsv",
            "check_v0.tsv",
            "10",
            "0",
            "0",
            "2048",
            "500",
            "445461",
            THREADS,
        ],
        "check_v0.log",
    )
    for mu in FIXED_JOBS:
        run_fixed(mu)
    run([sys.executable, "assemble.py"])
    run([sys.executable, "validate.py"])
    run([sys.executable, "make_report.py"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("threads", type=int, nargs="?", default=4)
    parser.add_argument("--extend-small-q", action="store_true", help="only run the two extensions to q=0.0001")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    THREADS = str(args.threads)
    main(extend=args.extend_small_q)
