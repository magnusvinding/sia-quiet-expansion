"""Re-run the recovered full-posterior and realized-origin estimators for a benchmark shape."""

import argparse
import hashlib
import json
import runpy
import shutil
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if not TYPE_CHECKING and __spec__ is None:  # Also support python analysis/rebuild_full.py
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .common import (
    MAIN,
    PRIORS,
    ROOT,
    compile_sampler,
    executable_path,
    replay_environment,
    simulation_cache,
)
from .paths import clear_reports, output_directory

ENGINE = ROOT / "original" / "full_posterior"
DEFAULT_CACHE = ROOT / "data" / "full"
CACHE_FILES = ("geometry.npz", "summary.npz", "quantile_jobs.csv", "spatial_draws.txt")
PROXY_GROUPS = "proxy_groups.npz"
OLSON_SUPPLEMENTS = {
    "tail_draws.txt": "f10f6e30c5ee4e67383207f83f55316f2799658a9378787ea86c0f1e1486d828",
    "broad_draws.txt": "f98b12e92823a2a6d6186de839077ea6d503794906bfce6d187408c6430f3b15",
}


def cache_files(directory: Path) -> tuple[str, ...]:
    """Preserve additional diagnostics while accepting older four-file caches."""
    extras = (PROXY_GROUPS, *OLSON_SUPPLEMENTS)
    return CACHE_FILES + tuple(name for name in extras if (directory / name).is_file())


# Padding above the maximum physical age for the two elapsed-time histograms.
# These reproduce the bin edges used in the distributed runs.
AGE_PADDING_GYR = {"hanson": 0.020, "olson": 0.020, "cook": 0.005}


MANIFEST = "manifest.json"
# The distributed histories predate the manifest. Check their expected budgets
# independently so that dropping a whole trailing replicate cannot pass unnoticed.
ARCHIVED_BUDGETS = {"hanson": (32, 32, 16), "olson": (32, 12, 8), "cook": (128, 32, 16)}


def checksum(path: Path) -> str:
    """Hash text independently of Git's checkout line endings."""
    if path.suffix in {".csv", ".txt", ".py", ".cpp", ".hpp"}:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_cache(directory: Path, shape: str, *, bundled: bool = False) -> None:
    """Check a staged copy, including all fingerprints for newly generated runs."""
    manifest = directory / MANIFEST
    budget = ARCHIVED_BUDGETS[shape] if bundled else None
    present = {name for name in OLSON_SUPPLEMENTS if (directory / name).is_file()}
    if present and (shape != "olson" or present != set(OLSON_SUPPLEMENTS)):
        raise ValueError("The two Olson supplements belong together and require Olson geometry")
    if bundled and not (directory / PROXY_GROUPS).is_file():
        raise ValueError("Missing archived histogram groups")
    if bundled and shape == "olson":
        for name, fingerprint in OLSON_SUPPLEMENTS.items():
            if name not in present or checksum(directory / name) != fingerprint:
                raise ValueError(f"Missing or altered archived Olson supplement {name}")
    if manifest.is_file():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if (
            not isinstance(saved, dict)
            or type(saved.get("format")) is not int
            or saved["format"] != 1
            or saved.get("shape") != shape
        ):
            raise ValueError(f"Incompatible {shape} cache manifest")
        if saved.get("sha256") != {name: checksum(directory / name) for name in cache_files(directory)}:
            raise ValueError(f"{shape} cache files do not match {MANIFEST}")
        power = saved.get("direct_power")
        if type(power) is not int or not 1 <= power <= 30:
            raise ValueError(f"Invalid direct sampling power in {MANIFEST}")
        seeds, direct = saved.get("batch_seeds"), saved.get("direct_batches")
        if (
            not isinstance(seeds, list)
            or len(seeds) < 8
            or not all(isinstance(s, dict) for s in seeds)
            or type(direct) is not int
            or direct < 2
        ):
            raise ValueError(f"Invalid batch schedule in {MANIFEST}")
        budget = (len(seeds), direct, 2**power)
    if budget:
        with np.load(directory / "summary.npz") as summary:
            batches = len(summary["mom"])
        jobs = pd.read_csv(directory / "quantile_jobs.csv")
        if (batches, jobs.rep.nunique(), len(jobs)) != (budget[0], budget[1], 12 * budget[1] * budget[2]):
            raise ValueError(f"Incomplete {shape} batch or replicate schedule")


def staged_scripts(shape: str) -> dict[str, Path]:
    """Map each staged script to its source, including the shape-specific rates.py."""
    scripts = {p.name: p for p in ENGINE.glob("*.py")}
    if shape == "olson":
        scripts["rates.py"] = ROOT / "original/olson_grid/rates.py"
    elif shape == "hanson":
        scripts["rates.py"] = ROOT / "analysis/hanson_rate.py"
    return scripts


def source_checksums(work: Path, shape: str) -> dict[str, str]:
    """Identify sources by repository path and hash the actual staged Python copies."""
    files = {source: work / name for name, source in staged_scripts(shape).items()}
    for path in (
        ENGINE / "full_history.cpp",
        ENGINE / "measure_origins.cpp",
        *(ROOT / "model").glob("*.hpp"),
        ROOT / "analysis/common.py",
        ROOT / "analysis/rebuild_full.py",
    ):
        files[path] = path
    return {path.relative_to(ROOT).as_posix(): checksum(files[path]) for path in sorted(files)}


def publish_cache(work: Path, cache: Path, args: argparse.Namespace) -> None:
    """Validate all files before making a new generation visible in one rename."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
        staged = Path(tmp) / args.shape
        staged.mkdir()
        files = cache_files(work)
        for name in files:
            # Only the summary contains the full, intermediate group histograms.
            # Preserve the sampler's exact geometry and the compact proxy groups.
            if name == "summary.npz":
                with np.load(work / name) as saved:
                    np.savez_compressed(
                        staged / name, **{k: saved[k] for k in saved.files if k != "group_hist"}
                    )
            else:
                shutil.copyfile(work / name, staged / name)
        schedule = json.loads((work / "draws/schedule.json").read_text(encoding="utf-8"))
        hashes = {name: checksum(staged / name) for name in files}
        if hashes["geometry.npz"] != schedule["inputs"].get("geometry.npz"):
            raise ValueError("The sampled geometry changed before cache publication")
        metadata = {
            "format": 1,
            "shape": args.shape,
            "power": schedule["power"],
            "batch_seeds": [batch["seeds"] for batch in schedule["batches"]],
            "direct_batches": args.direct_batches,
            "direct_power": args.direct_power,
            "proposal_seeds": json.loads((work / "proposal_seeds.json").read_text(encoding="utf-8")),
            "sampler_inputs": schedule["inputs"],
            "source_sha256": source_checksums(work, args.shape),
            "sha256": hashes,
        }
        (staged / MANIFEST).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        check_cache(staged, args.shape)
        export(work, args.shape, staged)
        staged.rename(cache)
    # A failed cache commit must leave any separate results directory untouched.
    if args.out.resolve() != cache:
        export(work, args.shape, args.out)


def cache_source(shape: str, base: Path | None = None) -> Path:
    """Only an implicit cache may use the original Cook archive."""
    path = (DEFAULT_CACHE if base is None else base) / shape
    if base is None and shape == "cook" and not path.exists():
        path = ENGINE
    missing = [name for name in CACHE_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete {shape} cache in {path}. Missing {', '.join(missing)}")
    return path


def invoke(directory: Path, *args: object, quiet: bool = False) -> None:
    """Run a staged Python calculation, keeping its error stream visible."""
    subprocess.run(
        [sys.executable, *map(str, args)],
        cwd=directory,
        stdout=subprocess.DEVNULL if quiet else None,
        env=replay_environment(),
        check=True,
    )


def setup(directory: Path, shape: str) -> None:
    """Stage the historical scripts with the requested shape’s rate function."""
    for name, source in staged_scripts(shape).items():
        shutil.copyfile(source, directory / name)
    shutil.copyfile(ENGINE / "previous_uniform_speed.csv", directory / "previous_uniform_speed.csv")


def replay(directory: Path, shape: str, source: Path, *, quiet: bool = False) -> None:
    """Recompute the realized counts and dates from the selected run in isolation."""
    setup(directory, shape)
    for name in cache_files(source):
        shutil.copyfile(source / name, directory / name)
    if (source / MANIFEST).is_file():
        shutil.copyfile(source / MANIFEST, directory / MANIFEST)
    check_cache(directory, shape, bundled=source in (DEFAULT_CACHE / shape, ENGINE))
    invoke(directory, "correct_quantiles.py", "correct", quiet=quiet)


def simulate(directory: Path, shape: str, args: argparse.Namespace) -> None:
    """Generate the geometry, first-stage batches and realized histories in a fresh directory."""
    setup(directory, shape)
    invoke(directory, "prepare_speed.py")
    invoke(directory, "geometry_tables.py", "--age-padding-gyr", AGE_PADDING_GYR[shape])
    invoke(directory, "prepare_spatial.py")
    for name in ("full_history", "measure_origins"):
        compile_sampler(ENGINE / (name + ".cpp"), executable_path(directory, name))
    invoke(
        directory,
        "run_posterior.py",
        "--batches",
        args.batches,
        "--power",
        args.power,
        "--workers",
        args.workers,
    )
    invoke(directory, "summarize.py")
    invoke(
        directory,
        "correct_quantiles.py",
        "prepare",
        "--batches",
        args.direct_batches,
        "--power",
        args.direct_power,
    )
    invoke(
        directory,
        "correct_quantiles.py",
        "simulate",
        "--workers",
        args.workers,
        "--limit",
        args.direct_batches,
    )
    if shape == "olson" and (args.direct_batches, args.direct_power) == (12, 3):
        for stage in ("supplement", "broad"):
            invoke(directory, "correct_quantiles.py", stage, "--workers", args.workers)
    invoke(directory, "correct_quantiles.py", "correct")


def export(directory: Path, shape: str, out: Path) -> None:
    """Check the second-stage targets against the saved percentiles and write both posterior tables."""
    # Resolve the selected engine without mutating the caller's import path.
    engine = runpy.run_path(str(directory / "summarize.py"))
    labels, units = engine["labels"], engine["units"]
    scenarios, QPRIORS, P05 = engine["scenarios"], engine["QPRIORS"], engine["P05"]
    # As in original/full_posterior/export_results.py, use each run's own
    # percentiles. Older histograms do not record their bin edges.
    with np.load(directory / "summary.npz") as summary:
        moments = summary["mom"]
        quantiles = summary["quantiles"]
    realized = pd.read_csv(directory / "realized_quantiles.csv")
    jobs = pd.read_csv(directory / "quantile_jobs.csv")
    if (
        not np.isfinite(moments).all()
        or not np.isfinite(quantiles).all()
        or not np.isfinite(realized.estimate).all()
    ):
        raise ValueError(f"{shape}: nonfinite posterior data")
    if len(realized) != 12 or not realized.replicates.eq(jobs.rep.nunique()).all():
        raise ValueError(f"{shape}: incomplete realized launch histories")
    summaries = []
    for j, prior in enumerate(PRIORS):
        values = scenarios(j, moments.mean(axis=0)[j])
        for n, qprior in enumerate(QPRIORS):
            for k in range(8):
                summaries.append([shape, prior, qprior, 1 + k // 4, 1 + k % 4, values[n, k]])
    clear_reports(out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        summaries, columns=["shape", "mu0_prior", "q_prior", "figure", "category", "posterior_percent"]
    ).to_csv(out / (shape + "_full_outcomes.csv"), index=False)
    rows = []
    for j, prior in enumerate(PRIORS):
        for i, (label, unit) in enumerate(zip(labels, units, strict=True)):
            values = quantiles[j, i]
            if i in (1, 2):
                # Only launch counts and dates have a second-stage correction.
                direct = realized[(realized.mu0_prior == prior) & (realized.metric == i)].sort_values("p")
                np.testing.assert_array_equal(direct.p.to_numpy(), P05)
                np.testing.assert_allclose(
                    direct.proxy.to_numpy(),
                    values,
                    rtol=1e-12,
                    atol=0,
                    err_msg=f"{shape} {prior} panel {i + 1}: inconsistent histogram scale",
                )
                values = direct.estimate.to_numpy()
            rows.append([shape, prior, i + 1, label, unit, *values])
    pd.DataFrame(
        rows, columns=["shape", "mu0_prior", "panel", "quantity", "unit", "p05", "median", "p95"]
    ).to_csv(out / (shape + "_conditional_full.csv"), index=False)


def main() -> None:
    """Replay a validated cache or sample a new one for a single emergence shape."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shape", choices=MAIN)
    p.add_argument(
        "--cache",
        type=Path,
        help="parent of the shape directory, required with --simulate. Replay defaults to bundled data",
    )
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--work", type=Path, help="new directory for intermediate histories")
    p.add_argument(
        "--out",
        type=Path,
        help="table directory (default: shape cache for simulations, reproduced for replay)",
    )
    p.add_argument("--batches", type=int, default=128)
    p.add_argument("--power", type=int, default=17)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--direct-batches", type=int, default=32)
    p.add_argument("--direct-power", type=int, default=4)
    args = p.parse_args()
    if (
        args.batches < 8
        or args.direct_batches < 2
        or args.workers < 1
        or not 1 <= args.power <= 52
        or not 1 <= args.direct_power <= 30
    ):
        p.error(
            "Use at least eight spatial batches, two direct batches, positive workers, "
            "power 1-52 and direct power 1-30."
        )
    if args.simulate:
        targets = (Path(args.shape) / name for name in (*CACHE_FILES, PROXY_GROUPS, *OLSON_SUPPLEMENTS))
        args.cache = simulation_cache(p, args.cache, targets)
        cache = args.cache / args.shape
        if cache.exists() or cache.is_symlink():
            p.error(f"Choose a new --cache directory. Retaining existing {cache}.")
        if args.out is None:
            args.out = cache
        elif cache in args.out.resolve().parents:
            p.error("Use the shape directory itself or a separate --out directory.")
    else:
        if args.out is None:
            args.out = Path.cwd() / "reproduced"
        if args.cache is not None:
            args.cache = args.cache.resolve()
        try:
            cache = cache_source(args.shape, args.cache)
        except FileNotFoundError as error:
            p.error(str(error))
        print(f"Reading {args.shape} data from {cache}", flush=True)
    try:
        args.out = output_directory(args.out)
        if args.work:
            args.work = output_directory(args.work)
    except ValueError as error:
        p.error(str(error))
    if args.work:
        # Publishing a new run renames a complete directory into the shape
        # cache. Creating a work directory there would occupy the destination.
        shape_cache = cache.resolve()
        if args.work.is_relative_to(shape_cache) or shape_cache.is_relative_to(args.work):
            p.error(f"Choose a --work directory separate from the {args.shape} cache at {shape_cache}.")
        args.work.mkdir(parents=True, exist_ok=False)
    work_context = nullcontext(args.work) if args.work else tempfile.TemporaryDirectory()
    with work_context as tmp:
        work = Path(tmp)
        if args.simulate:
            print(f"Writing {args.shape} data to {cache}", flush=True)
            simulate(work, args.shape, args)
            publish_cache(work, cache, args)
        else:
            replay(work, args.shape, cache)
            export(work, args.shape, args.out)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        # The child has already written its diagnostic to the inherited stderr.
        raise SystemExit(error.returncode) from None
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from None
