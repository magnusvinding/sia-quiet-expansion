"""Generate and validate the raw Sobol batches before summarizing a run."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from scipy.stats import qmc

ROOT = Path(__file__).resolve().parent
FULL_HISTORY = ROOT / ("full_history.exe" if os.name == "nt" else "full_history")
DRAWS = ROOT / "draws"
PLAN = DRAWS / "schedule.json"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def batch(i: int, power: int, previous: dict) -> dict:
    target = DRAWS / f"batch-{i:03d}.bin"
    expected = (2**power) * 11 * 8
    seeds = {"sobol": 156071 + 104729*i, "sampler": 3674153 + 3419021*i}
    if (previous.get("seeds") == seeds and target.is_file() and target.stat().st_size == expected
            and previous["sha256"] == digest(target)):
        return previous
    sample = qmc.Sobol(7, scramble=True, bits=52, seed=seeds["sobol"]).random_base2(power)
    with tempfile.TemporaryDirectory(dir=DRAWS) as tmp:
        staged = Path(tmp) / target.name
        with staged.open("wb") as stream:
            subprocess.run([FULL_HISTORY, str(seeds["sampler"])], cwd=ROOT,
                           input=sample.astype("<f8").tobytes(), stdout=stream, check=True)
        if staged.stat().st_size != expected:
            raise ValueError(f"Incorrect number of draws for {target.name}")
        record = {"seeds": seeds, "sha256": digest(staged)}
        staged.replace(target)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument("--power", type=int, default=17)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if args.batches < 8 or not 1 <= args.power <= 52 or args.workers < 1:
        parser.error("Use at least eight batches, a power between 1 and 52 and positive workers.")
    DRAWS.mkdir(exist_ok=True)
    inputs = {path.name: digest(path) for path in
              (FULL_HISTORY, Path(__file__), ROOT / "cosmology.bin", ROOT / "inverse.bin", ROOT / "geometry.npz")}
    old = json.loads(PLAN.read_text(encoding="utf-8")) if PLAN.exists() else {}
    reuse = old.get("batches", []) if old.get("inputs") == inputs and old.get("power") == args.power else []

    def run(i):
        return batch(i, args.power, reuse[i] if i < len(reuse) else {})

    # Initialize the shared Sobol direction numbers before workers start.
    qmc.Sobol(7, scramble=False, bits=52, seed=1)
    with ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(run, range(args.batches)))
    plan = {"inputs": inputs, "power": args.power, "batches": records}
    with tempfile.TemporaryDirectory(dir=DRAWS) as tmp:
        staged = Path(tmp) / PLAN.name
        staged.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        staged.replace(PLAN)
    print("Completed", args.batches, "scrambles.", flush=True)


if __name__ == "__main__":
    main()
