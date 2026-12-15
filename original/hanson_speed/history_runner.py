"""Stage speed simulations so an interrupted job cannot become a cached history."""

import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def check_history(path, count):
    with path.open("rb") as stream:
        if stream.readline().split() != [b"K", b"J", b"N"] or sum(1 for _ in stream) != count:
            raise ValueError(f"Incomplete history {path}. Expected {count} rows of K, J, N.")


def run_history(output, sampler, mu, speed, cut, count, seed, check, mean_k):
    if output.exists():
        check_history(output, count)
        return output.name + " reused"

    executable = ROOT / (sampler + (".exe" if os.name == "nt" else ""))
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        command = [
            executable, ROOT / "birth_cdf.tsv", str(mu), str(speed), str(cut), str(count),
            str(seed), "1", staged, str(check), str(mean_k),
        ]
        run = subprocess.run(command, capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(f"{sampler} failed for {output.name}: {run.stderr}")
        check_history(staged, count)
        staged.replace(output)
    return run.stdout.strip() + f" v={speed}"
