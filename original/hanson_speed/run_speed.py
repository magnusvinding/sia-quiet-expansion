"""Simulate the scheduled speed nodes, reusing previously completed histories."""

from concurrent.futures import ThreadPoolExecutor
import json
import time

from history_runner import ROOT, run_history

OUT = ROOT / "histories"


def run(pair):
    i, job = pair
    output = OUT / f"v{job['v']:.3f}_y{job['y']:.3f}.tsv"
    return run_history(
        output, "simulate_fast", job["mu"], job["v"], job["cut"], job["n"],
        job.get("seed", 20261117000 + i * 100003), 0, job["ek"],
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    jobs = json.loads((ROOT / "jobs.json").read_text(encoding="utf-8"))
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=7) as pool:
        for k, status in enumerate(pool.map(run, enumerate(jobs)), start=1):
            print(k, len(jobs), round(time.monotonic() - start, 1), status, flush=True)
