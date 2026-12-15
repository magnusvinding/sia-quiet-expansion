"""Simulate the supplementary histories conditional on being outside."""

from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np

from history_runner import ROOT, run_history

OUT = ROOT / "outside_histories"


def jobs_for_outside():
    path = ROOT / "outside_jobs.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    nodes = json.loads((ROOT / "node_results.json").read_text(encoding="utf-8"))
    jobs = [
        r for r in nodes
        if r["v"] < 1 and r["noutside"] < 500 and np.exp(-r["mu"] * r["v"] ** 3) > 1e-12
    ]
    path.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    return jobs


def run(pair):
    i, job = pair
    output = OUT / f"v{job['v']:.3f}_y{job['y']:.3f}.tsv"
    count = 20000 if job["ek"] < 1000 else 2000
    return run_history(
        output, "simulate_outside", job["mu"] * (1 - job["v"] ** 3), job["v"], 1,
        count, 20261118000 + i * 100003, 3, job["ek"],
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    jobs = jobs_for_outside()
    with ThreadPoolExecutor(max_workers=7) as pool:
        for k, status in enumerate(pool.map(run, enumerate(jobs)), start=1):
            print(k, len(jobs), status, flush=True)
