"""Paired full-cone simulations near quantile boundaries for realized K and dates.

Continuously sample both speed and launch intensity with a Student-t proposal
of full support in log(mu*v**3). Each replicate measures the exact difference
between the realized and rate-based posterior cumulative distribution functions.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import qmc
from scipy.special import stdtrit
from history_inputs import JOB_FIELDS, read_draws, read_jobs, write_jobs
from summarize import masses, quantile, geometry, ROOT, histogram_specs, P05, bins, PRIORS

MEASURE_ORIGINS = ROOT / ("measure_origins.exe" if os.name == "nt" else "measure_origins")


def make_jobs(nb=32, per=16):
    G = geometry()
    with np.load(ROOT / "summary.npz") as stored:
        anchors = stored["quantiles"][:, [1, 2]]
    lz = G["gz"] * np.log(10)
    lf = np.log(G["f"])
    lg = lz + lf
    date = G["med"]
    slope = np.gradient(lg, lz)
    tslope = np.gradient(date, lz)
    rows = []
    seeds = [5242837 + group * 7949 for group in range(nb * 12)]
    for j in range(2):
        for metric in (1, 2):
            for ip in range(3):
                target = anchors[j, metric - 1, ip]
                for rep in range(nb):
                    group = rep * 12 + 6 * j + 3 * (metric - 1) + ip
                    samp = qmc.Sobol(2, scramble=True, seed=seeds[group]).random_base2(
                        int(np.log2(per))
                    )
                    for k, (sv, sz) in enumerate(samp):
                        v = sv ** (1 / 3)
                        v3 = v**3
                        v_density = 3 * v * v
                        if metric == 1:
                            # At v fixed, mean K = z*f(z)/v^3 is monotone in z.
                            value = np.log(target * v3)
                            center = np.interp(value, lg, lz)
                            if value > lg[-1]:
                                center = lz[-1] + (value - lg[-1]) / slope[-1]
                            width = 1.6 / (np.sqrt(target) * np.interp(center, lz, slope))
                        else:
                            center = np.interp(target, date[::-1], lz[::-1])
                            mk = np.exp(center + np.interp(center, lz, lf)) / v3
                            dens = np.interp(center, lz, G["density_at_median"])
                            width = 0.85 / (np.sqrt(mk) * dens * abs(np.interp(center, lz, tslope)))
                        # A t_2 density covers the entire positive intensity axis;
                        # little computation goes into far-away points that cannot
                        # materially change a percentile.
                        t = stdtrit(2, sz)
                        log_z = center + width * t
                        rid = group * per + k
                        if log_z < np.log(1.0e-15 * v3) or log_z > np.log(1.0e10 * v3):
                            rows.append([rid, j, metric, ip, target, rep, v, 0.0, 0.0, 0.0, 0.0, 0, 0.0])
                            continue
                        mu = np.exp(log_z) / v3
                        m = mu * np.exp(np.interp(log_z, lz, lf))
                        med = np.interp(log_z, lz, date)
                        med_u = np.interp(med, G["t"], G["u"])
                        proposal_z = 1 / (2 * np.sqrt(2)) * (1 + 0.5 * t * t) ** (-1.5) / width
                        jac = mu / (proposal_z * v_density)
                        seed = 329514297 + 777737 * (rid + 1)
                        rows.append([rid, j, metric, ip, target, rep, v, mu, m, med, med_u, seed, jac])
    df = pd.DataFrame(rows, columns=JOB_FIELDS).sort_values("id")
    write_jobs(ROOT, df)
    (ROOT / "proposal_seeds.json").write_text(json.dumps(seeds), encoding="utf-8")
    print(
        len(df),
        "jobs; simulated count 50%, 99%, and max",
        df.m.quantile([0.5, 0.99, 1.0]).to_numpy(),
        flush=True,
    )
    return df


def direct(block):
    text = "".join(
        f"{r.id} {r.mu:.16g} {r.v:.16g} {r.m:.16g} {r.med_u:.16g} {r.seed}\n" for r in block.itertuples()
    )
    out = subprocess.run(
        [MEASURE_ORIGINS], input=text, cwd=ROOT, text=True, stdout=subprocess.PIPE, check=True
    )
    return out.stdout


def simulate(workers, limit):
    G = geometry()
    df = read_jobs(ROOT, G)
    out = ROOT / "spatial_draws.txt"
    existing = read_draws(out, df, G["t"], partial=True).id
    if len(existing):
        with out.open("rb") as stream:
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                raise ValueError("Unterminated last record in spatial_draws.txt")
    use = df[(df.mu > 0) & ~(df.id.isin(existing)) & (df.rep < limit)]
    use = use.sample(frac=1, random_state=708901).reset_index(drop=True)
    batches = [use.iloc[i : i + 6] for i in range(0, len(use), 6)]
    with out.open("a") as f, ThreadPoolExecutor(workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(direct, b) for b in batches]), 1):
            f.write(fut.result())
            f.flush()
            if i % 100 == 0:
                print(f"Completed {i}/{len(batches)} spatial batches.", flush=True)


def correct():
    G = geometry()
    with np.load(ROOT / "summary.npz") as st:
        hist = st["hist"]
        moms = st["mom"].mean(0)
    jobs = read_jobs(ROOT, G)
    draws = read_draws(ROOT / "spatial_draws.txt", jobs, G["t"])
    df = jobs.merge(draws, on="id", how="left", validate="one_to_one")
    df.loc[df.mu == 0, ["J", "K", "tmed"]] = 0
    print("Independent completed spatial replicates", jobs.rep.nunique(), flush=True)
    # Balance all twelve proposal densities so the full set of histories can
    # contribute to every percentile. Out-of-range draws have mu = 0 and
    # zero weight. Keep them in the mean so it averages over all proposals.
    targets = jobs.groupby(["j", "metric", "ip"]).target.first()
    v = df.v.to_numpy()
    v3 = v**3
    mu = df.mu.to_numpy()
    lzm = np.log(np.maximum(mu * v3, 1e-300))
    lz = G["gz"] * np.log(10)
    lf = np.log(G["f"])
    lg = lz + lf
    date = G["med"]
    slope = np.gradient(lg, lz)
    tslope = np.gradient(date, lz)
    prob_q = np.zeros(len(df))
    for (_, metric, _), target in targets.items():
        if metric == 1:
            value = np.log(target * v3)
            center = np.interp(value, lg, lz) + np.maximum(value - lg[-1], 0) / slope[-1]
            width = 1.6 / (np.sqrt(target) * np.interp(center, lz, slope))
        else:
            center = np.interp(target, date[::-1], lz[::-1])
            mk = np.exp(center + np.interp(center, lz, lf)) / v3
            dens = np.interp(center, lz, G["density_at_median"])
            width = 0.85 / (np.sqrt(mk) * dens * abs(np.interp(center, lz, tslope)))
        dev = (lzm - center) / width
        prob_q += 1 / (2 * np.sqrt(2)) * (1 + 0.5 * dev**2) ** (-1.5) / width
    jac = mu * len(targets) / (3 * v * v * prob_q)
    all_p = masses(np.maximum(mu, 1e-300))
    result = []
    rep = df.rep.to_numpy()
    k = df.K.to_numpy()
    w0 = df.J.to_numpy() / (1 + k)
    full = rep >= 0
    for (j, metric, ip), _ in targets.items():
        j, metric, ip = map(int, (j, metric, ip))
        h = hist[j, metric]
        prob = P05[ip]
        old = quantile(h, metric, [prob])[0]
        lo, hi, log = histogram_specs()[metric]
        axis = np.linspace(lo, hi, bins + 1)
        base_cdf = np.r_[0.0, h.cumsum()] / h.sum()
        m = df.m.to_numpy() if metric == 1 else df.med.to_numpy()
        actual = k if metric == 1 else df.tmed.to_numpy()
        weight = all_p[j][0] * jac * w0 / (moms[j, 0] - moms[j, 2])

        def cdf_at(x, use):
            xt = x + 0.5 if metric == 1 else x
            base = np.interp(np.log10(xt) if log else xt, axis, base_cdf)
            paired = (actual <= x).astype(float) - (m <= xt).astype(float)
            return base + np.mean((weight * paired)[use])

        def invert(use):
            if metric == 1:
                left = max(0, int(0.92 * old))
                right = int(1.08 * old) + 2
                while left > 0 and cdf_at(left, use) >= prob:
                    left = max(0, int(left / 1.5) - 1)
                while cdf_at(right, use) <= prob:
                    right = 2 * right + 1
                    if right > 10**12:
                        raise ArithmeticError("Could not bracket the realized-count quantile")
                while right - left > 1:
                    mid = (left + right) // 2
                    if cdf_at(mid, use) < prob:
                        left = mid
                    else:
                        right = mid
                return right
            span = 0.045
            left = old - span
            right = old + span
            while not (cdf_at(left, use) < prob < cdf_at(right, use)):
                span *= 2
                left = max(G["t"][0], old - span)
                right = min(G["t"][-1], old + span)
                if span > G["t"][-1]:
                    raise ArithmeticError("Could not bracket the realized-date quantile")
            for _ in range(35):
                mid = (left + right) / 2
                if cdf_at(mid, use) < prob:
                    left = mid
                else:
                    right = mid
            return (left + right) / 2

        estimate = invert(full)
        # Compute a replicate standard error on the CDF and propagate via its
        # local density. It describes numerical precision, not posterior spread.
        at = np.floor(old) if metric == 1 else old
        xt = at + 0.5 if metric == 1 else at
        cross = (actual <= at).astype(float) - (m <= xt).astype(float)
        diff = pd.Series(weight * cross).groupby(rep).mean().to_numpy()
        d = np.log10(old) if log else old
        span = 0.014 if log else 0.008
        density = (np.interp(d + span / 2, axis, base_cdf) - np.interp(d - span / 2, axis, base_cdf)) / span
        if log:
            density /= np.log(10) * old
        se = diff.std(ddof=1) / np.sqrt(len(diff)) / density
        half = rep % 2 == 0
        result.append(
            dict(
                mu0_prior=PRIORS[j],
                metric=metric,
                p=prob,
                proxy=old,
                estimate=estimate,
                correction=estimate - old,
                correction_SE=se,
                even_estimate=invert(half),
                odd_estimate=invert(~half),
                crossing_histories=int(np.sum(weight * cross != 0)),
                replicates=len(diff),
            )
        )
    res = pd.DataFrame(result)
    res.to_csv(ROOT / "realized_quantiles.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prepare", "simulate", "correct"])
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--limit", type=int, default=32)
    args = p.parse_args()
    try:
        if args.command == "prepare":
            make_jobs()
        elif args.command == "simulate":
            simulate(args.workers, args.limit)
        else:
            correct()
    except (ValueError, OSError) as exc:
        p.error(str(exc))
