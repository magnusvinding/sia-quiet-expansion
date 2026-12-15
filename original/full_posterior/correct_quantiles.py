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
from quantile_inversion import fit_quantile, positive_tail
from history_inputs import JOB_FIELDS, read_draws, read_jobs, write_jobs
from summarize import masses, quantile, geometry, ROOT, histogram_specs, P05, bins, PRIORS

MEASURE_ORIGINS = ROOT / ("measure_origins.exe" if os.name == "nt" else "measure_origins")


# For the large Olson count, most draws with v^3 above 0.18 exceed
# the prior ceiling. Retain the full-support component for valid weighting.
TAIL_FRACTION = 0.75
TAIL_VOLUME = 0.18
BROAD_SCALE = 4.


def speed_volume(u):
    """Inverse CDF of a mixture of U(0, 1) and U(0, TAIL_VOLUME)."""
    boundary = TAIL_FRACTION + (1 - TAIL_FRACTION) * TAIL_VOLUME
    if u <= boundary:
        return u * TAIL_VOLUME / boundary
    return (u - TAIL_FRACTION) / (1 - TAIL_FRACTION)


def speed_ratio(v3):
    """Density of the extra speed proposal relative to the original 3v²."""
    return 1 - TAIL_FRACTION + (v3 <= TAIL_VOLUME) * (TAIL_FRACTION / TAIL_VOLUME)


def make_jobs(nb=32, per=16, *, tail_prior=None, broad=False):
    """Generate the balanced schedule or the independent Olson count supplement."""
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
    tail = tail_prior is not None
    if tail:
        # Same t_2 kernels as the two upper count proposals. Use disjoint
        # Sobol scrambles and native seeds, and keep the original schedule intact.
        base = 108001907 if broad else 91250003
        seeds = [base + 1000003 * (1 - tail_prior) + rep * 7949 for rep in range(nb)]
    for j in range(2):
        for metric in (1, 2):
            for ip in range(3):
                if tail and (j, metric, ip) != (tail_prior, 1, 2):
                    continue
                target = anchors[j, metric - 1, ip]
                for rep in range(nb):
                    group = rep if tail else rep * 12 + 6 * j + 3 * (metric - 1) + ip
                    samp = qmc.Sobol(2, scramble=True, seed=seeds[group]).random_base2(
                        int(np.log2(per))
                    )
                    for k, (sv, sz) in enumerate(samp):
                        v = (speed_volume(sv) if tail else sv) ** (1 / 3)
                        v3 = v**3
                        v_density = 3 * v * v * (speed_ratio(v3) if tail else 1.)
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
                        if broad:
                            width *= BROAD_SCALE
                        t = stdtrit(2, sz)
                        log_z = center + width * t
                        rid = group * per + k + (100_000 * ((5 if broad else 3) - tail_prior) if tail else 0)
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
    if tail:
        return df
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


def tail_jobs(jobs, *, broad=False):
    """One scrambled 512-point net per prior and archived replicate."""
    if not np.isclose(geometry()["S"], 1542.1306345502474, rtol=1e-6):
        raise ValueError("The upper-tail supplement requires Olson geometry")
    if len(jobs) != 1152 or jobs.rep.nunique() != 12:
        raise ValueError("The Olson supplement requires the original 12 by 96 schedule")
    return pd.concat([make_jobs(nb=12, per=512, tail_prior=j, broad=broad) for j in (0, 1)], ignore_index=True)


def simulate(workers, limit, *, tail=False, broad=False):
    G = geometry()
    df = read_jobs(ROOT, G)
    if tail or broad:
        df = tail_jobs(df, broad=broad)
    out = ROOT / ("broad_draws.txt" if broad else "tail_draws.txt" if tail else "spatial_draws.txt")
    existing = read_draws(out, df, G["t"], partial=True).id
    if len(existing):
        with out.open("rb") as stream:
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                raise ValueError(f"Unterminated last record in {out.name}")
    use = df[(df.mu > 0) & ~(df.id.isin(existing)) & (df.rep < limit)]
    use = use.sample(frac=1, random_state=708901).reset_index(drop=True)
    batches = [use.iloc[i : i + 6] for i in range(0, len(use), 6)]
    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(direct, b) for b in batches]), 1):
            f.write(fut.result())
            f.flush()
            if i % 100 == 0:
                print(f"Completed {i}/{len(batches)} spatial batches.", flush=True)


def estimate_quantiles():
    """Reconstruct the percentiles and their errors from the scheduled draws."""
    G = geometry()
    with np.load(ROOT / "summary.npz") as st:
        hist = st["hist"]
        proxy_se = st["q_se"]
        moms = st["mom"].mean(0)
    groups = {}
    if (ROOT / "proxy_groups.npz").is_file():
        with np.load(ROOT / "proxy_groups.npz") as archive:
            groups = dict(archive)
        if len(groups) != 12:
            raise ValueError("Incomplete histogram groups")
    jobs = read_jobs(ROOT, G)
    draws = read_draws(ROOT / "spatial_draws.txt", jobs, G["t"])
    targets = jobs.groupby(["j", "metric", "ip"]).target.first()
    extra = 0.
    supplements = ("tail_draws.txt", "broad_draws.txt")
    present = [name for name in supplements if (ROOT / name).is_file()]
    if present and len(present) != len(supplements):
        raise ValueError("Both tail_draws.txt and broad_draws.txt are required for Olson supplements")
    if present:
        group_size = len(jobs) / len(targets)
        base_jobs = jobs
        for is_broad, name in enumerate(supplements):
            plan = tail_jobs(base_jobs, broad=bool(is_broad))
            additional = read_draws(ROOT / name, plan, G["t"])
            extra = len(plan) / (2 * group_size)
            jobs = pd.concat([jobs, plan], ignore_index=True)
            draws = pd.concat([draws, additional], ignore_index=True)
    df = jobs.merge(draws, on="id", how="left", validate="one_to_one")
    df.loc[df.mu == 0, ["J", "K", "tmed"]] = 0
    print("Independent completed spatial replicates", jobs.rep.nunique(), flush=True)
    # Balance the twelve original proposals and any supplements so all draws can
    # contribute to every percentile. Out-of-range draws have mu = 0 and
    # zero weight. Keep them in the mean so it averages over all proposals.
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
    broad_q = np.zeros(len(df))
    for key, target in targets.items():
        metric = key[1]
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
        kernel = (1 + 0.5 * dev**2) ** (-1.5) / (2 * np.sqrt(2) * width)
        prob_q += kernel
        if key[1:] == (1, 2):
            # Balance by scheduled sample counts, including the zero-weight
            # draws. The supplement has a different speed proposal.
            prob_q += extra * speed_ratio(v3) * kernel
            wider = (1 + 0.5 * (dev / BROAD_SCALE)**2) ** (-1.5) / (2 * np.sqrt(2) * width * BROAD_SCALE)
            broad_q += extra * speed_ratio(v3) * wider
    jac = mu * (len(targets) + 4 * extra) / (3 * v * v * (prob_q + broad_q))
    all_p = masses(np.maximum(mu, 1e-300))
    result = []
    rep = df.rep.to_numpy()
    k = df.K.to_numpy()
    w0 = df.J.to_numpy() / (1 + k)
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

        args = old, metric == 1, axis, base_cdf, prob, actual, m, weight, rep
        saved = groups[f"groups_{j}_{metric}_{ip}"] if groups else None
        estimate, even, odd, se, scale, hist_se = fit_quantile(*args, saved=saved)
        narrower, wider = (fit_quantile(*args, scale=factor)[0] for factor in (0.5, 2.))
        at = np.floor(old) if metric == 1 else old
        xt = at + 0.5 if metric == 1 else at
        cross = (actual <= at) != (m <= xt)
        positive = {}
        if extra and (metric, ip) == (1, 2):
            # Also compare the independent direct samples before pooling. They
            # share the first-stage proxy histogram and its normalization.
            for is_broad, label in enumerate(("focused", "broad")):
                choose = (df.j == j) & (df.id >= 200_000) & ((df.id >= 400_000) == bool(is_broad))
                sample = df[choose]
                counts = sample.K.to_numpy()
                predicted = sample.m.to_numpy()
                w = all_p[j][0][choose] * sample.jac.to_numpy() * w0[choose] / (moms[j, 0] - moms[j, 2])
                fit = fit_quantile(old, True, axis, base_cdf, prob, counts, predicted, w, sample.rep.to_numpy())
                positive[label + "_estimate"] = fit[0]
                positive[label + "_correction_SE"] = fit[3]
                if is_broad:
                    for width in (4, 8, 12):
                        positive[f"positive_{width}"] = positive_tail(
                            old, axis, base_cdf, prob, predicted, counts, w, width=width
                        )
        result.append(
            dict(
                mu0_prior=PRIORS[j],
                metric=metric,
                p=prob,
                proxy=old,
                estimate=estimate,
                correction=estimate - old,
                correction_SE=se,
                proxy_SE=proxy_se[j, metric, ip],
                histogram_SE=hist_se,
                combined_SE=np.hypot(se, hist_se) if hist_se is not None else None,
                even_estimate=even,
                odd_estimate=odd,
                half_window_estimate=narrower,
                double_window_estimate=wider,
                window_multiplier=scale,
                crossing_histories=int(np.sum(weight * cross != 0)),
                replicates=jobs.rep.nunique(),
                **positive,
            )
        )
    return pd.DataFrame(result)


def correct():
    res = estimate_quantiles()
    res.to_csv(ROOT / "realized_quantiles.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prepare", "simulate", "supplement", "broad", "correct"])
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--batches", type=int, default=32, help="independent proposal batches for prepare")
    p.add_argument("--power", type=int, default=4, help="log2 proposals per target per batch for prepare")
    args = p.parse_args()
    try:
        if args.command == "prepare":
            if args.batches < 2 or not 1 <= args.power <= 30:
                p.error("Use at least two batches and a power between 1 and 30.")
            make_jobs(args.batches, 2**args.power)
        elif args.command in ("simulate", "supplement", "broad"):
            simulate(args.workers, args.limit, tail=args.command == "supplement", broad=args.command == "broad")
        else:
            correct()
    except (ValueError, OSError) as exc:
        p.error(str(exc))
