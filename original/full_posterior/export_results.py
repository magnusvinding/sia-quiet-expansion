"""Write the eighty plot records, with probabilities in percent."""

import csv
import json
import numpy as np
import pandas as pd
from history_inputs import read_draws, read_jobs
from summarize import geometry, ROOT, PRIORS, QPRIORS, P05, labels, units, STELLAR_DENSITY, parameters


def realized_panels(real, stat):
    """Pair each corrected percentile with the uncertainty from the same fit."""
    panels = {}
    grouped = (ROOT / "proxy_groups.npz").is_file()
    for j, prior in enumerate(PRIORS):
        for metric in (1, 2):
            rows = real[(real.mu0_prior == prior) & (real.metric == metric)].sort_values("p")
            if (not np.array_equal(rows.p, P05)
                    or not np.allclose(rows.proxy, stat["quantiles"][j, metric], rtol=1e-12, atol=0)):
                raise ValueError(f"{prior}, metric {metric}: unexpected percentile targets")
            values = rows.estimate.to_numpy()
            if not np.isfinite(values).all() or np.any(np.diff(values) < 0):
                raise ValueError(f"{prior}, metric {metric}: invalid realized quantiles")
            # A proxy's sampling error is not the error of the corrected
            # quantile. Unequal groups cannot supply the histogram component.
            if grouped:
                errors = rows.combined_SE.to_numpy(dtype=float)
                if not np.isfinite(errors).all() or (errors < 0).any():
                    raise ValueError(f"{prior}, metric {metric}: invalid combined_SE")
            else:
                if rows.combined_SE.notna().any():
                    raise ValueError("Unexpected combined_SE without histogram groups")
                errors = [None] * len(P05)
            panels[j, metric] = values, errors
    return panels


def main():
    T0, S, H = parameters()
    with np.load(ROOT / "summary.npz") as data:
        stat = dict(data)
    real = pd.read_csv(ROOT / "realized_quantiles.csv")
    if "combined_SE" not in real:
        # The archived CSV predates monotone inversion. Refit in memory when
        # this exporter is run directly, leaving that historical input intact.
        from correct_quantiles import estimate_quantiles
        real = estimate_quantiles()
    jobs = read_jobs(ROOT, geometry())
    direct = read_draws(ROOT / "spatial_draws.txt", jobs, geometry()["t"])
    if not (len(real) == 12 and real.replicates.eq(jobs.rep.nunique()).all()):
        raise ValueError("Incomplete realized launch histories")
    panels = realized_panels(real, stat)
    out = ROOT / "Cook-full-SIA-posterior.csv"
    labels12 = [
        [
            "Inside quiet-expansionist territory",
            "Quiet expansion in our past light cone, yet to reach us",
            "Other civilizations in our past light cone, none expanded",
            "No other civilization in our past light cone",
        ],
        [
            "Inside quiet territory, intrinsic non-expansion",
            "Inside quiet territory, expansion prevented",
            "Outside quiet territory, intrinsic non-expansion",
            "Outside quiet territory, initiates expansion",
        ],
    ]
    cols = [
        "figure",
        "series_or_panel",
        "mu0_prior",
        "q_prior",
        "quantity",
        "unit",
        "posterior_percent",
        "p05",
        "median",
        "p95",
        "MW_equivalents_per_comoving_Gly3",
        "posterior_percent_MC_SE_pp",
        "p05_MC_SE",
        "median_MC_SE",
        "p95_MC_SE",
    ]
    qrows = []
    with out.open("w", newline="", encoding="utf-8") as f:
        write = csv.DictWriter(f, fieldnames=cols)
        write.writeheader()
        for fig, labs in enumerate(labels12, 1):
            for j, prior in enumerate(PRIORS):
                for k, qp in enumerate(QPRIORS):
                    for i, label in enumerate(labs):
                        idx = 4 * (fig - 1) + i
                        write.writerow(
                            dict(
                                figure=fig,
                                series_or_panel=i + 1,
                                mu0_prior=prior,
                                q_prior=qp,
                                quantity=label,
                                unit="percent",
                                posterior_percent=f"{stat['posterior'][j, k, idx]:.10g}",
                                posterior_percent_MC_SE_pp=f"{stat['p_se'][j, k, idx]:.4g}",
                            )
                        )
        for j, prior in enumerate(PRIORS):
            for i, (label, unit) in enumerate(zip(labels, units, strict=True)):
                if (j, i) in panels:
                    val, se = panels[j, i]
                else:
                    val, se = stat["quantiles"][j, i], stat["q_se"][j, i]
                if not (val[0] <= val[1] <= val[2]):
                    raise ValueError("Unordered posterior quantiles")
                qrows.append(val.tolist())
                row = dict(
                    figure=3,
                    series_or_panel=i + 1,
                    mu0_prior=prior,
                    q_prior="All four (inside quiet territory)",
                    quantity=label,
                    unit=unit,
                )
                if i in (0, 4):
                    row["MW_equivalents_per_comoving_Gly3"] = f"{STELLAR_DENSITY:.12g}"
                for key, v, e in zip(("p05", "median", "p95"), val, se, strict=True):
                    row[key] = f"{v:.10g}"
                    row[key + "_MC_SE"] = e if (j, i) in panels else f"{e:.4g}"
                write.writerow(row)

    d = pd.read_csv(out)
    if not (len(d) == 80 and not d.duplicated(["figure", "series_or_panel", "mu0_prior", "q_prior"]).any()):
        raise ValueError("Incomplete or duplicated posterior rows")
    groups = d[d.figure < 3].groupby(["figure", "mu0_prior", "q_prior"]).posterior_percent.sum()
    if not (len(groups) == 16 and abs(groups - 100).max() < 1.0e-7):
        raise ValueError("Outcome percentages do not sum to 100")
    conditional = d[d.figure == 3]
    if not (len(conditional) == 16
        and (conditional.p05 <= conditional["median"]).all()
        and (conditional["median"] <= conditional.p95).all()):
        raise ValueError("Missing or unordered conditional percentiles")
    valid = json.loads((ROOT / "validation.json").read_text(encoding="utf-8"))
    valid.update(
        quantile_proposal_draws=len(jobs),
        accepted_parameter_domain_spatial_histories=len(direct),
        fixed_cell_validation_histories=int(
            pd.DataFrame(valid["fixed_cell_history_checks"]).groupby(["mu", "v"]).histories.first().sum()
        ),
        t0_Gyr=float(T0),
        light_cone_shape_integral=float(S),
        time_integral_of_h_Gyr=float(H),
        density_MW_equivalents_per_comoving_Gly3=STELLAR_DENSITY,
        largest_relative_realized_count_quantile_correction=float(
            abs(real.loc[real.metric == 1, "correction"] / real.loc[real.metric == 1, "proxy"]).max()
        ),
        largest_absolute_launch_date_quantile_correction_Gyr=float(
            abs(real.loc[real.metric == 2, "correction"]).max()
        ),
    )
    (ROOT / "run_checks.json").write_text(json.dumps(valid, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(out.name, len(d), "rows; conditional estimates in figure order")
    print(conditional[["mu0_prior", "quantity", "p05", "median", "p95"]].to_string(index=False))


if __name__ == "__main__":
    main()
