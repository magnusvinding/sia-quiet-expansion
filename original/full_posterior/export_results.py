"""Write the eighty plot records, with probabilities in percent."""

import csv
import json
import numpy as np
import pandas as pd
from summarize import ROOT, PRIORS, QPRIORS, labels, units, STELLAR_DENSITY, parameters


def main():
    T0, S, H = parameters()
    with np.load(ROOT / "summary.npz") as data:
        stat = dict(data)
    real = pd.read_csv(ROOT / "realized_quantiles.csv")
    jobs = pd.read_csv(ROOT / "quantile_jobs.csv")
    direct = pd.read_csv(ROOT / "spatial_draws.txt", sep=" ", header=None)
    assert direct[0].is_unique and set(direct[0]) == set(jobs.loc[jobs.mu > 0, "id"])
    assert len(real) == 12 and real.replicates.eq(jobs.rep.nunique()).all()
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
            for i, (label, unit) in enumerate(zip(labels, units)):
                val = stat["quantiles"][j, i]
                se = stat["q_se"][j, i].copy()
                if i in (1, 2):
                    r = real[(real.mu0_prior == prior) & (real.metric == i)].sort_values("p")
                    assert len(r) == 3
                    val = r.estimate.to_numpy()
                    # Independent first-stage integration and second-stage spatial
                    # fluctuations are combined for the error on the plotted values.
                    se = np.hypot(se, r.correction_SE.to_numpy())
                assert val[0] <= val[1] <= val[2]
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
                for key, v, e in zip(("p05", "median", "p95"), val, se):
                    row[key] = f"{v:.10g}"
                    row[key + "_MC_SE"] = f"{e:.4g}"
                write.writerow(row)

    d = pd.read_csv(out)
    assert len(d) == 80 and not d.duplicated(["figure", "series_or_panel", "mu0_prior", "q_prior"]).any()
    groups = d[d.figure < 3].groupby(["figure", "mu0_prior", "q_prior"]).posterior_percent.sum()
    assert len(groups) == 16 and abs(groups - 100).max() < 1.0e-7
    conditional = d[d.figure == 3]
    assert (
        len(conditional) == 16
        and (conditional.p05 <= conditional["median"]).all()
        and (conditional["median"] <= conditional.p95).all()
    )
    valid = json.loads((ROOT / "validation.json").read_text())
    valid.update(
        quantile_proposal_draws=len(pd.read_csv(ROOT / "quantile_jobs.csv")),
        accepted_parameter_domain_spatial_histories=len(
            pd.read_csv(ROOT / "spatial_draws.txt", sep=" ", header=None)
        ),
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
    (ROOT / "run_checks.json").write_text(json.dumps(valid, indent=2, allow_nan=False) + "\n")
    print(out.name, len(d), "rows; conditional estimates in figure order")
    print(conditional[["mu0_prior", "quantity", "p05", "median", "p95"]].to_string(index=False))


if __name__ == "__main__":
    main()
