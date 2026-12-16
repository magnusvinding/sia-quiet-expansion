"""Independent explicit-history and analytic checks of the marked-cone sampler."""

import io
import json
import os
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import qmc
from scipy.integrate import quad
from scipy.special import ndtr
from summarize import geometry, ROOT, PRIORS, QPRIORS, SOFT_NORM, masses

VALIDATION_ORIGINS = ROOT / ("validation_origins.exe" if os.name == "nt" else "validation_origins")
FULL_HISTORY = ROOT / ("full_history.exe" if os.name == "nt" else "full_history")


def fixed_cells():
    G = geometry()
    ans = []
    for i, (mu, v, n) in enumerate(
        [(1.0, 0.5, 24000), (12.0, 0.75, 16000), (90.0, 0.45, 8500), (1800.0, 0.85, 1800)]
    ):
        z = mu * v**3
        x = np.log10(z)
        m = mu * np.exp(np.interp(x, G["gz"], np.log(G["f"])))
        time = np.interp(x, G["gz"], G["med"])
        med_u = np.interp(time, G["t"], G["u"])
        inp = "".join(
            f"{j} {mu} {v} {m:.16g} {med_u:.16g} {83622 + 30833 * i + 9973 * j}\n" for j in range(n)
        )
        pr = subprocess.run(
            [VALIDATION_ORIGINS],
            input=inp,
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        _, K, J, median, _, birth, arrival, distance = np.loadtxt(io.StringIO(pr.stdout)).T
        u = 1 / (1 + K)
        wi = J * u
        out = (1 - J) * u
        s = qmc.Sobol(7, scramble=True, bits=52, seed=465362 + i).random_base2(18)
        s[:, 0] = (np.log10(mu) + 2) / 12
        s[:, 1] = v
        r = subprocess.run(
            [FULL_HISTORY, str(452969 + 89071 * i)],
            cwd=ROOT,
            input=s.astype("<f8").tobytes(),
            capture_output=True,
            check=True,
        )
        a = np.frombuffer(r.stdout, dtype="<f8").reshape(len(s), 11)
        jac = 12 * np.log(10) * mu
        wq = a[:, 3] / jac
        oq = a[:, 4] / jac
        iq = a[:, 5] / jac
        bs = np.interp(a[:, 6], G["u"], G["t"])
        ar = np.interp(a[:, 7], G["u"], G["t"])

        def comp(label, direct, reference, mu=mu, v=v, n=n):
            av, ref = direct.mean(), np.asarray(reference).mean()
            se = np.sqrt(
                direct.var(ddof=1) / len(direct)
                + (np.var(reference, ddof=1) / len(reference) if np.ndim(reference) else 0)
            )
            ans.append(
                dict(
                    mu=mu,
                    v=v,
                    histories=n,
                    quantity=label,
                    spatial_mean=float(av),
                    independent_reference=float(ref),
                    SE=float(se),
                    z_score=float((av - ref) / se) if se > 0 else (0.0 if av == ref else None),
                )
            )

        comp("K", K, m)
        comp("P(reached)", J, -np.expm1(-z))
        comp("uniform q likelihood", u, wq)
        comp("outside likelihood", out, oq)
        comp("inside likelihood", wi, iq)
        for src, pred, label in [
            (birth, bs, "birth"),
            (arrival, ar, "arrival"),
            (distance, a[:, 8], "distance"),
        ]:
            cut = np.median(src[J > 0])
            comp("inside & " + label + " <= " + str(round(cut, 4)), wi * (src <= cut), iq * (pred <= cut))
    return ans


def main():
    with np.load(ROOT / "summary.npz") as archive:
        data = dict(archive)
    post = data["posterior"]
    sims = data["mom"]
    reference = pd.read_csv(ROOT / "previous_uniform_speed.csv")
    comp = []
    for j, prior in enumerate(PRIORS):
        for k, label in enumerate(QPRIORS):
            ref = reference[(reference.iloc[:, 0] == prior) & (reference.iloc[:, 1] == label)].iloc[0, 3]
            comp.append(
                dict(
                    mu0_prior=prior,
                    q_prior=label,
                    current=float(post[j, k, -1]),
                    previous=float(ref),
                    difference_pp=float(post[j, k, -1] - ref),
                )
            )
    y = np.array([-5.0, -1.0, 0.0, 4.3, 6.7, 7.3, 9.6, 9.9999])
    ts = masses(10.0**y)
    maxdiff = 0.0
    for j in (0, 1):
        for s, out in zip(y, ts[j][1], strict=True):
            val = quad(
                lambda x, s=s, j=j: 10.0 ** (s - x) * (1 / 11 if j == 0 else ndtr(7 - x) / SOFT_NORM),
                max(-1.0, s),
                10,
                epsabs=1e-14,
            )[0]
            maxdiff = max(maxdiff, abs(val - out))
    # Fresh validation runs have the same sampling schedule as the summarizer.
    schedule = ROOT / "draws/schedule.json"
    full_prior_samples = None  # Older retained summaries do not record the draw power.
    if schedule.exists():
        plan = json.loads(schedule.read_text(encoding="utf-8"))
        power = plan.get("power")
        if type(power) is not int or not 1 <= power <= 52 or len(plan["batches"]) != len(sims):
            raise ValueError("Full-posterior summary and sampling schedule disagree")
        full_prior_samples = len(sims) * 2**power
    rc = fixed_cells()
    # The two estimators use different conditional Poisson constructions.
    d = sims[:, :, 4] - (sims[:, :, 0] - sims[:, :, 2])
    dse = d.std(axis=0, ddof=1) / np.sqrt(len(d))
    res = dict(
        full_prior_samples=full_prior_samples,
        independent_scrambles=len(sims),
        max_outcome_row_sum_discrepancy_pp=float(
            max(abs(post[:, :, :4].sum(axis=2) - 100).max(), abs(post[:, :, 4:8].sum(axis=2) - 100).max())
        ),
        max_inside_split_discrepancy_pp=float(abs(post[:, :, 4:6].sum(axis=2) - post[:, :, 0]).max()),
        max_MC_SE_figures_1_2_percentage_points=float(data["p_se"][:, :, :8].max()),
        exact_tail_moment_vs_direct_quadrature_max_error=float(maxdiff),
        first_controller_evidence_relative_difference=(
            d.mean(0) / (sims[:, :, 0] - sims[:, :, 2]).mean(0)
        ).tolist(),
        first_controller_evidence_z_score=(d.mean(0) / dse).tolist(),
        previous_Cook_uniform_v_q90_crosscheck=comp,
        fixed_cell_history_checks=rc,
    )
    (ROOT / "validation.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        "Previous independent Cook run max difference (percentage points)",
        max(abs(r["difference_pp"]) for r in comp),
    )
    print("Fixed-cell spatial / marked-cone checks")
    print(
        pd.DataFrame(rc)[
            ["mu", "v", "quantity", "spatial_mean", "independent_reference", "z_score"]
        ].to_string(index=False)
    )
    if not (maxdiff < 1.0e-12
        and res["max_outcome_row_sum_discrepancy_pp"] < 1e-10
        and all(a["z_score"] is not None and abs(a["z_score"]) < 6 for a in rc)):
        raise ValueError("Posterior normalization or fixed-cell cross-check failed")


if __name__ == "__main__":
    main()
