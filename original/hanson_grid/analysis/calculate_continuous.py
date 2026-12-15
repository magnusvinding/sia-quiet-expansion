"""Continuous log-uniform emergence prior and spike-plus-uniform q priors.

q integration is analytic in every retained history.  Emergence integration
uses analytic mean counts and a converged interpolation of the small
Monte Carlo correction.  Plotting surfaces use the corresponding normalized
Laplace transforms, rather than smoothing discrete posterior probabilities.
"""

import json
import math
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import simpson

from likelihood_core import (
    Integrands,
    LN10,
    MU_EDGES,
    Q_EDGES,
    ROOT,
    expected_K,
    g,
    grid_nodes,
    metadata,
    node_data,
    quad_grid,
)

OUT = ROOT / "output"


def calculate(mask, order=16):
    f = Integrands(mask)
    ys, ws = quad_grid(order)
    mu = 10.0**ys
    v = f(ys)
    integrated = np.array(
        [
            np.sum(
                ws[(ys >= a) & (ys < b), None]
                * mu[(ys >= a) & (ys < b), None]
                * v[(ys >= a) & (ys < b), :10],
                axis=0,
            )
            for a, b in zip(range(-1, 10), range(0, 11), strict=True)
        ]
    )
    total = np.sum(ws * mu * v[:, 10])
    high = np.sum(ws * mu * v[:, 11])
    atom = (np.exp(-MU_EDGES[:-1]) - np.exp(-MU_EDGES[1:])) / LN10
    z0 = atom.sum()
    records = []
    for name, label, eps in [
        ("A", "Skeptical", 0.01),
        ("B", "Very skeptical", 0.001),
        ("C", "Extremely skeptical", 0.0001),
    ]:
        # Constants e/11 cancel from all posterior probabilities.
        z = (1 - eps) * z0 + eps * total
        joint = np.column_stack([(1 - eps) * atom, eps * integrated]) / z
        summary = dict(
            name=name,
            label=label,
            epsilon=eps,
            posterior_q_zero=float((1 - eps) * z0 / z),
            posterior_q_positive=float(eps * total / z),
            posterior_q_ge_90=float(eps * high / z),
            posterior_mu_ge_1e9=float(joint[-1].sum()),
            normalizing_integral=float(z),
            normalizing_evidence_relative=float(z * math.e / 11),
            joint_bin_probabilities=joint.tolist(),
            q_marginal=joint.sum(axis=0).tolist(),
            mu_marginal=joint.sum(axis=1).tolist(),
            bin_probability_sum=float(joint.sum()),
        )
        # Independently interpolating bins and their sum need not agree
        # identically. Preserve exact global normalization for the plots,
        # record the discrepancy, and retain headline sums from the directly
        # interpolated uniform kernel.
        summary["bin_interpolation_normalization_error"] = float(joint.sum() - 1.0)
        joint /= joint.sum()
        summary["joint_bin_probabilities"] = joint.tolist()
        summary["q_marginal"] = joint.sum(axis=0).tolist()
        summary["mu_marginal"] = joint.sum(axis=1).tolist()
        records.append(summary)
    return dict(
        records=records,
        uniform_kernel_integral=float(total),
        high_q_kernel_integral=float(high),
        atom_kernel_integral=float(z0),
    ), f


def monte_carlo_uncertainty(reps=192):
    rng = np.random.default_rng(2026111221)
    logratio = []
    for r in node_data():
        # Conditional K>0 is reweighted by its exact probability, so the
        # bootstrap resamples the positive-count conditional histories.
        draws = rng.multinomial(int(r["n"].sum()), r["n"] / r["n"].sum(), size=reps)
        res = r["residual"][:, 10:12]
        base = r["conditional_base"][10:12]
        rr = 1 + (draws @ res) / r["n"].sum() / base
        logratio.append(np.log(rr))
    ys, ws = quad_grid(12)
    mu = 10.0**ys
    p0 = np.exp(-mu)
    plus = -np.expm1(-mu)
    m = expected_K(ys) / plus
    baseline = np.column_stack([g(m, 0, 1), g(m, 0.9, 1)])
    curves = PchipInterpolator(grid_nodes(), np.array(logratio), axis=0)(ys)
    kernel = p0[:, None, None] * np.array([1.0, 0.1])[None, None, :] + plus[:, None, None] * baseline[
        :, None, :
    ] * np.exp(curves)
    vals = np.sum((ws * mu)[:, None, None] * kernel, axis=0)
    z0 = (np.exp(-0.1) - np.exp(-1e10)) / LN10
    out = {}
    for name, eps in [("A", 0.01), ("B", 0.001), ("C", 0.0001)]:
        z = (1 - eps) * z0 + eps * vals[:, 0]
        high = eps * vals[:, 1] / z
        out[name] = dict(
            p_q_ge_90_sd=float(high.std(ddof=1)),
            p_q_ge_90_95_interval=np.quantile(high, [0.025, 0.975]).tolist(),
        )
    return out


def build_surfaces(records):
    # Conditional normalized Laplace transforms vary gently with emergence.
    # Reusing them is more accurate than interpolating raw posterior heights.
    zgrid = np.unique(np.r_[np.linspace(0, 2, 81), np.linspace(2, 20, 361), np.linspace(20, 120, 401)])
    kernels = []
    for r in node_data():
        delta = (r["K"] - r["m"]) / r["m"]
        x = -delta[:, None] * zgrid[None, :]
        rem = np.maximum(np.expm1(x) - x, 0.0)
        mean = (r["n"] @ rem) / r["n"].sum()
        kernels.append(np.log1p(mean) - zgrid)
    kernels = np.array(kernels)
    yplot = np.linspace(-1, 10, 441)
    splot = np.linspace(0, 9, 451)
    # q = 1-10^-s, and dq/ds = ln(10)*10^-s.
    q = -np.expm1(-LN10 * splot)
    mu = 10.0**yplot
    mean = expected_K(yplot) / (-np.expm1(-mu))
    kernel_y = PchipInterpolator(grid_nodes(), kernels, axis=0)(yplot)
    f = np.zeros((len(yplot), len(splot)))
    for i in range(len(yplot)):
        c = PchipInterpolator(zgrid, kernel_y[i])
        z = -np.log(q[1:]) * mean[i]
        zclip = np.minimum(z, zgrid[-1])
        l = c(zclip)
        slope = min(float(c.derivative()(zgrid[-1])), -1 / mean[i])
        l += np.maximum(z - zgrid[-1], 0) * slope
        f[i, 0] = np.exp(-mu[i])
        f[i, 1:] = np.exp(-mu[i]) + (-np.expm1(-mu[i])) * np.exp(np.maximum(l, -745))
    jac = LN10 * 10.0 ** (-splot)
    arrays = dict(log10_mu=yplot, nines=splot, q=q, F=f)
    for r in records:
        eps = r["epsilon"]
        z = r["normalizing_integral"]
        density = eps * mu[:, None] * f * jac[None, :] / z
        atom_density = (1 - eps) * mu * np.exp(-mu) / z
        arrays[f"{r['name']}_density"] = density
        arrays[f"{r['name']}_q_zero_logmu_density"] = atom_density
        r["surface_peak_density"] = float(density.max())
        r["surface_quadrature_mass_0_to_9_nines"] = float(simpson(simpson(density, x=splot, axis=1), x=yplot))
        # Outside the displayed q range, width=1e-9. The leading omitted mass
        # uses F approximately one; the next correction is below 3e-8 relative.
        tail = eps / z * (1e10 - 0.1) / LN10 * 1e-9
        r["surface_omitted_near_one_mass_leading_estimate"] = float(tail)
        r["surface_mass_check_relative_error"] = float(
            (r["surface_quadrature_mass_0_to_9_nines"] + tail) / r["posterior_q_positive"] - 1.0
        )
        if not (abs(r["surface_mass_check_relative_error"]) < 2e-6):
            raise ValueError("Integrated surface mass differs from the direct estimate")
    np.savez_compressed(OUT / "continuous_density_arrays.npz", **arrays)
    return dict(
        log10_mu_points=len(yplot),
        nines_points=len(splot),
        nines_range=[0, 9],
        density_measure="d log10(mu0) d[-log10(1-q)]",
        q_zero_atom="excluded from surface and reported separately",
        endpoint_q_one="no prior or posterior atom",
    )


def main():
    OUT.mkdir(exist_ok=True)
    Y = grid_nodes()
    META = metadata()
    FULL = np.ones(len(Y), dtype=bool)
    QUARTER = np.isclose(Y * 4, np.round(Y * 4), atol=1e-8)
    HALF = np.isclose(Y * 2, np.round(Y * 2), atol=1e-8)
    INTEGER = np.isclose(Y, np.round(Y), atol=1e-8)

    result, f = calculate(FULL)
    conv = {}
    for name, mask, order in [
        ("integer_nodes", INTEGER, 16),
        ("half_decade", HALF, 16),
        ("quarter_decade", QUARTER, 16),
        ("full_eighth_at_high_rates", FULL, 16),
        ("full_double_quadrature", FULL, 32),
    ]:
        res, _ = calculate(mask, order)
        conv[name] = {k: res[k] for k in ["uniform_kernel_integral", "high_q_kernel_integral"]}
        conv[name]["q_ge_90"] = {r["name"]: r["posterior_q_ge_90"] for r in res["records"]}
        print("CONVERGENCE", name, conv[name], flush=True)
    result["convergence"] = conv
    result["monte_carlo_uncertainty"] = monte_carlo_uncertainty()
    result["surface"] = build_surfaces(result["records"])
    result["assumptions"] = dict(
        p=1.0,
        speed_fraction_c=0.5,
        mu0_prior="continuous log-uniform on [0.1,1e10], density 1/(mu0*ln(1e11))",
        q_prior="(1-epsilon) delta_0 + epsilon Uniform(0,1)",
        q_one_atom=False,
        mu_bins=MU_EDGES.tolist(),
        q_continuous_bin_edges=Q_EDGES.tolist(),
        q_atom="first bar category is q=0 exactly",
        simulation_nodes=Y.tolist(),
        recovered_histories=sum(r["samples"] for r in META if r["kind"].startswith("recovered")),
        supplementary_histories=sum(r["samples"] for r in META if r["kind"].startswith("supplementary")),
        original_cosmic_age_Gyr=json.loads((ROOT / "model_config.json").read_text(encoding="utf-8"))["t0_Gyr"],
        numerical_method="analytic per-history q integrals with exact mean-K control; shape-preserving interpolation of conditional correction factors; Gauss-Legendre integration over continuous log emergence",
    )
    result["node_integrals"] = [
        dict(
            log10_mu=r["log10_mu"],
            mu=r["mu"],
            mean_K=r["mean_K"],
            q_integrals=r["integrated_q_kernel"].tolist(),
            q_integral_standard_errors=r["se"].tolist(),
        )
        for r in node_data()
    ]
    (OUT / "continuous_posterior_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for r in result["records"]:
        print("POSTERIOR", r["name"], {k: v for k, v in r.items() if not isinstance(v, list)}, flush=True)
    # Preserve a fine numerical likelihood grid for later p comparisons.
    fy = np.linspace(-1, 10, 881)
    np.savez_compressed(
        OUT / "integrated_q_likelihood_grid.npz",
        log10_mu=fy,
        mu0=10.0**fy,
        q_bin_edges=Q_EDGES,
        kernels=f(fy),
    )
    print("Continuous posteriors saved.", flush=True)


if __name__ == "__main__":
    main()
