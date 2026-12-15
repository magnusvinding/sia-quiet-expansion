"""Marginal speed summaries from retained unnormalized joint-posterior weights.

Run from any directory with Python, NumPy, and SciPy installed.
No expansion simulation is run. q=0 prior mass is included exactly.
"""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from scipy.interpolate import PchipInterpolator, PPoly
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent
EPSILON = {'Uniform': 1., 'A': .01, 'B': .001, 'C': .0001}
PRIOR_NAMES = {'log_uniform': 'Log-uniform', 'soft_cutoff': 'Soft cutoff'}


def first_moment(curve):
    """Exact integral of v*curve(v) from 0 to 1 for a piecewise polynomial."""
    degree = curve.c.shape[0] - 1
    total = 0.
    for i, left in enumerate(curve.x[:-1]):
        h = curve.x[i+1] - left
        for j in range(degree+1):
            power = degree-j
            total += curve.c[j, i] * (h**(power+2)/(power+2) + left*h**(power+1)/(power+1))
    return float(total)


def summarize(curve, z0, prior, label):
    eps = EPSILON[label]
    z_uniform = float(curve.integrate(0, 1))
    atom = (1-eps)*z0
    evidence = atom + eps*z_uniform
    def cdf(v):
        return float((atom*v + eps*curve.integrate(0, v))/evidence)
    def quantile(prob):
        return float(brentq(lambda v: cdf(v)-prob, 0., 1., xtol=5e-15))
    p_half = 1-cdf(.5)
    return dict(mu0_prior=prior, q_prior=label,
                P_v_gt_0_5=p_half, P_v_gt_0_9=1-cdf(.9),
                mean_v=(atom*.5+eps*first_moment(curve))/evidence,
                median_v=quantile(.5), quantile_05_v=quantile(.05), quantile_95_v=quantile(.95),
                Bayes_factor_upper_half_vs_lower_half=p_half/(1-p_half),
                P_q_positive=eps*z_uniform/evidence, evidence=evidence,
                v_bin_probabilities=[cdf(b)-cdf(a) for a,b in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:], strict=True)])


def curves_from_qv(data):
    curves = {}
    for prior, component in data['components'].items():
        # Interpolate each q-bin, then sum. This exactly retains the joint-figure
        # interpolation; PCHIP is nonlinear, so sum-then-interpolate can differ.
        joint_curve = PchipInterpolator(component['speeds'], component['q_bin_weights_by_speed'], axis=0)
        curve = PPoly(joint_curve.c.sum(axis=-1), joint_curve.x)
        curves[prior] = (curve, component['q_zero_weight'])
    return curves


def records_from_curves(curves):
    return [summarize(curves[prior][0], curves[prior][1], prior, label)
            for prior in PRIOR_NAMES for label in EPSILON]


def main():
    data = json.loads((ROOT/'qv_posterior_results.json').read_text(encoding='utf-8'))
    curves = curves_from_qv(data)
    rows = records_from_curves(curves)
    for row in rows:
        old = next(r for r in data['records'] if (r['mu0_prior'],r['q_prior'])==(row['mu0_prior'],row['q_prior']))
        np.testing.assert_allclose(row['v_bin_probabilities'], old['v_bin_probabilities'], rtol=0, atol=2e-14)
        np.testing.assert_allclose(row['evidence'], old['evidence'], rtol=1e-13)
        np.testing.assert_allclose(row['P_q_positive'], 1-old['P_q_zero'], atol=1e-14)
        if not (.5 < row['P_v_gt_0_5'] < 1 and .5 < row['mean_v'] < 1):
            raise ValueError("Speed posterior outside the expected range")
    # Mixture identity gives an independent algebraic cross-check.
    for row in rows:
        uniform = next(r for r in rows if r['mu0_prior']==row['mu0_prior'] and r['q_prior']=='Uniform')
        for key, baseline in [('P_v_gt_0_5',.5),('P_v_gt_0_9',.1),('mean_v',.5)]:
            np.testing.assert_allclose(row[key], baseline+row['P_q_positive']*(uniform[key]-baseline), atol=2e-14)
    result = dict(conditioning='Our stage, cosmic date, and empty skies under ideal loud detection; SIA weighting.',
                  v_prior='Uniform on (0,1)', p_prior='Uniform on (0,1)',
                  method='Marginalize mu0,p,q, including the atom q=0; integrate the unnormalized speed weights before normalizing.',
                  rows=rows)
    (ROOT/'speed_posterior_results.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    fields = [k for k in rows[0] if k!='v_bin_probabilities']
    with (ROOT/'speed_posterior_summary.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:r[k] for k in fields} for r in rows)
    with (ROOT/'speed_posterior_bins.csv').open('w', encoding='utf-8', newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['mu0_prior','q_prior','v_lower','v_upper','posterior_probability'])
        for r in rows:
            for i,prob in enumerate(r['v_bin_probabilities']):
                writer.writerow([r['mu0_prior'],r['q_prior'],i/10,(i+1)/10,prob])
    header='| Prior over μ₀ | Prior over q | P(v > 0.5) | Mean v | Median v | P(v > 0.9) | BF: upper / lower half |\n|---|---|---:|---:|---:|---:|---:|\n'
    table=header+'\n'.join(f"| {PRIOR_NAMES[r['mu0_prior']]} | {r['q_prior']} | {100*r['P_v_gt_0_5']:.1f}% | {r['mean_v']:.3f} | {r['median_v']:.3f} | {100*r['P_v_gt_0_9']:.1f}% | {r['Bayes_factor_upper_half_vs_lower_half']:.2f} |" for r in rows)
    (ROOT/'summary_table.md').write_text(table+'\n', encoding='utf-8')
    print(table)

if __name__=='__main__':
    # Redirected tables include Greek letters and subscripts.
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    main()
