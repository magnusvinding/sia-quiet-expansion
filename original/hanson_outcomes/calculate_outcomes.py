"""Three mutually exclusive SIA-conditioned expansion outcomes.

Adds p moments to the retained speed simulation kernels. No new histories.
Run with OPENBLAS_NUM_THREADS=1 python3 calculate_outcomes.py.
"""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from scipy.special import ndtr, roots_legendre
from scipy.interpolate import PchipInterpolator
from scipy.integrate import quad, simpson

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'hanson_speed'))
import analyze_speed as baseline

PRIORS = ('log_uniform', 'soft_cutoff')
EPSILON = {'A': .01, 'B': .001, 'C': .0001, 'Uniform': 1.}
FIELDS = ('P_intrinsic_nonexpansion', 'P_prevented_by_quiet', 'P_initiates_expansion')
NODES = json.loads((ROOT.parent/'hanson_speed/node_results.json').read_text(encoding="utf-8"))


def density_y(y, prior):
    return np.ones_like(np.asarray(y), dtype=float)/11 if prior == 'log_uniform' else ndtr(7-np.asarray(y))/baseline.CNORM


def p_tail(y, prior, order=64):
    """Integral of (mu/mu0) pi_y(y0) dy0 from max(-1,y) to 10.

    This replaces Pr(mu0 >= mu) after multiplying the observer weight by p.
    All exponential arguments are nonpositive, so even mu near zero is safe.
    """
    y = np.asarray(y)
    lower = np.maximum(-1., y)
    if prior == 'log_uniform':
        return (10.**(y-lower))*(-np.expm1(-np.log(10.)*(10-lower)))/(11*np.log(10.))
    x, w = roots_legendre(order)
    z = lower[:,None] + (10-lower[:,None])*(x+1)/2
    return (10-lower)/2 * ((10.**(y[:,None]-z)*density_y(z, prior))@w)


def integrate_nodes(nodes=NODES, order=16, step=.125, tail_order=64,
                    coarse=False, tail_coefficient=3., outside_tail_factor=1.):
    y, w = baseline.grid(order=order, step=step)
    mu = 10.**y
    common = np.e * np.log(10.) * w * mu
    weights = {p: (common*baseline.tailmass(y,p), common*p_tail(y,p,tail_order)) for p in PRIORS}
    result = []
    for v in np.r_[0., np.unique([r['v'] for r in nodes])]:
        arr = (baseline.poisson_kernels(mu,0.) if v == 0 else
               baseline.Kernels(nodes, float(v), coarse=coarse,
                                tail_coefficient=tail_coefficient,
                                outside_tail_factor=outside_tail_factor)(y))
        uniform_q, outside = arr[:,0], arr[:,2]
        for prior in PRIORS:
            ww, wp = weights[prior]
            r = dict(v=float(v), mu0_prior=prior,
                     Z_uniform=float(ww@uniform_q), Zp_uniform=float(wp@uniform_q),
                     outside_uniform=float(ww@outside), outside_p_uniform=float(wp@outside),
                     Z_zero=float(ww@np.exp(-mu)), Zp_zero=float(wp@np.exp(-mu)))
            if not (-1e-12 <= r['outside_p_uniform'] <= r['Zp_uniform'] <= r['Z_uniform']):
                raise ValueError("Inconsistent outside probability components")
            result.append(r)
    return result


def summarize(integrals, method='pchip', coarse_speed=False):
    rows=[]
    for prior in PRIORS:
        rr=[r for r in integrals if r['mu0_prior']==prior]
        if coarse_speed:
            rr=[r for i,r in enumerate(rr) if i%2==0 or r['v'] in (0.,1.)]
        speeds=np.array([r['v'] for r in rr])
        vals={}
        for k in rr[0]:
            if k in ('v','mu0_prior'):continue
            a=np.array([r[k] for r in rr])
            vals[k]=float(PchipInterpolator(speeds,a).integrate(0,1) if method=='pchip' else
                          simpson(a,x=speeds) if method=='simpson' else np.trapezoid(a,x=speeds))
        for label,eps in EPSILON.items():
            den=(1-eps)*vals['Z_zero']+eps*vals['Z_uniform']
            pweight=(1-eps)*vals['Zp_zero']+eps*vals['Zp_uniform']
            launches=(1-eps)*vals['Zp_zero']+eps*vals['outside_p_uniform']
            blocked=eps*(vals['Zp_uniform']-vals['outside_p_uniform'])
            row=dict(mu0_prior=prior,q_prior=label,
                     P_intrinsic_nonexpansion=(den-pweight)/den,
                     P_prevented_by_quiet=blocked/den,
                     P_initiates_expansion=launches/den,
                     posterior_mean_p=pweight/den,
                     P_quiet_territory=eps*(vals['Z_uniform']-vals['outside_uniform'])/den,
                     P_q_positive=eps*vals['Z_uniform']/den,
                     evidence=den)
            if not (abs(sum(row[k] for k in FIELDS)-1)<1e-13):
                raise ValueError("Outcome probabilities do not sum to one")
            if not (all(0<=row[k]<=1 for k in FIELDS)):
                raise ValueError("Outcome probability outside [0, 1]")
            if not (row['P_prevented_by_quiet']<=row['P_quiet_territory']+1e-12):
                raise ValueError("Prevention exceeds quiet occupancy")
            rows.append(row)
    return rows


def exact_qzero(prior):
    z=quad(lambda y:float(np.e*density_y(y,prior)*(-np.expm1(-10.**y))),-1,10,epsabs=1e-12)[0]
    pz=quad(lambda y:float(np.e*density_y(y,prior)*(-np.expm1(-10.**y)-10.**y*np.exp(-10.**y))/10.**y),-1,10,epsabs=1e-12)[0]
    return dict(Z_zero=z,Zp_zero=pz,P_initiates_expansion=pz/z)


def main():
    nodes=integrate_nodes()
    rows=summarize(nodes)
    data=dict(
        date='2026-11-17',
        evidence='Civilization at our stage, at the retained current cosmic date, seeing empty skies; SIA.',
        model='Equal speeds, first-arrival ownership, persistent launch suppression, observer yield preserved in quiet territory, ideal detection, negligible launch delay.',
        p_prior='Uniform(0,1)',v_prior='Uniform(0,1)',
        q_priors={name:dict(point_mass_at_zero=1-eps,uniform_component=eps) for name,eps in EPSILON.items()},
        emergence_priors={'log_uniform':'y0=log10(mu0) uniform on [-1,10]',
                          'soft_cutoff':'density proportional to Phi(7-y0) on [-1,10]'},
        weights={'intrinsic_nonexpansion':'(1-p) W', 'prevented_by_quiet':'p W_Q',
                 'initiates_expansion':'p (W-W_Q)'},
        note='First category includes intrinsically non-expanding civilizations inside quiet territory. Second category counts only those who would expand if unimpeded. Numerical estimates, not exact model solutions.',
        cosmology={k:v for k,v in json.loads((ROOT.parent/'hanson_tables/inputs/retained_cosmology/config.json').read_text(encoding="utf-8")).items()
                   if k in ('H0_km_s_Mpc','H0_Gyr_inverse','Omega_m','Omega_r','Omega_Lambda',
                            't0_Gyr','eta0_Gly','kappa_Gly3_Gyr','onset_Gyr','n','rate_power','cosmology_grid_points')},
        rows=rows, speed_node_integrals=nodes,
        q_zero_analytic={p:exact_qzero(p) for p in PRIORS})
    (ROOT/'outcome_results.json').write_text(json.dumps(data,indent=2)+'\n', encoding="utf-8")
    with (ROOT/'outcome_probabilities.csv').open('w',newline='', encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print('Prior          q       intrinsic %    prevented %    initiates %    mean p %    territory %')
    for r in rows:
        print(f"{r['mu0_prior']:14s} {r['q_prior']:7s} "+' '.join(f'{100*r[k]:13.7f}' for k in (*FIELDS,'posterior_mean_p','P_quiet_territory')))


if __name__=='__main__':main()
