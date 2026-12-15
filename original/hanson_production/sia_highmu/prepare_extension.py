"""Compute launch geometry and a rigorously motivated numerical time cutoff.

For equal speeds a candidate launches iff its backward expansion cone is
empty of potential candidates. This gives analytic mean launch intensity.
Ignoring later candidates changes K only if a later actual origin exists;
its probability is at most the integrated expected late-origin count.
The chosen 1e-30 tolerance is an absolute, not relative, error bound on S.
"""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
ROOT=Path(__file__).resolve().parent
PRIOR=ROOT/'prior/extracted/sia_shifted_run'

def main():
    c=json.loads((PRIOR/'config.json').read_text(encoding="utf-8"))
    with np.load(PRIOR/'cosmology_grid.npz') as archive:
        d = {key: archive[key] for key in ('cdf', 'eta', 't')}
    t,e=d['t'],d['eta'];x=np.maximum(e-float(PchipInterpolator(t,e)(5)),0)
    h=(np.maximum(t-5,0)/(c['t0_Gyr']-5))**5
    m=[cumulative_trapezoid(h*x**i,t,initial=0) for i in range(4)]
    C=np.maximum(0,4*np.pi/3*(x**3*m[0]-3*x*x*m[1]+3*x*m[2]-m[3]))
    rows=[]
    for mu in [.1,1,10,100,1000,10000,1e5,1e6,1e7]:
        A=mu/c['kappa_Gly3_Gyr']
        den=A*h*4*np.pi/3*(e[-1]-e)**3*np.exp(-A*.125*C)
        cum=cumulative_trapezoid(den,t,initial=0)
        tail=-cumulative_trapezoid(den[::-1],t[::-1],initial=0)[::-1]
        idx=np.flatnonzero((tail<1e-30)&(t>5))[0]
        rows.append(dict(mu=mu,A=float(A),EK=float(cum[-1]),median=float(np.interp(cum[-1]/2,cum,t)),
            cut_t=float(t[idx]),cut_eta=float(e[idx]),cut_cdf=float(d['cdf'][idx]),
            mean_generated=float(mu*d['cdf'][idx]),tail_EK=float(tail[idx]),log_unclaimed=-mu/8))
    (ROOT/'geometry.json').write_text(json.dumps(rows,indent=2)+'\n', encoding="utf-8")
    return rows
if __name__=='__main__':main()
