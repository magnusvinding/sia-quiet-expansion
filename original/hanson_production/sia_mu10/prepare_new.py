"""Prepare the mu=1e8...1e10 extension, retaining the existing cosmology."""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/'sia_highmu/prior/extracted/sia_shifted_run'

def main():
    c=json.loads((PRIOR/'config.json').read_text(encoding="utf-8"))
    with np.load(PRIOR/'cosmology_grid.npz') as archive:
        d = {key: archive[key] for key in ('cdf', 'eta', 't')}
    t,e=d['t'],d['eta']
    e5=float(PchipInterpolator(t,e)(5));x=np.maximum(e-e5,0)
    h=(np.maximum(t-5,0)/(c['t0_Gyr']-5))**5
    m=[cumulative_trapezoid(h*x**i,t,initial=0) for i in range(4)]
    C=np.maximum(0,4*np.pi/3*(x**3*m[0]-3*x*x*m[1]+3*x*m[2]-m[3]))
    rows=[]
    for mu in [1e8,1e9,1e10]:
        A=mu/c['kappa_Gly3_Gyr']
        den=A*h*4*np.pi/3*(e[-1]-e)**3*np.exp(-A*.125*C)
        cum=cumulative_trapezoid(den,t,initial=0)
        tail=-cumulative_trapezoid(den[::-1],t[::-1],initial=0)[::-1]
        idx=np.flatnonzero((tail<1e-45)&(t>5))[0]
        rows.append(dict(mu=mu,A=float(A),EK=float(cum[-1]),median=float(np.interp(cum[-1]/2,cum,t)),
            cut_t=float(t[idx]),cut_eta=float(e[idx]),cut_cdf=float(d['cdf'][idx]),
            mean_generated=float(mu*d['cdf'][idx]),tail_EK=float(tail[idx]),log_unclaimed=-mu/8))
    (ROOT/'geometry.json').write_text(json.dumps(rows,indent=2)+'\n', encoding="utf-8")
    # Denser earliest quantiles provide an independent interpolation check.
    ok=np.r_[False,np.diff(d['cdf'])>0]
    inv=PchipInterpolator(np.r_[0,d['cdf'][ok]],np.r_[e5,e[ok]])
    u=np.unique(np.r_[0,np.geomspace(1e-26,1e-5,40001),(1-np.cos(np.pi*np.linspace(0,1,200001)))/2])
    eta=inv(u);eta[0]=e5;eta[-1]=e[-1]
    np.savetxt(ROOT/'birth_cdf_refined.tsv',np.c_[u,eta],fmt='%.17g',delimiter='\t')
    return rows

if __name__=='__main__':main()
