"""Deterministic geometric columns, independent of the quiet labels.

An origin at cosmic date b launches iff its backward expansion cone contains
no potential point. Equal-speed transitivity makes this criterion exact even
though some points in that cone would themselves have been suppressed.
The median pools actual origins in the observer's past light cone; it is not
the median of per-history medians (some histories have no origins).
"""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

ROOT=Path(__file__).resolve().parent
def calculate():
    with np.load(ROOT/'cosmology_grid.npz') as archive:
        d = {key: archive[key] for key in ('eta', 't')}
    c=json.loads((ROOT/'config.json').read_text(encoding="utf-8"))
    t,e=d['t'],d['eta']
    h=(np.maximum(t-c['onset_Gyr'],0)/(c['t0_Gyr']-c['onset_Gyr']))**c['rate_power']
    e5=float(PchipInterpolator(t,e)(c['onset_Gyr']))
    x=np.maximum(e-e5,0)
    m=[cumulative_trapezoid(h*x**i,t,initial=0) for i in range(4)]
    C=np.maximum(0,(4*np.pi/3)*(x**3*m[0]-3*x*x*m[1]+3*x*m[2]-m[3]))
    rows=[]
    for mu in c['mu_values']:
        A=mu/(c['p']*c['kappa_Gly3_Gyr'])
        density=c['p']*A*h*(4*np.pi/3)*(e[-1]-e)**3*np.exp(-c['p']*A*c['v_fraction_c']**3*C)
        cum=cumulative_trapezoid(density,t,initial=0)
        rows.append(dict(mu=mu,A=A,EK=float(cum[-1]),
            median_launch_Gyr=float(np.interp(cum[-1]/2,cum,t)),
            claimed=float(-np.expm1(-mu*c['v_fraction_c']**3)),
            log_unclaimed=-mu*c['v_fraction_c']**3))
    (ROOT/'geometry.json').write_text(json.dumps(rows,indent=2)+'\n', encoding="utf-8")
    return rows
if __name__=='__main__':
    for row in calculate():print(row)
