from pathlib import Path
import json
import math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from prepare_cosmology import dt_da,deta_da

ROOT=Path(__file__).resolve().parent
def main():
    c=json.loads((ROOT/'config.json').read_text(encoding="utf-8"));g=json.loads((ROOT/'geometry.json').read_text(encoding="utf-8"))
    r=json.loads((ROOT/'results.json').read_text(encoding="utf-8"));checks=[]
    for row in g:
        mu=row['mu'];x=np.loadtxt(ROOT/f'base{mu:g}.tsv',skiprows=1)
        more=ROOT/f'base{mu:g}_more.tsv'
        if more.exists():x=np.vstack([x,np.loadtxt(more,skiprows=1)])
        k=x[:,0];se=k.std(ddof=1)/len(k)**.5
        checks.append(dict(mu=mu,n=len(k),EK_integral=row['EK'],EK_MC=float(k.mean()),
            EK_SE=float(se),z=float((k.mean()-row['EK'])/se),
            claimed_integral=row['claimed'],claimed_MC=float(x[:,1].mean())))
    def time(a):return quad(dt_da,0,a,epsabs=1e-11,epsrel=1e-11)[0]
    a5=brentq(lambda a:time(a)-5,0,1)
    def integrand(a):
        chi=quad(deta_da,a,1,epsabs=1e-11,epsrel=1e-11)[0]
        return ((time(a)-5)/(c['t0_Gyr']-5))**5*(4*np.pi/3)*chi**3*dt_da(a)
    kap=quad(integrand,a5,1,epsabs=1e-9,epsrel=1e-11)[0]
    b=json.loads((ROOT/'first_origin_bounds.json').read_text(encoding="utf-8"))
    qdiff=max(abs(b['160'][k]/b['224'][k]-1) for k in b['160'])
    v0=np.loadtxt(ROOT/'check_v0.tsv',skiprows=1)
    vz=[dict(q=float(z[1]),estimate_logS=float(z[2]),exact_logS=float(-10*(1-z[1])))
        for z in v0 if min(abs(z[1]-np.array([.9,.5,.05,.01])))<1e-10]
    rare=[dict(mu=x['mu'],q=x['q'],method=x['method'],logs=x['batch_logS'],
        lower_log10=x['log10_boost_lower'],display_power=x['display_lower_power10'])
        for x in r['results'] if 'display_lower_power10' in x]
    if not (len(r['results'])==54 and len(rare)==7):
        raise ValueError("Incomplete Hanson grid")
    if not (all(abs(x['z'])<5 for x in checks)):
        raise ValueError("Simulation differs from expectation by at least five standard errors")
    if not (abs(kap/c['kappa_Gly3_Gyr']-1)<1e-5):
        raise ValueError("Light-cone integral differs from the reference")
    if not (qdiff<1e-6):
        raise ValueError("Quadrature did not converge")
    for x in r['results']:
        if not (0<=x['PQ']<=1):
            raise ValueError("Quiet probability outside [0, 1]")
        if not (x['logS']<=1e-8):
            raise ValueError("Empty-sky probability exceeds one")
        if not (-1e-8<=x['logboost']<=x['mu']+1e-8):
            raise ValueError("Log boost outside theoretical bounds")
        if x['q']==0:
            if not (x['logboost']==0 and x['PQ']==0):
                raise ValueError("Invalid all-grabby endpoint")
        if x['q']==1:
            if not (x['logS']==0):
                raise ValueError("Invalid all-quiet endpoint")
    pilot_checks=[]
    for name in ['critical10000','checked10000','check10000_0']:
        path=ROOT/(name+'.tsv')
        if not path.exists():continue
        z=np.loadtxt(path,skiprows=1)
        for q in [.9,.5,.05,.01]:
            i=np.argmin(abs(z[:,1]-q))
            if abs(z[i,1]-q)>1e-10:continue
            cell=next(x for x in r['results'] if x['mu']==10000 and x['q']==q)
            pilot_checks.append(dict(run=name,q=q,pilot_logS=float(z[i,2]),
                production_logS=cell['logS'],difference_orders_of_magnitude=float((z[i,2]-cell['logS'])/math.log(10))))
    out=dict(geometry=checks,kappa_independent_quad=kap,
        kappa_grid=c['kappa_Gly3_Gyr'],first_origin_quadrature_relative_difference=qdiff,
        zero_speed_check=vz,rare_cell_bounds=rare,sampling_budget_checks=pilot_checks,
        numerical_limitation='Seven rare cells have conservative lower bounds instead of publication-ready point estimates. Pilot discrepancies exceed within-run variance estimates; the bound construction does not rely on those variance estimates.',
        bound_protocol='Four fixed-schedule batches at mu=1000 and two at mu=10000, averaged on the linear normalizer scale; alpha=0.05/7 for the seven prespecified cells.',
        note='Passing deterministic and ordinary-Monte-Carlo checks does not certify convergence of rare-event point estimates.',
        consistency_checks_passed=True)
    (ROOT/'validation.json').write_text(json.dumps(out,indent=2)+'\n', encoding="utf-8")
    print('Consistency checks passed; rare cells remain reported as bounds.')
    return out
if __name__=='__main__':main()
