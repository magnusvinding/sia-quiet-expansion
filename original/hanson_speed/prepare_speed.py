from pathlib import Path
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import roots_legendre

ROOT=Path(__file__).resolve().parent


def main():
    SRC=ROOT.parent/'hanson_tables/inputs/retained_cosmology'
    CFG=json.loads((SRC/'config.json').read_text(encoding="utf-8"))
    with np.load(SRC/'cosmology_grid.npz') as archive:
        D = {key: archive[key] for key in ('cdf', 'eta', 't')}
    eta=PchipInterpolator(D['t'],D['eta'])
    t0=CFG['t0_Gyr']; e0=float(eta(t0)); e5=float(eta(5.))
    z,w=roots_legendre(640); t=5+(t0-5)*(z+1)/2; wt=w*(t0-5)/2
    h=((t-5)/(t0-5))**5
    z2,w2=roots_legendre(96)
    b=5+(t[:,None]-5)*(z2[None,:]+1)/2
    C=4*np.pi/3*(t-5)/2*np.sum(w2[None,:]*((b-5)/(t0-5))**5*(eta(t[:,None])-eta(b))**3,axis=1)
    norm=CFG['kappa_Gly3_Gyr']
    birthw=wt*h*4*np.pi/3*(e0-eta(t))**3/norm
    np.savez(ROOT/'mean_geometry.npz',birthw=birthw,B=C/norm,t=t)

    def mean(mu,v):return float(mu*np.dot(birthw,np.exp(-mu*v**3*C/norm)))

    # Inverse CDF table uses the exact retained cosmology and birth distribution.
    ok=np.r_[False,np.diff(D['cdf'])>0]
    inv=PchipInterpolator(np.r_[0,D['cdf'][ok]],np.r_[e5,D['eta'][ok]])
    u=np.unique(np.r_[0,np.geomspace(1e-26,1e-5,40001),(1-np.cos(np.pi*np.linspace(0,1,200001)))/2])
    ee=inv(u);ee[0]=e5;ee[-1]=e0
    np.savetxt(ROOT/'birth_cdf.tsv',np.c_[u,ee],fmt='%.17g',delimiter='\t')

    speeds=np.unique(np.r_[np.arange(.05,1.001,.05),.025,.075])
    jobs=[]
    for v in speeds:
     for y in np.arange(-1,10.001,.25):
      mu=10.**y; ek=mean(mu,v)
      if ek>12000:continue
      samples=100000 if mu<=3.2 else 24000 if ek<100 else 3000 if ek<1000 else 500
      if abs(v-.5)<1e-9:samples=max(128,samples//4)
      # At these counts all births can be kept, except the highest-speed tail.
      den=mu*birthw*np.exp(-mu*v**3*C/norm)
      tails=np.cumsum(den[::-1])[::-1]
      ix=np.flatnonzero(tails<1e-12)
      cut=1. if len(ix)==0 else float(np.interp(t[ix[0]],D['t'],D['cdf']))
      # A looser cutoff is independently bounded by integrating exact intensity.
      jobs.append(dict(v=float(round(v,6)),y=float(y),mu=float(mu),ek=ek,n=samples,cut=cut))
    for i,j in enumerate(jobs):j['seed']=20261117000+i*100003
    extra=[]
    for v in [.00625,.0125,.01875]:
     for y in np.arange(-1,4.001,.25):
      mu=10.**y;ek=mean(mu,v)
      n=100000 if mu<=3.2 else 24000 if ek<100 else 3000 if ek<1000 else 500
      extra.append(dict(v=v,y=float(y),mu=float(mu),ek=ek,n=n,cut=1.,seed=202611222222+len(extra)*100003))
    jobs.extend(extra);jobs.sort(key=lambda j:(j['v'],j['y']))
    (ROOT/'jobs.json').write_text(json.dumps(jobs,indent=2), encoding="utf-8")
    (ROOT/'config.json').write_text(json.dumps(CFG,indent=2), encoding="utf-8")
    print('jobs',len(jobs),'max generated',max(j['mu']*j['cut'] for j in jobs),'maxEK',max(j['ek'] for j in jobs),flush=True)
    print('mean check',[(m,mean(m,.5)) for m in [.1,1,10,1e5,1e10]],flush=True)


if __name__ == "__main__":
    main()
