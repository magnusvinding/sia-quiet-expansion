"""Rebuild the affected table quantities on the retained radiation cosmology."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import roots_legendre, logsumexp
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
SOURCE = ROOT/'inputs/retained_cosmology'
CFG = json.loads((SOURCE/'config.json').read_text(encoding="utf-8"))
with np.load(SOURCE/'cosmology_grid.npz') as archive:
    D = {key: archive[key] for key in ('cdf', 'eta', 't')}
T0, TMIN, V = CFG['t0_Gyr'], 5., .5
ETA = PchipInterpolator(D['t'], D['eta'])
E0 = float(ETA(T0))
MUS = [.1, 1., 10.] + [10.**i for i in range(2, 11)]
X, W = roots_legendre(96)

def h(t):
    return ((np.asarray(t)-TMIN)/(T0-TMIN))**5

def cone(t):
    b=TMIN+(t-TMIN)*(X+1)/2
    return float(4*np.pi/3*(t-TMIN)/2*np.dot(W,h(b)*(ETA(t)-ETA(b))**3))

def base(t):
    return 4*np.pi/3*h(t)*(E0-ETA(t))**3

C0=quad(base,TMIN,T0,epsabs=1e-10,epsrel=2e-11)[0]

def prepare():
    # Match the retained birth distribution, sampled with the power-8 layout
    # required by the independent conditional-count sampler.
    cdf=D['cdf'];eta=D['eta'];valid=np.r_[False,np.diff(cdf)>0]
    inv=PchipInterpolator(np.r_[0,cdf[valid]],np.r_[float(ETA(5)),eta[valid]])
    z=np.linspace(0,1,250001);ee=inv(z**8)-float(ETA(5))
    ee[0]=0.;ee[-1]=E0-float(ETA(5))
    np.savetxt(ROOT/'birth_lookup.txt',np.c_[ee,ee[-1]-ee],fmt='%.16g',header=f'{len(ee)} 8',comments='')
    print(json.dumps(dict(config=CFG,quadrature_mu_per_A=C0,relative_normalization_difference=C0/CFG['kappa_Gly3_Gyr']-1),indent=2))

def structural():
    rows=[]
    # Retain the documented mu/A calibration to match the posterior inputs.
    for mu in MUS:
        A=mu/CFG['kappa_Gly3_Gyr']
        def launch(t, A=A):
            return A*base(t)*np.exp(-A*V**3*cone(t))
        ek=quad(launch,TMIN,T0,epsabs=1e-8,epsrel=2e-10)[0]
        median=brentq(lambda b, launch=launch, ek=ek:quad(launch,TMIN,b,epsabs=1e-8,epsrel=2e-10)[0]-ek/2,TMIN,T0)
        density=quad(lambda t, A=A:A*h(t)*np.exp(-A*V**3*cone(t)),TMIN,T0,epsabs=1e-10,epsrel=2e-10)[0]
        native=A*(T0-TMIN)/6/density-1
        claim=-np.expm1(-mu/8)
        mw_density=172931.3073611864
        mw_controlled=mw_density*claim/density
        civ_per_mw=A*(T0-TMIN)/6/mw_density
        if not (np.isclose(mw_controlled*civ_per_mw,claim*(native+1),rtol=1e-12)):
            raise ValueError("Stellar mass normalization failed")
        row=dict(mu=mu,A=A,expected_K=ek,median_PLC_launch_Gyr=median,actual_launch_density=density,mean_native_per_quiet_territory=native,claimed_fraction=claim,mean_controlled_MW_equivalents=mw_controlled,potential_civs_per_MW=civ_per_mw)
        rows.append(row)
        print(json.dumps(row),flush=True)
    (ROOT/'structural.json').write_text(json.dumps(dict(config=CFG,mu_per_A=CFG['kappa_Gly3_Gyr'],quadrature_mu_per_A=C0,rows=rows),indent=2), encoding="utf-8")

def one_launch(n):
    z,w=roots_legendre(n);z=(z+1)/2;w=w/2
    mus=np.array([.1,1.,10.]);logs=[[],[]]
    for b,wb in zip(TMIN+(T0-TMIN)*z,(T0-TMIN)*w, strict=True):
        eb=ETA(b);lb=E0-eb
        tt=b+(T0-b)*z;ww=(T0-b)*w*h(tt)
        big=(E0-ETA(tt))[None,:];small=(V*(ETA(tt)-eb))[None,:]
        for part,(lo,hi) in enumerate([(0,V),(V,1)]):
            d=(lb*(lo+(hi-lo)*z))[:,None];wd=lb*(hi-lo)*w
            inside=d<=np.abs(big-small);outside=d>=big+small
            vol=np.pi*(big+small-d)**2*(d*d+2*d*(big+small)-3*(big-small)**2)/(12*d)
            vol=np.where(inside,4*np.pi/3*np.minimum(big,small)**3,np.where(outside,0,vol))
            blocked=vol@ww
            free=np.maximum(0,1-blocked/C0)
            pref=wb*h(b)*4*np.pi*d[:,0]**2*wd/C0
            logs[part].append(np.log(mus[:,None])+np.log(pref)[None,:]-mus[:,None]*free[None,:])
    rows=[]
    for i,mu in enumerate(mus):
        logp=[float(logsumexp(np.concatenate([b[i] for b in logs[j]]))) for j in [0,1]]
        rows.append(dict(mu=float(mu),P_K1_J1=float(np.exp(logp[0])),P_K1_J0=float(np.exp(logp[1]))))
    (ROOT/f'one_launch_{n}.json').write_text(json.dumps(dict(n=n,rows=rows),indent=2), encoding="utf-8")
    print(json.dumps(rows,indent=2))

def combine():
    files=[ROOT / f'strata_run_{seed}.json' for seed in (2026111701, 2026111702)]
    runs=[json.loads(p.read_text(encoding="utf-8")) for p in files]
    total=sum(r['reps'] for r in runs)
    p1rows=json.loads((ROOT/'one_launch_512.json').read_text(encoding="utf-8"))['rows']
    outputs=[]
    for mu in [.1,1.,10.]:
        prob=np.zeros((43,2))
        for n in range(43):
            hist=sum(np.array(r['hist'][n],float) for r in runs)/total
            for k in range(n+1):prob[k]+=poisson.pmf(n,mu)*hist[2*k:2*k+2]
        raw=prob.copy()
        one=next(r for r in p1rows if r['mu']==mu)
        p1=np.array([one['P_K1_J0'],one['P_K1_J1']])
        claim=-np.expm1(-mu/8)
        targets=np.array([1-claim-np.exp(-mu)-p1[0],claim-p1[1]])
        for j in [0,1]:prob[2:,j]*=targets[j]/prob[2:,j].sum()
        prob[0]=[np.exp(-mu),0];prob[1]=p1
        if not (np.isclose(prob.sum(),1.,atol=1e-12)):
            raise ValueError("Launch probabilities are not normalized")
        cells=[]
        for q in [0.,.0001,.1,.5,.9,.99,1.]:
            power=q**np.arange(43)
            F=float((power[:,None]*prob).sum())
            FQ=float((power*prob[:,1]).sum())
            cells.append(dict(q=q,empty_sky_probability=F,quiet_probability=FQ/F,relative_SIA_weight=float(np.e*mu*F)))
        outputs.append(dict(mu=mu,cells=cells,raw_claim=float(raw[:,1].sum()),exact_claim=float(claim),poisson_tail=float(poisson.sf(42,mu))))
    (ROOT/'quiet_probabilities.json').write_text(json.dumps(dict(samples_per_N=total,run_files=[p.name for p in files],rows=outputs),indent=2), encoding="utf-8")
    print(json.dumps(outputs,indent=2))

if __name__=='__main__':
    action=sys.argv[1]
    if action=='prepare':prepare()
    elif action=='structural':structural()
    elif action=='one-launch':one_launch(int(sys.argv[2]))
    elif action=='combine':combine()
