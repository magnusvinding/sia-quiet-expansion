"""Speed sensitivity under the retained cosmology and priors.

Uniform p is integrated by swapping mu=p*mu0 and mu0. Uniform-q
integrals are exact per history. Simulation estimates use the exact mean K
as a control variate; high-count kernels use the inverse-mean expansion,
whose influence is tested separately. Results are numerical estimates.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from scipy.special import ndtr, roots_legendre
from scipy.interpolate import PchipInterpolator
from scipy.integrate import simpson

ROOT=Path(__file__).resolve().parent
with np.load(ROOT/'mean_geometry.npz') as archive:
    GEO = {key: archive[key] for key in ('B', 'birthw')}
JOBS=json.loads((ROOT/'jobs.json').read_text(encoding="utf-8"))
SQRT2PI=np.sqrt(2*np.pi)
LN10=np.log(10.)
MEANCACHE={}
def primitive(y):
    t=7-np.asarray(y)
    return -t*ndtr(t)-np.exp(-t*t/2)/SQRT2PI
CNORM=primitive(10)-primitive(-1)
def tailmass(y,prior):
    y=np.clip(y,-1,10)
    if prior=='log_uniform':return (10-y)/11
    return (primitive(10)-primitive(y))/CNORM

def meanK(mu,v):
    mu=np.atleast_1d(mu)
    key=(v,mu.tobytes())
    if key not in MEANCACHE:MEANCACHE[key]=mu*(np.exp(-mu[:,None]*v**3*GEO['B'][None,:])@GEO['birthw'])
    return MEANCACHE[key]

def gg(k,which):
    n=np.asarray(k,dtype=float)+1
    if which==0:return 1/n
    return np.exp(np.log(.9)*n)/n
def dgg(k,which):
    n=np.asarray(k,dtype=float)+1
    if which==0:return -1/n**2
    return gg(k,which)*(np.log(.9)-1/n)

def poisson_kernels(mu,v):
    mu=np.asarray(mu)
    fu=-np.expm1(-mu)/mu
    low=(np.exp(-.1*mu)-np.exp(-mu))/mu
    if v==1:outside=np.exp(-mu)
    else:outside=np.exp(-mu*v**3)*(-np.expm1(-mu*(1-v**3)))/(mu*(1-v**3))
    return np.c_[fu,low,outside]

def read_history(path, expected):
    if not path.is_file():
        raise ValueError(f"Missing history {path}")
    with path.open(encoding="utf-8") as handle:
        if handle.readline().split() != ["K", "J", "N"]:
            raise ValueError(f"Expected columns K, J, N in {path}")
        try:
            h = np.loadtxt(handle, ndmin=2)
        except ValueError as error:
            raise ValueError(f"Invalid history {path}. {error}") from error
    if h.shape != (expected, 3):
        raise ValueError(f"Incomplete history {path}. Expected {expected} rows of K, J, N. Got {h.shape}")
    k, j, n = h.T
    if (not np.isfinite(h).all() or np.any(h != np.floor(h)) or
            np.any((j < 0) | (j > 1) | (k < j) | (k > n) | ((k == 0) & (n > 0)))):
        raise ValueError(f"Invalid K, J or N in {path}")
    return h


def positive_count_control(rate):
    """E[1/(N+1) | N>0] for a Poisson count with the retained mean."""
    if rate < 0.02:
        return 0.5 - rate / 12 + rate**3 / 720 - rate**5 / 30240
    if rate > 700:
        return 1 / rate
    return 1 / rate - 1 / np.expm1(rate)


def load_nodes():
    outside_jobs = json.loads((ROOT/'outside_jobs.json').read_text(encoding="utf-8"))
    # Match the extra conditional draws requested by run_outside.py.
    expected_outside = {(j['v'], j['y']): 20000 if j['ek'] < 1000 else 2000
                        for j in outside_jobs}
    out=[]
    for j in JOBS:
        path=ROOT/'histories'/f"v{j['v']:.3f}_y{j['y']:.3f}.tsv"
        h=read_history(path, j['n'])
        mu,v,ek=j['mu'],j['v'],j['ek']
        kp=h[h[:,0]>0,0];plus=-np.expm1(-mu);m=ek/plus
        residual=np.c_[gg(kp,0)-gg(m,0)-(kp-m)*dgg(m,0),gg(kp,1)-gg(m,1)-(kp-m)*dgg(m,1)]
        residual=np.maximum(residual,0)
        vals=np.array([gg(m,0),gg(m,1)])+residual.mean(axis=0)
        base=np.array([gg(m,0),gg(m,1)])
        total=np.exp(-mu)*np.array([1.,.9])+plus*vals
        ses=plus*residual.std(axis=0,ddof=1)/np.sqrt(len(kp))
        # Exact P(K=0) and P(J=0) reduce sampling noise in the outside kernel.
        ho=h[(h[:,0]>0)&(h[:,1]==0)]
        ku=ho[:,0]
        mass=max(0.,np.exp(-mu*v**3)-np.exp(-mu))
        if len(ku):
            # Given J=0 and K>0, the retained potential count is positive
            # Poisson with the birth-CDF cut. Keep the full zero-launch
            # mass and outside probability, but center N on the actual draws.
            rate = mu * (1 - v**3) * j["cut"]
            corrections = 1 / (ku + 1) - 1 / (ho[:, 2] + 1)
            outside = np.exp(-mu) + mass * (positive_count_control(rate) + np.mean(corrections))
            seoutside=mass*np.std(corrections,ddof=1)/np.sqrt(len(ku)) if len(ku)>1 else mass*.5
        else:
            outside=poisson_kernels(np.array([mu]),v)[0,2];seoutside=mass*.5
        opath=ROOT/'outside_histories'/f"v{v:.3f}_y{j['y']:.3f}.tsv"
        if (v, j['y']) in expected_outside:
            hh=read_history(opath, expected_outside[v, j['y']])
            if np.any(hh[:,1] != 0):
                raise ValueError(f"Expected J = 0 in {opath}")
            corr=1/(hh[:,0]+1)-1/(hh[:,2]+1)
            outside=poisson_kernels(np.array([mu]),v)[0,2]+np.exp(-mu*v**3)*corr.mean()
            seoutside=np.exp(-mu*v**3)*corr.std(ddof=1)/np.sqrt(len(hh))
        if v==1:outside=np.exp(-mu);seoutside=0
        ratio=np.divide(vals,base,out=np.ones_like(vals),where=base>1e-280)
        fano=float(np.var(h[:,0],ddof=1)/ek)
        out.append(dict(**j,values=[float(total[0]),float(total[1]),float(outside)],se=[*ses.tolist(),float(seoutside)],ratio=ratio.tolist(),fano=fano,noutside=len(ku),raw_mean=float(h[:,0].mean()),raw_claim=float(h[:,1].mean())))
    return out

class Kernels:
    def __init__(self,nodes,v,coarse=False,tail_coefficient=3.,outside_tail_factor=1.):
        self.v=v;self.tail_coefficient=tail_coefficient;self.outside_tail_factor=outside_tail_factor
        rows=[r for r in nodes if r['v']==v and (not coarse or np.isclose(r['y']*2,round(r['y']*2)))]
        self.rows=rows;self.y=np.array([r['y'] for r in rows]);self.end=self.y[-1]
        ratios=np.array([r['ratio'] for r in rows])
        self.c0=PchipInterpolator(self.y,np.log(ratios[:,0]))
        keep=np.array([gg(r['ek']/(-np.expm1(-r['mu'])),1)>1e-250 for r in rows])
        self.cl=PchipInterpolator(self.y[keep],np.log(ratios[keep,1]))
        self.low_end=self.y[keep][-1]
        self.lastf=(ratios[-1,0]-1)*(rows[-1]['ek']+1)
        outs=np.array([r['values'][2] for r in rows])
        mass=np.array([max(0.,np.exp(-r['mu']*v**3)-np.exp(-r['mu'])) for r in rows])
        cond=np.divide(outs-np.exp(-10**self.y),mass,out=np.full_like(mass,np.nan),where=mass>1e-14)
        keep=np.isfinite(cond)&(cond>0)
        if keep.sum()>=2:
            self.ou=PchipInterpolator(self.y[keep],np.log(cond[keep]),extrapolate=True)
            self.outend=self.y[keep][-1]
        else:self.ou=None;self.outend=-1
        self.lowcorr=np.maximum(np.array(rows[0]['values'])-poisson_kernels(np.array([.1]),v)[0],0)/.01
    def __call__(self,y):
        y=np.atleast_1d(y);mu=10**y;v=self.v
        ek=meanK(mu,v);plus=-np.expm1(-mu);m=ek/plus
        high=np.maximum(y-self.end,0)
        fano=self.tail_coefficient+(self.lastf-self.tail_coefficient)*np.exp(-high)
        cor=np.where(y<=self.end,np.exp(self.c0(np.clip(y,-1,self.end))),1+fano/(ek+1))
        fu=np.exp(-mu)+plus/(m+1)*cor
        lr=np.exp(self.cl(np.clip(y,-1,self.low_end)))
        low=.9*np.exp(-mu)+plus*gg(m,1)*lr
        low[y>self.low_end]=0
        if self.ou is not None:
            cond=np.exp(self.ou(np.clip(y,-1,self.outend)))
            cond=np.where(y<=self.outend,cond,1/(m+1))
        else:cond=1/(m+1)
        outside=np.exp(-mu)+(np.exp(-mu*v**3)-np.exp(-mu))*cond
        outside=np.where(y>self.end,outside*self.outside_tail_factor,outside)
        if v==1:outside=np.exp(-mu)
        arr=np.c_[fu,low,outside]
        small=y < -1
        arr[small]=poisson_kernels(mu[small],v)+mu[small,None]**2*self.lowcorr
        arr[:,2]=np.clip(arr[:,2],np.exp(-mu),arr[:,0])
        return arr

def grid(order=16,step=.125):
    knots=np.arange(-12,10+step/2,step);x,w=roots_legendre(order)
    ys=(knots[:-1,None]+step*(x+1)/2).ravel()
    ws=np.tile(w*step/2,len(knots)-1)
    return ys,ws

def integrate(nodes,coarse=False,tail_coefficient=3.,order=16,outside_tail_factor=1.):
    y,w=grid(order);mu=10**y;common=np.e*LN10*w*mu
    vv=np.unique([r['v'] for r in nodes]);rows=[]
    for v in np.r_[0,vv]:
        arr=poisson_kernels(mu,0) if v==0 else Kernels(nodes,float(v),coarse,tail_coefficient,outside_tail_factor)(y)
        for prior in ['log_uniform','soft_cutoff']:
            ww=common*tailmass(y,prior)
            z,lo,out=ww@arr
            z0=float(ww@np.exp(-mu))
            rows.append(dict(v=float(v),prior=prior,Z=float(z),N90=float(z-lo),NQ=float(z-out),low=float(lo),outside=float(out),Z0=z0))
    for prior in ['log_uniform','soft_cutoff']:
        rr=[r for r in rows if r['prior']==prior];speeds=np.array([r['v'] for r in rr]);r=dict(v='uniform',prior=prior)
        for key in ['Z','N90','NQ','low','outside','Z0']:
            r[key]=float(simpson([a[key] for a in rr],x=speeds))
        rows.append(r)
    return rows

def posterior(rows):
    res=[]
    for r in rows:
        for name,eps in [('A',.01),('B',.001),('C',.0001),('Uniform',1.)]:
            den=(1-eps)*r['Z0']+eps*r['Z']
            res.append(dict(v=r['v'],mu0_prior=r['prior'],q_prior=name,P90=eps*r['N90']/den,PQ=eps*r['NQ']/den,Z=den))
    return res

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-nodes", action="store_true", help="integrate the saved node_results.json")
    args = parser.parse_args()
    if args.from_nodes:
        nodes = json.loads((ROOT / "node_results.json").read_text(encoding="utf-8"))
        results = posterior(integrate(nodes))
        (ROOT / "all-speeds.json").write_text(json.dumps(results, allow_nan=False), encoding="utf-8")
        return
    try:
        nodes = load_nodes()
    except (OSError, ValueError) as error:
        raise SystemExit(f"{error}\nComplete run_speed.py and run_outside.py first. Saved results unchanged.") from error
    if not nodes or len(nodes) != len(JOBS):
        raise SystemExit(f"Loaded {len(nodes)} of {len(JOBS)} nodes. Saved results unchanged.")
    rows = integrate(nodes)
    out = posterior(rows)
    # Finish both calculations and reject nonfinite results before replacing either file.
    with TemporaryDirectory(dir=ROOT) as tmp:
        node_path = Path(tmp)/'node_results.json'
        integrated_path = Path(tmp)/'integrated_results.json'
        node_path.write_text(json.dumps(nodes, indent=2, allow_nan=False), encoding="utf-8")
        integrated_path.write_text(json.dumps(dict(integrals=rows, posteriors=out), indent=2, allow_nan=False), encoding="utf-8")
        integrated_path.replace(ROOT/integrated_path.name)
        node_path.replace(ROOT/node_path.name)
    print(f"Loaded {len(nodes)} of {len(JOBS)} nodes", flush=True)
    for r in out:
        if r['v']=='uniform' or any(abs(r['v']-v)<1e-8 for v in [.1,.5,.9]):print(r,flush=True)


if __name__=='__main__':
    main()
