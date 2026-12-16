"""Randomized spatial integration at fixed v and conditional medians at uniform v."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import qmc

if __spec__ is not None and __spec__.parent.startswith("sia_quiet_expansion."):
    from ...model.geometry import RHO
    from ...model.shapes import BY_KEY
else:
    if __spec__ is None or not __spec__.parent:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from model.geometry import RHO
    from model.shapes import BY_KEY

ROOT = Path(__file__).resolve().parent
import os
WORK = Path(os.environ.get("SIA_SHAPE_WORK", ROOT / "work"))
PRIORS = ("Log-uniform", "Soft cutoff")
QUIET = {"A": 0.01, "B": 0.001, "C": 0.0001}
FIELDS = ("stellar_mass_MW", "distance_Mly", "civs_per_MW", "civs_per_quiet_territory")
# Decades. Histograms are interpolated on output values only. Scenario parameters stay continuous.
RANGES = ((-9,11),(-9,5.2),(-16,10),(-22,16))
BINS = 32768
GROUPS = 16
SOBOL_BITS = 52


def primitive(z):
    return z*ndtr(z)+np.exp(-0.5*z*z)/np.sqrt(2*np.pi)


SOFT_NORM = primitive(8)-primitive(-3)
LOG_GRID = np.linspace(-1,10,65537)
SOFT_TAIL = (primitive(7-LOG_GRID)-primitive(-3))/SOFT_NORM
ATOM_EVIDENCE = quad(lambda x: -np.expm1(-10.**x)/11,-1.,10.,epsabs=1e-13)[0]


def tails(log_mu):
    lower = np.clip(log_mu, -1,10)
    return (10-lower)/11, (primitive(7-lower)-primitive(-3))/SOFT_NORM


@lru_cache(None)
def geometry(key):
    with np.load(WORK/key/'geometry.npz') as data:
        return {k:data[k] for k in data.files}


def preload_sobol():
    """Load the Sobol direction numbers once at the workers' precision."""
    qmc.Sobol(7, scramble=False, bits=SOBOL_BITS, seed=1)


def spatial(key, mode, idx, power, *, work=WORK):
    salt = 0 if mode=="fixed" else 1000003
    seq = qmc.Sobol(7,scramble=True,bits=SOBOL_BITS,seed=335987+104729*idx+salt)
    sample = seq.random_base2(power)
    binary = work / ("spatial.exe" if os.name == "nt" else "spatial")
    r = subprocess.run([str(binary), str(4736999+3419021*idx+salt),mode],
                       input=sample.astype('<f8').tobytes(),cwd=work/key,stdout=subprocess.PIPE,check=True)
    cols = 3 if mode=="fixed" else 11
    data = np.frombuffer(r.stdout,dtype='<f8').reshape(2**power,cols)
    if not np.isfinite(data).all():
        raise ArithmeticError(f"Nonfinite {mode} sample for {key} in scramble {idx}.")
    if (data[:,0] <= 0).any() or (mode == "uniform" and (data[:,1] <= 0).any()):
        raise ValueError("Spatial integration requires positive abundance and speed")
    return data.T


def hist(values,weights,metric):
    if not (np.isfinite(values).all() and np.isfinite(weights).all()):
        raise ValueError(f"Nonfinite histogram input for {FIELDS[metric]}")
    lo,hi = RANGES[metric]
    y = np.log10(np.maximum(1e-40,values))
    n = np.clip(np.floor((y-lo)*BINS/(hi-lo)).astype(int),0,BINS-1)
    return np.bincount(n,weights=weights,minlength=BINS)


def quantiles(histograms):
    out = np.empty(histograms.shape[:-1])
    for j in range(histograms.shape[0]):
        for m,(lo,hi) in enumerate(RANGES):
            h = histograms[j,m]
            cum = np.r_[0.,np.cumsum(h)]
            if not (cum[-1]>0):
                raise ValueError("No positive mass in the conditional histogram")
            target = cum[-1]/2
            i = np.flatnonzero(cum>=target)[0]
            frac = (target-cum[i-1]) / (cum[i]-cum[i-1])
            out[j,m] = 10.**(lo + ((i-1)+frac)*(hi-lo)/len(h))
    return out


def probabilities(moments):
    empty,low = np.moveaxis(moments,-1,0)
    vals = []
    for eps in QUIET.values():
        den = eps*empty + (1-eps)*ATOM_EVIDENCE
        vals.append(100*eps*(empty-low)/den)
    return np.stack(vals,axis=-1)


def jackknife(samples):
    return samples.std(axis=0,ddof=1)*(len(samples)-1)/np.sqrt(len(samples))


def batch(key, index, power):
    mu, empty, r = spatial(key, "fixed", index, power)
    fixed_w = np.maximum(0, (10-np.maximum(-1,np.log10(mu)))/11)*empty
    fixed = np.array([fixed_w.mean(),np.mean(fixed_w*(r>.1))])
    data = spatial(key, "uniform", index, power)
    mu,v,uniform_draw,empty,outside,inside,birth,arrival,distance,r,ref = data
    n = len(mu)
    g = geometry(key)
    log_mu = np.log10(mu)
    z = mu*v**3
    log_z = np.log10(z)
    D = np.exp(np.interp(log_z,g["logz"],g["logD"]))
    C = np.exp(np.interp(log_z,g["logz"],g["logC"]))
    mass = RHO*g["S"]*(-np.expm1(-z))/(mu*D)
    if (distance<0).any() or (birth>arrival+1e-12).any():raise ArithmeticError("Invalid first-arrival draw")
    all_hist = []
    checks = []
    for j,tail in enumerate(tails(log_mu)):
        lower = np.maximum(-1.,log_mu)
        y0 = lower+uniform_draw*(10-lower) if j==0 else np.interp((1-uniform_draw)*tail,SOFT_TAIL[::-1],LOG_GRID[::-1])
        mu0 = 10.**y0
        if np.min(mu0/mu)<.99999995:raise ArithmeticError("Truncated mu0 sample out of support.")
        scenario_weight = (empty-outside)*tail/n
        host_weight = inside*tail/n
        vals = (mass,distance*1000.,mu0*g['H']/(g['S']*RHO),mu0/mu*C/D)
        all_hist.append([hist(val,host_weight if m==1 else scenario_weight,m) for m,val in enumerate(vals)])
        checks.append([scenario_weight.sum(),host_weight.sum()])
    return fixed, np.array(checks),np.array(all_hist)


def dump(path,rows):
    with path.open("w",newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_shape(key, fixed, checks, grouped, power):
    p = probabilities(fixed.mean(axis=0))
    loo_fix = (fixed.sum(axis=0)-fixed)/(len(fixed)-1)
    pse = jackknife(probabilities(loo_fix))
    all_hist = grouped.sum(axis=0)
    med = quantiles(all_hist)
    mse = jackknife(np.asarray([quantiles(all_hist-h) for h in grouped]))
    # Empirical variation in half runs supplies an additional convergence check.
    half = np.array([quantiles(grouped[::2].sum(axis=0)),quantiles(grouped[1::2].sum(axis=0))])
    diffs = checks[:,:,1]-checks[:,:,0]
    dse = diffs.std(axis=0,ddof=1)/np.sqrt(len(diffs))
    count = json.loads((WORK/key/'geometry.json').read_text(encoding="utf-8"))['mean_launches']
    frows = [dict(shape=key,mu0_prior="Log-uniform",speed=0.5,mu_for_expected_launches=1e10,
                  expected_launches=count,q_prior=q,posterior_high_q_pct=est,numerical_se_pp=err,
                  draws=len(fixed)*2**power) for q,est,err in zip(QUIET,p,pse, strict=True)]
    hrows=[]
    for j,prior in enumerate(PRIORS):
        for m,quantity in enumerate(FIELDS):
            hrows.append(dict(shape=key,mu0_prior=prior,quantity=quantity,median=med[j,m],numerical_se=mse[j,m],
                              half_1=half[0,j,m],half_2=half[1,j,m],draws=len(fixed)*2**power))
    crows=[dict(shape=key,mu0_prior=prior,inside_evidence=checks[:,j,0].mean(),
                inside_evidence_direct=checks[:,j,1].mean(),direct_minus_main_se=dse[j],
                difference_in_se=diffs[:,j].mean()/dse[j]) for j,prior in enumerate(PRIORS)]
    return frows,hrows,crows


def run(keys, samples, power, start, workers, output):
    out=ROOT/output
    out.mkdir(exist_ok=True,parents=True)
    preload_sobol()
    for key in keys:
        d=out/key
        d.mkdir(exist_ok=True)
        grouped=np.zeros((GROUPS,2,4,BINS))
        geometry(key)
        fixed=[];checks=[]
        with ThreadPoolExecutor(workers) as pool:
            jobs=pool.map(lambda idx, key=key:batch(key,idx,power),range(start,start+samples))
            for j,(mom,inside,h) in enumerate(jobs):
                grouped[j%GROUPS]+=h
                fixed.append(mom);checks.append(inside)
        fixed=np.asarray(fixed);checks=np.asarray(checks)
        np.savez(d/'moments.npz',fixed=fixed,checks=checks)
        np.save(d/'group_hist.npy',grouped)
        frows,hrows,crows=summarize_shape(key,fixed,checks,grouped,power)
        for name,rows in (("fixed",frows),("medians",hrows),("controls",crows)):dump(d/(name+'.csv'),rows)
        print(key, "P(high q)", [round(r['posterior_high_q_pct'],4) for r in frows],
              "mass L/S", [round(r['median']) for r in hrows if r['quantity']=='stellar_mass_MW'],
              "max median SE %", round(max(100*r['numerical_se']/r['median'] for r in hrows),3),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("shapes",nargs="*",default=list(BY_KEY))
    parser.add_argument("--batches",type=int,default=64)
    parser.add_argument("--power",type=int,default=17)
    parser.add_argument("--seed-start",type=int,default=4400)
    parser.add_argument("--workers",type=int,default=7)
    parser.add_argument("--output",default="production")
    args=parser.parse_args()
    if args.batches%GROUPS!=0:raise SystemExit("Use a multiple of 16 independent scrambles.")
    run(args.shapes,args.batches,args.power,args.seed_start,args.workers,args.output)
