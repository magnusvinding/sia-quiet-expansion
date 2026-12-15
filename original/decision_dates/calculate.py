"""Date-specific probabilities that at least 90% of expansionists are quiet."""
from pathlib import Path
import argparse
import json
import tempfile
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import betaln
from selection import all_weights
from inputs.histograms import SEEDS, read_histogram, read_schedule

ROOT=Path(__file__).resolve().parent
GEOMETRY=json.loads((ROOT/"geometry.json").read_text(encoding="utf-8"))
SPEEDS=("0.1","0.5","0.9","uniform")
PRIORS=("Log-uniform","Soft cutoff")
CONDITIONS=("Unreached","Independently expands")
THRESHOLD, SPLIT = .9, .999
QLOW=.49/SPLIT
QEXTRA=.01/(1.-SPLIT)-QLOW
METRICS=["histories","all","low","high"]

def low(t):
    return np.exp(np.log(THRESHOLD) * (t + 1.))


def high(t):
    return -np.expm1(np.log(SPLIT) * (t + 1.))


def read_batches():
    jobs = read_schedule(ROOT)
    result={}
    for speed in SPEEDS:
        batches={}
        files = sorted(ROOT / "histories" / f"{speed}-{seed}.csv" for seed, _ in SEEDS)
        for path in files:
            data = read_histogram(path, jobs)
            n,k=data.n.to_numpy(),data.k.to_numpy()
            ratio=(n+1.)/(k+1.)
            h=data.histories.to_numpy()
            data["all"]=h*(n-k)/(k+1.)
            data["low"]=h*(ratio*low(k)-low(n))
            data["high"]=h*(ratio*high(k)-high(n))
            group=data.groupby(["batch","scenario","n"],sort=True)[METRICS].sum()
            for batch_id,frame in group.groupby(level="batch"):
                batch=frame.droplevel("batch")
                batches[(path.stem.split("-")[-1],batch_id)]=batch
        if len(batches)!=36:
            raise ValueError(f"Expected 36 batches at speed {speed}, found {len(batches)}")
        result[speed]=batches
    return result

def aggregate(batches):
    return {v:pd.concat(list(batch.values())).groupby(level=["scenario","n"]).sum()
            for v,batch in batches.items()}

def outside_weight(n,v):
    if v=="uniform": return np.exp(betaln(1./3,n+1))/3.
    return np.exp(n*np.log1p(-float(v)**3))

def corrections(group,g,counts,v,switch,thin,tail_scale):
    n=group.index.to_numpy()
    raw=group[["all","low","high"]].to_numpy()/group.histories.to_numpy()[:,None]
    if thin:
        keep=(np.arange(len(n))%2==0)|(n<10)
        n=n[keep]; raw=raw[keep]
    n=np.r_[0.,1.,n]
    raw=np.maximum(0.,np.vstack([np.zeros((2,3)),raw]))
    raw[raw<1.e-130]=0.
    fit=PchipInterpolator(np.log1p(n),raw,axis=0)
    corr=fit(np.log1p(np.minimum(counts,n[-1])))
    if v=="uniform":
        a=np.clip(np.log(np.maximum(1.,counts/switch))/np.log(2.),0.,1.)
        limit=tail_scale*g["asymptotic_correction"]
        # The q>.999 integral tends to the full integral. Retain its finite-count
        # difference from the full integral through the large-n transition.
        high_shift=a*(limit-corr[:,0])
        corr[:,0]+=high_shift
        corr[:,1]*=1.-a
        corr[:,2]=np.maximum(0.,corr[:,2]+high_shift)
    return corr

def evaluate(groups,switch=4800,thin=False,discrete_limit=8192,order=16,tail_scale=1.,geometries=None):
    rows=[]
    for j,g in enumerate(GEOMETRY):
        if geometries is not None and j not in geometries: continue
        n,weights=all_weights(g["cone_ratio_to_today"],discrete_limit,order)
        base=np.stack([np.ones_like(n),np.exp(np.log(THRESHOLD)*(n+1.)),
                       -np.expm1(np.log(SPLIT)*(n+1.))],axis=-1)
        for v in SPEEDS:
            corr=corrections(groups[v].loc[j],g,n,v,switch,thin,tail_scale)
            components=np.einsum("na,nij->aij",(base+corr)*outside_weight(n,v)[:,None],weights)
            if not (np.all(components[2] <= (components[0]-components[1])+1.e-10)):
                raise ValueError("Joint component exceeds the weight of observers inside")
            for i,prior in enumerate(PRIORS):
                for c,condition in enumerate(CONDITIONS):
                    u,l,h=components[:,i,c]
                    z0=weights[0,i,c]
                    for name,num,den in (("Uniform",u-l,u),
                            ("1-50-49",QLOW*(u-l)+QEXTRA*h,.5*z0+QLOW*u+QEXTRA*h)):
                        rows.append(dict(date_Gyr=g["date_Gyr"],shape=g["shape"],mu0_prior=prior,
                            q_prior=name,speed_over_c=v,condition=condition,
                            posterior_percent=100.*num/den,high_q_evidence_weight=num,
                            total_evidence_weight=den,uniform_q_weight=u,q_below_90_weight=l,
                            q_at_least_99_9_weight=h,q_zero_weight=z0,
                            cone_ratio_to_today=g["cone_ratio_to_today"]))
    return pd.DataFrame(rows)

def write_table(frame, name):
    # Keep the reference used by analysis/verify.py independent of this run.
    out = ROOT / "outputs"
    if out.resolve() == ROOT:
        raise ValueError("The outputs directory must be separate from the archived tables")
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / name
        frame.to_csv(staged, index=False)
        staged.replace(out / name)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--resampling",action="store_true")
    args=p.parse_args()
    batches=read_batches()
    groups=aggregate(batches)
    result=evaluate(groups)
    target = "quiet-expansion-by-date.csv"
    write_table(result, target)
    print("Central results available.",flush=True)
    if args.resampling:
        replicates=[]
        for key in next(iter(batches.values())):
            remaining={v:frame-batches[v][key] for v,frame in groups.items()}
            replicates.append(evaluate(remaining).posterior_percent.to_numpy())
        replicates=np.array(replicates)
        b=len(replicates)
        result["batch_SE_pp"]=np.sqrt((b-1.)/b*((replicates-replicates.mean(axis=0))**2).sum(axis=0))
        write_table(result, target)
        checks={}
        for label,settings in (("early_tail_transition",{"switch":2400}),
                               ("late_tail_transition",{"switch":9600}),
                               ("alternate_count_nodes",{"thin":True}),
                               ("tail_limit_plus_5pct",{"tail_scale":1.05})):
            checks[label]=evaluate(groups,**settings).posterior_percent.to_numpy()
        keys=["date_Gyr","shape","mu0_prior","q_prior","speed_over_c","condition"]
        variations=result[keys].copy()
        for name,values in checks.items():
            variations[name+"_minus_central_pp"]=values-result.posterior_percent
        write_table(variations, "numerical-sensitivity.csv")
        print("Maximum simulation standard error:",result.batch_SE_pp.max(),flush=True)

if __name__=="__main__": main()
