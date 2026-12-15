"""Estimate relative SIA weights from the simulations and serialize the results."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy.integrate import simpson
from scipy.stats import poisson
from rates import load_rate
from run_all import OLSON_STRATA, check_olson_strata, jobs, read_grid

Q=np.array([0.,.1,.5,.9,.99,.999,.9999,.99999,.999999,1.])
TINY=1e-4
out=Path('results');grid=read_grid(Path.cwd())
t,a,u,h,R,m,F,S,tau=load_rate()
stored_histograms = {}
def decode(raw):
    return np.where(raw>=0,raw,-1-raw),raw>=0
def read_one(path):
    return np.fromfile(path,dtype=np.int32)
def dump_csv(name,rows):
    with (out/name).open('w',newline='', encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def finite(x):
    return float(x) if np.isfinite(x) else None

def count_histogram(files,field,level):
    if stored_histograms:
        records=stored_histograms[field,level]
        signed=np.array([r['actual_K'] if r['reached_J'] else -1-r['actual_K'] for r in records],dtype=np.int32)
        raw=np.repeat(signed,[r['histories'] for r in records])
        return records,raw
    raw=np.concatenate([read_one(f) for f in files])
    vals,n=np.unique(raw,return_counts=True)
    K,J=decode(vals)
    records=[{field:level,'actual_K':int(x),'reached_J':int(y),'histories':int(z)} for x,y,z in zip(K,J,n, strict=True)]
    return records,raw

def conditional_estimates():
    nums=np.arange(max(OLSON_STRATA) + 1)
    pre=np.zeros((len(nums),len(Q),2))
    pre[0,:,0]=1.
    pre[1,:,0]=Q
    records=[]
    for n in nums[2:]:
        hist,raw=count_histogram([Path(f'runs/fixed_{n:03d}_00.bin')],'potential_N',int(n))
        records+=hist
        k,j=decode(raw)
        kval,counts=np.unique(k,return_counts=True)
        freq=counts/len(k)
        mean=n*simpson(m*np.exp((n-1)*np.log1p(-tau)),x=t)/S
        b=int(np.ceil(mean))
        for iq,q in enumerate(Q[1:-1],1):
            # Remove a discrete linear function of K whose conditional mean is known.
            slope=(1-q)/q
            residual=np.expm1(np.log(q)*(kval-b))-slope*(b-kval)
            rbar=freq@residual
            factor=q**b
            pre[n,iq,0]=factor*(1.+slope*(b-mean)+rbar)
            pre[n,iq,1]=factor*np.sqrt((freq@((residual-rbar)**2))/(len(k)-1))
        pre[n,-1,0]=1.
    dump_csv('fixed_count_histories.csv',records)
    return pre

def direct_log_weight(k,mu,kmean,q):
    logq=np.log(q)
    # Correct for Monte Carlo fluctuations in the count using its known mean.
    # The direct log-sum-exp estimator is more stable for the far lower tail.
    if -logq*np.sqrt(kmean)<1.4:
        x=logq*(k-kmean)
        y=np.expm1(x)-x+1.
        base=logq*kmean
    else:
        logSample=logq*k
        base=logSample.max()
        y=np.exp(logSample-base)
    ym=y.mean()
    return 1.+np.log(mu)+base+np.log(ym),y.std(ddof=1)/(np.sqrt(len(k))*ym)

def main():
    out.mkdir(exist_ok=True)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-histograms',action='store_true',help='use the bundled count histograms in results/')
    args=parser.parse_args()
    batches = {}
    if args.from_histograms:
        for filename,field,convert in [('launch_histories.csv','mu',float),('fixed_count_histories.csv','potential_N',int)]:
            with (out/filename).open(encoding="utf-8") as fin:
                for row in csv.DictReader(fin):
                    level=convert(row[field])
                    data={field:level,**{key:int(row[key]) for key in ('actual_K','reached_J','histories')}}
                    stored_histograms.setdefault((field,level),[]).append(data)
        check_olson_strata(
            (n, row["actual_K"], row["reached_J"], row["histories"])
            for (field, n), rows in stored_histograms.items() if field == "potential_N"
            for row in rows
        )
    else:
        for mode,i,n,_seed,b in jobs():
            file=Path(f'runs/{mode}_{i:03d}_{b:02d}.bin')
            batches.setdefault((mode, i), []).append(file)
            if not file.is_file() or file.stat().st_size!=n*4:
                raise RuntimeError(f'Incomplete simulation batch: {file}')
    pre=conditional_estimates()
    records=[]; stats=[]; hist=[]; spreadsheet=[]; maxcut=0
    for ix,lg,mu,km,*_ in grid:
        i=int(ix)
        lines,raw=count_histogram(batches.get(('grid', i), []),'mu',float(mu))
        hist+=lines
        k,j=decode(raw)
        kse=k.std(ddof=1)/np.sqrt(len(k))
        stats.append(dict(mu=float(mu),histories=len(k),exact_mean_K=km,
                      simulated_mean_K=k.mean(),mean_K_se=kse,mean_K_z=(k.mean()-km)/kse,
                      simulated_reached=j.mean(),exact_reached=-np.expm1(-mu/8)))
        if mu<=100:
            pn=poisson.pmf(np.arange(len(pre)),mu)
            est=pn@pre[:,:,0]
            err=np.sqrt((pn**2)@(pre[:,:,1]**2))
            maxcut=max(maxcut,poisson.sf(len(pre)-1,mu)*np.e*mu)
        vals=[]
        for iq,q in enumerate(Q):
            if iq==0:
                logw=1.+np.log(mu)-mu; relse=0.; typ='Exact'
            elif iq==len(Q)-1:
                logw=1.+np.log(mu); relse=0.; typ='Exact'
            elif mu<=100:
                logw=1.+np.log(mu)+np.log(est[iq]);relse=err[iq]/est[iq];typ='Poisson-stratified MC'
            else:
                logw,relse=direct_log_weight(k,mu,km,q);typ='Direct MC'
            w=np.exp(logw); se=w*relse
            shown=bool(w>=TINY)
            rr=dict(mu=float(mu),q=float(q),weight=finite(w) if shown or typ=='Exact' else None,
                    mc_standard_error=finite(se) if shown or typ=='Exact' else None,
                    log_weight=finite(logw) if shown or typ=='Exact' else None,
                    probability_empty=finite(w/(np.e*mu)) if shown or typ=='Exact' else None,
                    method=typ,display='Value' if shown else 'Below 0.0001')
            records.append(rr)
            vals.append(dict(q=float(q),w=float(w),rel=float(relse) if np.isfinite(relse) else None,show=shown,
                          p=float(w/(np.e*mu)),se=finite(se),method=typ))
        spreadsheet.append(dict(id=i,lg=float(lg),mu=float(mu),vals=vals))
    dump_csv('weights.csv',records)
    dump_csv('launch_diagnostics.csv',stats)
    dump_csv('launch_histories.csv',hist)
    (out/'tables.json').write_text(json.dumps(spreadsheet,allow_nan=False), encoding="utf-8")
    print('max absolute weight omitted by N>207 for low-mu strata:',maxcut)
    with (out / "fixed_count_histories.csv").open(newline="", encoding="utf-8") as stream:
        fixed_count = sum(int(row["histories"]) for row in csv.DictReader(stream))
    print("direct histories", sum(i["histories"] for i in stats), "fixed histories", fixed_count)
    print('max abs mean K z',max(abs(x['mean_K_z']) for x in stats),'rms',np.sqrt(np.mean([x['mean_K_z']**2 for x in stats])))
    for row in spreadsheet:
        if row['lg'].is_integer():
            print(f"{row['mu']:>6.0e}",' '.join(f"{i['w']:.7g}" if i['show'] else '<1e-4' for i in row['vals']))
            print('    rel SE', ' '.join(f"{i['rel']:.2g}" if i['show'] else '-' for i in row['vals']))
    good=[(v['rel'],r['mu'],v['q']) for r in spreadsheet if r['lg'].is_integer() for v in r['vals'] if v['show']]
    print('largest relative SE displayed',sorted(good,reverse=True)[:6])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
