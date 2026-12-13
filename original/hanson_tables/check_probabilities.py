"""Sampling diagnostics for the new radiation-inclusive quiet probabilities."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import poisson

ROOT=Path(__file__).resolve().parent
runs=[json.loads(p.read_text()) for p in sorted(ROOT.glob('strata_run_*.json'))]
ones=json.loads((ROOT/'one_launch_512.json').read_text())['rows']
total=sum(r['reps'] for r in runs)

def calculate(mu,subset):
    count=sum(r['reps'] for r in subset)
    raw=np.zeros((43,2));hist=[]
    for n in range(43):
        hn=sum(np.array(r['hist'][n],float) for r in subset).reshape(n+1,2)
        hist.append(hn/count)
        raw[:n+1]+=poisson.pmf(n,mu)*hn/count
    one=next(r for r in ones if r['mu']==mu)
    p1=np.array([one['P_K1_J0'],one['P_K1_J1']])
    claim=-np.expm1(-mu/8)
    target=np.array([1-claim-np.exp(-mu)-p1[0],claim-p1[1]])
    scale=target/raw[2:].sum(axis=0)
    p=raw.copy();p[2:]*=scale;p[0]=[np.exp(-mu),0];p[1]=p1
    out=[]
    for q in [.0001,.1,.5,.9,.99]:
        power=q**np.arange(43)
        den=float((power[:,None]*p).sum());num=float(power@p[:,1]);pq=num/den
        average=(power[2:,None]*raw[2:]).sum(axis=0)/raw[2:].sum(axis=0)
        derivative=np.zeros((43,2))
        derivative[2:,0]=-pq/den*scale[0]*(power[2:]-average[0])
        derivative[2:,1]=(1-pq)/den*scale[1]*(power[2:]-average[1])
        variance=0.
        for n,hn in enumerate(hist):
            d=derivative[:n+1];ed=float((hn*d).sum());ed2=float((hn*d*d).sum())
            variance+=poisson.pmf(n,mu)**2*max(0,ed2-ed*ed)/count
        out.append(dict(q=q,percent=100*pq,standard_error_percentage_points=float(100*np.sqrt(variance))))
    return out

rows=[]
for mu in [.1,1.,10.]:
    row=dict(mu=mu,pooled=calculate(mu,runs),by_seed=[calculate(mu,[r]) for r in runs])
    rows.append(row)
    print(json.dumps(row),flush=True)
(ROOT/'quiet_probability_checks.json').write_text(json.dumps(dict(rows=rows,samples_per_N=total),indent=2))
