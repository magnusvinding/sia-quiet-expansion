"""Stratified estimates and sampling errors for quiet occupation and relative SIA weights."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import poisson

ROOT=Path(__file__).resolve().parent


def main():
    runs=[json.loads(p.read_text(encoding="utf-8")) for p in [ROOT / f'strata_run_{seed}.json' for seed in (2026111701, 2026111702)]]
    ones=json.loads((ROOT/'one_launch_512.json').read_text(encoding="utf-8"))['rows']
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

        def standard_error(derivative):
            # Independent fixed-N strata. Each histogram estimates a multinomial
            # distribution with the same number of draws, pooled across seeds.
            variance=0.
            for n,hn in enumerate(hist):
                d=derivative[:n+1];ed=float((hn*d).sum());ed2=float((hn*d*d).sum())
                variance+=poisson.pmf(n,mu)**2*max(0,ed2-ed*ed)/count
            return float(np.sqrt(variance))

        out=[]
        for q in [.0001,.1,.5,.9,.99]:
            power=q**np.arange(43)
            den=float((power[:,None]*p).sum());num=float(power@p[:,1]);pq=num/den
            average=(power[2:,None]*raw[2:]).sum(axis=0)/raw[2:].sum(axis=0)
            # Differentiate E[q^K] after normalizing the K >= 2 mass separately
            # for each occupation state. The K = 0 and K = 1 terms are fixed.
            dF=np.zeros_like(raw)
            dF[2:]=scale*(power[2:,None]-average)
            dPQ=dF*np.array([-pq,1-pq])/den
            out.append(dict(q=q,percent=100*pq,standard_error_percentage_points=100*standard_error(dPQ),
                            relative_SIA_weight=float(np.e*mu*den),
                            relative_SIA_weight_SE=float(np.e*mu*standard_error(dF))))
        return out

    rows=[]
    for mu in [.1,1.,10.]:
        row=dict(mu=mu,pooled=calculate(mu,runs),by_seed=[calculate(mu,[r]) for r in runs])
        rows.append(row)
        print(json.dumps(row),flush=True)
    (ROOT/'quiet_probability_checks.json').write_text(json.dumps(dict(rows=rows,samples_per_N=total),indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
