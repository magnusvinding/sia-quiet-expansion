"""Ordinary Monte Carlo, with cross-fitted analytic control variates.
Only estimates whose effective sample size and independent checks support
them are selected for the final tables. Rare cells use separate estimators.
"""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
def calculate():
    c=json.loads((ROOT/'config.json').read_text(encoding="utf-8"))
    geometry=json.loads((ROOT/'geometry.json').read_text(encoding="utf-8"))
    out=[]
    for row in geometry:
        mu=row['mu'];d=np.loadtxt(ROOT/f'base{mu:g}.tsv',skiprows=1)
        more=ROOT/f'base{mu:g}_more.tsv'
        if more.exists():d=np.vstack([d,np.loadtxt(more,skiprows=1)])
        k,j=d[:,0],d[:,1];n=len(d)
        targets=np.array([row['EK'],row['claimed'],np.exp(-mu)])
        X=np.c_[k,j,k==0]-targets
        for q in c['q_values']:
            if q in (0,1):
                out.append(dict(mu=mu,q=q,logS=-mu if q==0 else 0,
                    logS_SE=0,logboost=0 if q==0 else mu,
                    PQ=0 if q==0 else row['claimed'],PQ_SE=0,method='exact endpoint'))
                continue
            y=q**k;t=y*j;ys=np.empty(n);ts=np.empty(n)
            for test,train in [(slice(None,n//2),slice(n//2,None)),(slice(n//2,None),slice(None,n//2))]:
                xc=X[train]-X[train].mean(axis=0)
                bs=np.linalg.lstsq(xc,y[train]-y[train].mean(),rcond=None)[0]
                bt=np.linalg.lstsq(xc,t[train]-t[train].mean(),rcond=None)[0]
                ys[test]=y[test]-X[test]@bs;ts[test]=t[test]-X[test]@bt
            S,T=ys.mean(),ts.mean()
            if S<=0:continue
            ss=ys.std(ddof=1)/n**.5;ratio=T/S
            rs=(ts-ratio*ys).std(ddof=1)/n**.5/S
            ess=y.sum()**2/np.dot(y,y) if np.dot(y,y)>0 else 0
            out.append(dict(mu=mu,q=q,S=float(S),S_SE=float(ss),logS=float(np.log(S)),
                logS_SE=float(ss/S),logboost=float(mu+np.log(S)),PQ=float(ratio),PQ_SE=float(rs),
                raw_ESS=float(ess),method='ordinary Monte Carlo with cross-fitted analytic controls',n=n))
    (ROOT/'ordinary_analysis.json').write_text(json.dumps(out,indent=2)+'\n', encoding="utf-8")
    return out
if __name__=='__main__':calculate()
