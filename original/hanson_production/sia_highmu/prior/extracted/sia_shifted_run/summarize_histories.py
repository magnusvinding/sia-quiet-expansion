"""Lossless sufficient summaries for observer weights on any quiet grid.

Ordinary histories retain exact (K,J) frequencies for each cross-fit half.
First-origin histories retain count, sum(w), sum(w^2) for each (K,J,N).
These reproduce means, variances and covariances of w*q^K, w*q^(N+1),
and their J-weighted versions without retaining hundreds of MB of raw text.
Continuous first-origin positions are not needed for the published tables.
"""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent
def main():
    data={};meta={}
    for mu in [.1,1,10,100,1000,10000]:
        name=f'base{mu:g}';d=np.loadtxt(ROOT/(name+'.tsv'),skiprows=1,usecols=(0,1))
        more=ROOT/(name+'_more.tsv')
        if more.exists():d=np.vstack([d,np.loadtxt(more,skiprows=1,usecols=(0,1))])
        for half,sl in enumerate([slice(None,len(d)//2),slice(len(d)//2,None)]):
            x=d[sl].astype(int);keys=2*x[:,0]+x[:,1];counts=np.bincount(keys);ids=np.flatnonzero(counts)
            prefix=f'{name}_half{half}'
            data[prefix]=np.c_[ids//2,ids%2,counts[ids]]
            meta[prefix]=dict(columns=['K','J','count'],n=len(x))
    for name in ['first10low','first100low','first100half','first100half_alt','shell100low','shell100half']:
        d=np.loadtxt(ROOT/(name+'.tsv'),skiprows=1,usecols=(0,1,2,3));K=d[:,0].astype(int);J=d[:,1].astype(int);N=d[:,3].astype(int)
        stride=int(N.max()+1);key=2*(K*stride+N)+J;w=np.exp(d[:,2])
        count=np.bincount(key);sw=np.bincount(key,weights=w);sw2=np.bincount(key,weights=w*w);ids=np.flatnonzero(count)
        data[name]=np.c_[ids//2//stride,ids%2,ids//2%stride,count[ids],sw[ids],sw2[ids]]
        meta[name]=dict(columns=['K','J','N','count','sum_weight','sum_weight_squared'],n=len(d))
        print(name,len(d),'histories ->',len(ids),'groups',flush=True)
    d=np.loadtxt(ROOT/'shell100high.tsv',skiprows=1);key=2*d[:,0].astype(int)+d[:,1].astype(int)
    co=np.bincount(key);ids=np.flatnonzero(co);data['shell100high']=np.c_[ids//2,ids%2,co[ids]]
    meta['shell100high']=dict(columns=['K','J','count'],n=len(d),log_importance_weight=-12.5)
    np.savez_compressed(ROOT/'history_summaries.npz',**data)
    (ROOT/'history_summaries.json').write_text(json.dumps(meta,indent=2)+'\n', encoding="utf-8")
if __name__=='__main__':main()
