"""Rebuild the Cook figure grid from the saved conditioned and unconditioned histories."""
import numpy as np
import pandas as pd
from run_first import FIRST_JOBS
from scipy.special import logsumexp
from scipy.stats import poisson
from analyze import Q,MUS,MEAN,OUT,hist_fixed,samples,log_pgf

def make_surface():
    with np.load(OUT/'one_source.npz') as archive:
        fixed,_=hist_fixed(None,archive['mass'])
    highq=1-10.**(-np.linspace(1.,8.,176))
    qgrid=np.unique(np.r_[np.linspace(0,1,141),highq,Q])
    logs=np.empty((53,len(qgrid))); ids=np.arange(209)
    first_tables={}
    for i in range(13,18):
        d = pd.concat([pd.read_csv(f"runs/first_{i:02d}_{b}.csv") for ix, b in FIRST_JOBS if ix == i])
        d['mass']=d.stratum_mass*d['count']/d.groupby(['time_bin','radius_bin'])['count'].transform('sum')
        first_tables[i]=d.groupby('K').mass.sum()
    for i,mu in enumerate(MUS):
        raw=samples('grid',i,None); k=np.where(raw>=0,raw,-1-raw)
        if mu<=100:pk=np.tensordot(poisson.pmf(ids,mu),fixed,axes=(0,0)).sum(axis=1)
        for j,q in enumerate(qgrid):
            if q==0:lp=-mu
            elif q==1:lp=0.
            elif mu<=100:lp=np.log(pk@(q**ids))
            elif i in first_tables and .65<=q<=.94:
                kt=first_tables[i];lp=np.logaddexp(-mu,np.log(-np.expm1(-mu))+logsumexp(kt.index.to_numpy()*np.log(q),b=kt.to_numpy()))
            else:lp=log_pgf(k,MEAN[i],q)[0]
            logs[i,j]=1+np.log(mu)+lp
    # log W = 1 + log(mu) + log S. K <= N and N ~ Poisson(mu) imply
    # log S >= -mu*(1-q). Keep a mask so a bound cannot pass for a measurement.
    floor = 1 + np.log(MUS[:, None]) - MUS[:, None] * (1 - qgrid)
    unresolved = logs < floor - 1e-10
    logs = np.maximum(logs, floor)
    if np.any(np.diff(logs, axis=1) < -1e-10):
        raise ValueError("Nonmonotone Cook surface after applying the Poisson bound")
    np.savez_compressed(OUT/'relative_weight_surface.npz', mu=MUS, q=qgrid,
                        log_relative_SIA_weight=logs, unresolved=unresolved)

if __name__ == '__main__':
    make_surface()
