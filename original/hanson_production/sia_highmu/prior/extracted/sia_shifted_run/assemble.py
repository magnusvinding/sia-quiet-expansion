"""Assemble the 54 cells; use conservative bounds for difficult rare cells.

For any nonnegative unbiased estimator Shat, Markov's inequality gives
P(S < alpha*Shat) <= alpha. Seven prespecified cells use alpha=.05/7.
Their SMC temperature schedules are fixed using independent pilots, and
normalizers are averaged on the linear scale. The resulting seven lower
bounds have at least 95% simultaneous Monte Carlo coverage, regardless of
normalizer variance or incomplete MCMC mixing. This is conditional on the
specified numerical model, not a statement about physical-model uncertainty.
"""
from pathlib import Path
import json
import math
import numpy as np
from scipy.special import logsumexp
from analyze_ordinary import calculate

ROOT=Path(__file__).resolve().parent
RARE={(1000.,q) for q in [.01,.05,.5]}|{(10000.,q) for q in [.01,.05,.5,.9]}
ALPHA=.05/len(RARE)

def smc(paths,q):
    logs=[]
    for p in paths:
        d=np.loadtxt(p,skiprows=1)
        ix=np.argmin(abs(d[:,1]-q))
        if abs(d[ix,1]-q)>1e-10:raise ValueError(f'{p} has not reached q={q}')
        logs.append(float(d[ix,2]))
    a=np.array(logs);logmean=float(logsumexp(a)-np.log(len(a)))
    y=np.exp(a-a.max())
    relse=float(y.std(ddof=1)/len(y)**.5/y.mean()) if len(y)>1 else None
    return logmean,dict(batch_logS=logs,normalizer_relative_SE=relse,
        batch_log10_boost_spread=float((a.max()-a.min())/np.log(10)))

def first(mu,qs,name):
    d=np.loadtxt(ROOT/(name+'.tsv'),skiprows=1)
    bound=json.loads((ROOT/'first_origin_bounds.json').read_text(encoding="utf-8"))['224'];out={}
    for q in qs:
        raw=np.exp(d[:,2]+d[:,0]*np.log(q));ctrl=np.exp(d[:,2]+(1+d[:,3])*np.log(q))
        extra=raw-ctrl;S=bound[f'{mu:g},{q:g}']+extra.mean();tt=raw*d[:,1]
        PQ=tt.mean()/S
        out[q]=dict(mu=mu,q=q,logS=float(np.log(S)),
            logS_SE=float(extra.std(ddof=1)/len(d)**.5/S),
            PQ=float(PQ),PQ_SE=float((tt-PQ*extra).std(ddof=1)/len(d)**.5/S),
            method='first-origin importance sampling with analytic control',n=len(d),
            analytic_lower_bound_S=bound[f'{mu:g},{q:g}'])
    return out

def main():
    cfg=json.loads((ROOT/'config.json').read_text(encoding="utf-8"));geo=json.loads((ROOT/'geometry.json').read_text(encoding="utf-8"))
    rows={(r['mu'],r['q']):r for r in calculate()}
    for mu,name in [(10.,'first10low'),(100.,'first100low')]:
        for q,r in first(mu,[.01,.05],name).items():rows[mu,q]=r
    paths=[ROOT/f'prod100_{j}.tsv' for j in range(6)]
    logS,info=smc(paths,.5)
    rows[100.,.5]=dict(mu=100.,q=.5,logS=logS,method='six independent SMC runs, original all-point mutation kernels',**info)
    for mu,n in [(1000.,4),(10000.,2)]:
        paths=[ROOT/f'fixed{mu:g}_{j}.tsv' for j in range(n)]
        for q in cfg['q_values']:
            if (mu,q) not in RARE:continue
            logS,info=smc(paths,q)
            rows[mu,q]=dict(mu=mu,q=q,logS=logS,
                method='fixed-schedule SMC; conservative simultaneous lower bound',
                logS_lower=logS+math.log(ALPHA),bound_alpha=ALPHA,
                bound_coverage='at least 95% simultaneous across seven marked cells',**info)
    ls,info=smc([ROOT/f'fixed1000_{j}.tsv' for j in range(4)],.9)
    rows[1000.,.9]=dict(mu=1000.,q=.9,logS=ls,
        method='four independent fixed-schedule SMC runs; checked against ordinary Monte Carlo',**info)
    # An independently sampled unoccupied cone, including its exact void factor.
    shellhigh=np.loadtxt(ROOT/'shell100high.tsv',skiprows=1)
    shelllow=np.loadtxt(ROOT/'shell100low.tsv',skiprows=1)
    shellhalf=np.loadtxt(ROOT/'shell100half.tsv',skiprows=1)
    shell1000=np.loadtxt(ROOT/'shell1000.tsv',skiprows=1)
    for mu in cfg['mu_values']:
        gm=next(g for g in geo if g['mu']==mu)
        for q in cfg['q_values']:
            r=rows[mu,q];r['A']=gm['A'];r['logboost']=mu+r['logS']
            r['log10_boost_estimate']=r['logboost']/math.log(10)
            r['logW']=math.log(gm['A'])+r['logS']
            if 'logS_lower' in r:
                r['log10_boost_lower']=(mu+r['logS_lower'])/math.log(10)
                r['display_lower_power10']=math.floor(r['log10_boost_lower'])
            if q in (0,1):continue
            if mu==100:
                d=shelllow if q<=.05 else (shellhalf if q==.5 else shellhigh)
                l=d[:,2]+d[:,0]*math.log(q)
                logB=float(logsumexp(l)-math.log(len(d)))
                if q<=.5:logB=float(np.logaddexp(-mu,logB))  # exact no-origin contribution
                r['log_unoccupied_weight']=logB
                r['log_probability_unoccupied']=logB-r['logS']
                r['PQ']=float(-math.expm1(logB-r['logS']))
                r['occupation_method']='independent conditional-unoccupied simulation / first-origin importance sampling'
            elif mu==1000:
                ix=np.argmin(abs(shell1000[:,1]-q));logB=float(shell1000[ix,2])
                if abs(shell1000[ix,1]-q)>1e-10:raise ValueError('Missing shell target')
                r['log_unoccupied_weight']=logB;r['log_probability_unoccupied']=logB-r['logS']
                r['PQ']=float(-math.expm1(logB-r['logS']))
                r['occupation_method']='separate shell-SMC estimate; rounded to approximately 100 percent'
            elif mu==10000:
                ls=r.get('logS_lower',r['logS'])
                r['log_probability_unoccupied_upper']=-1250-ls
                r['PQ']=float(-math.expm1(-1250-ls))
                r['occupation_method']='unoccupied weight <= exp(-1250); use S lower bound where available'
    result=dict(config=cfg,geometry=geo,results=[rows[m,q] for m in cfg['mu_values'] for q in cfg['q_values']],
        notes=dict(priors='none',rare_cell_reporting='conservative lower bounds; accompanying point estimates are provisional',
            median='median over pooled actual launches in the past light cone, before conditioning on empty skies',
            geometry='unconditioned on quiet labels and empty-sky evidence',
            occupation='conditional on the specified parameter values and the empty-sky / observer evidence'))
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n', encoding="utf-8")
    return result

if __name__=='__main__':main()
