"""Continuous SIA weights from saved and additional Monte Carlo histories.

The simulator's independent coordinate is mu, and its sufficient statistic is
K, the number of accepted launches in the past light cone. No parameter priors
or integrations over priors are used in these figures.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parent.parent
WORK=Path(__file__).resolve().parent
SRC=ROOT/'hanson_production'
PRIOR=SRC/'sia_highmu/prior/extracted/sia_shifted_run'
BASE_MU=np.r_[.1,1.,10.,10.**np.arange(2,11)]

def load_inputs():
    import sys
    sys.path.insert(0, str(SRC))
    from history_files import SURFACE_SEEDS, production_histories, read_history
    with np.load(PRIOR/'history_summaries.npz') as archive:
        hist = dict(archive)
    geo=json.loads((SRC/'sia_highmu/geometry.json').read_text(encoding="utf-8"))+json.loads((SRC/'sia_mu10/geometry.json').read_text(encoding="utf-8"))
    added=json.loads((WORK/'added_geometry.json').read_text(encoding="utf-8"))
    ek={g['mu']:g['EK'] for g in geo+added}
    mus=np.sort(np.r_[BASE_MU,[g['mu'] for g in added]])
    halves=[]
    for mu in mus:
        is_base=np.any(np.isclose(mu,BASE_MU,rtol=1e-12))
        if is_base and mu<=10000:
            hs=[hist[f'base{mu:g}_half{i}'].astype(float) for i in [0,1]]
        else:
            if not is_base:
                count = next(g['samples'] // 2 for g in added if g['mu'] == mu)
                draws = [read_history(WORK / f"production_{mu:.12g}_{seed}.tsv", count)
                         for seed in SURFACE_SEEDS]
            else:
                where=SRC/('sia_highmu' if mu<=1e7 else 'sia_mu10')
                draws = [data for _, data in production_histories(where, mu)]
            hs=[]
            for a in draws:
                k,n=np.unique(a[:,:2].astype(int),axis=0,return_counts=True)
                hs.append(np.c_[k,n].astype(float))
        halves.append(hs)
    return mus,halves,ek,hist

def controlled_log_survival(hs,mu,EK,r):
    """Vectorized two-fold cross-fitted controls, retaining log accuracy.

    r is the residual loud fraction 1-q, stored directly even near q=1.
    The exact controls are E[K], P(J=1), and P(K=0). The log1p/expm1
    representation avoids cancellation near q=1. For tiny survival
    probabilities direct exponentials avoid cancellation near survival=0.
    """
    n=[h[:,2] for h in hs]
    N=sum(x.sum() for x in n)
    target=np.array([EK,-np.expm1(-mu/8),np.exp(-mu)])
    X=[np.c_[h[:,0],h[:,1],h[:,0]==0]-target for h in hs]
    B=[]
    for x,ct in zip(X,n, strict=True):
        xc=x-np.average(x,axis=0,weights=ct)
        cov=(xc*ct[:,None]).T@xc/ct.sum()
        B.append(np.linalg.pinv(cov,rcond=1e-12)@(xc*ct[:,None]).T/ct.sum())
    with np.errstate(divide='ignore',invalid='ignore'):
        logq=np.log1p(-r)
    logq=np.where(r==1,-1e300,logq)
    z=[h[:,0,None]*logq[None,:] for h in hs]
    near=[np.expm1(a) for a in z]
    adj=[near[i]-X[i]@(B[1-i]@near[1-i]) for i in [0,1]]
    m=sum(ct@y for ct,y in zip(n,adj, strict=True))/N
    logS=np.full(r.shape,np.nan)
    stable=(m>-.99)&(m<=0)
    logS[stable]=np.log1p(m[stable])
    direct=[np.exp(a) for a in z]
    da=[direct[i]-X[i]@(B[1-i]@direct[1-i]) for i in [0,1]]
    S=sum(ct@y for ct,y in zip(n,da, strict=True))/N
    good=(~stable)&(S>0)&(S<=1)
    logS[good]=np.log(S[good])
    # Empirical fallback is used only where a tiny controlled estimate is
    # unstable; these regions are beneath the visible weight threshold.
    k=np.concatenate([h[:,0] for h in hs]);ct=np.concatenate(n)
    raw=logsumexp(k[:,None]*logq[None,:]+np.log(ct)[:,None],axis=0)-np.log(N)
    bad=~np.isfinite(logS)
    logS[bad]=raw[bad]
    logS=np.minimum(logS,0)
    # Exact model inequalities: quiet >= intrinsic non-expansion; Jensen.
    logS=np.maximum(logS,-mu*r)
    logS=np.maximum(logS,logq*EK)
    logS[r==1]=-mu
    logS[r==0]=0
    return logS

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORK / "outputs", help="directory for the rebuilt grids and validation report")
    out = parser.parse_args().out
    if out.resolve() == WORK:
        parser.error("Choose an output directory separate from the bundled Hanson grid.")
    out.mkdir(parents=True, exist_ok=True)
    mus,halves,ek,hist=load_inputs()
    # Fine coverage on the linear overview and at each successive nine.
    r=np.unique(np.r_[np.linspace(1,.1,181),np.geomspace(.1,1e-12,441),0])[::-1]
    ls=[];summaries=[]
    for mu,hs in zip(mus,halves, strict=True):
        row=controlled_log_survival(hs,mu,ek[mu],r)
        if mu==10:
            # The retained first-origin importance sample resolves low-q
            # rare histories at mu=10 more accurately than ordinary sampling.
            a=hist['first10low'];k,ct,sw=a[:,0],a[:,3],a[:,4]
            p1=json.loads((PRIOR/'first_P1_reference.json').read_text(encoding="utf-8"))['224']['10']
            q=1-r
            powers=np.exp(k[:,None]*np.log(np.maximum(q[None,:],1e-300)))
            remainder=((powers*(k[:,None]>1))*sw[:,None]).sum(axis=0)/ct.sum()
            rare=np.log(np.exp(-10)+q*p1+remainder)
            # C2 blending in a region where both estimates are resolved.
            s=np.clip((q-.2)/.3,0,1);blend=s*s*s*(10-15*s+6*s*s)
            row=(1-blend)*rare+blend*row
            row[r==1]=-10;row[r==0]=0
        ls.append(row)
        count=sum(h[:,2].sum() for h in hs)
        mean=sum(h[:,0]@h[:,2] for h in hs)/count
        summaries.append(dict(mu=float(mu),histories=int(count),analytic_mean_K=ek[mu],sample_mean_K=float(mean)))
    ls=np.array(ls)
    # Attenuation divided by residual loud fraction has the finite q=1
    # limit E[K]. Interpolate its logarithm in log(mu) using PCHIP.
    T=np.zeros_like(ls)
    T[:,r>0]=-ls[:,r>0]/r[r>0]
    T[:,r==0]=np.array([ek[m] for m in mus])[:,None]
    T=np.maximum(T,1e-300)
    logT=np.log(T)
    base=np.array([np.any(np.isclose(m,BASE_MU,rtol=1e-12)) for m in mus])
    interp=PchipInterpolator(np.log10(mus[base]),logT[base],axis=0)
    predicted=-np.exp(interp(np.log10(mus[~base])))*r[None,:]
    actual=ls[~base]
    logw=1+np.log(mus[~base,None])+actual
    # Compare the plotted transformed height, not unresolvable tail ratios.
    def height(lw):return np.logaddexp(0,lw)/np.log(10)
    dz=np.abs(height(1+np.log(mus[~base,None])+predicted)-height(logw))
    valid=(logw>np.log(.01))&(r[None,:]>0)
    diagnostics=dict(intermediate_rates=int((~base).sum()),
        max_height_error_before_refinement=float(dz[valid].max()),
        p95_height_error_before_refinement=float(np.quantile(dz[valid],.95)),
        weight_normalization='W_Q=e*mu*E[q^K]; W_p=mu0*exp(1-p*mu0)',
        interpolation='PCHIP in log(mu) of log((-log E[q^K])/(1-q)); finite q=1 limit E[K]',
        geometry='p=1, common expansion speed .5c, original shifted hard-steps shape and cosmology',
        uncertainty='Smooth quiet surface is a Monte Carlo and interpolation estimate, not an analytic solution.',
        summaries=summaries)
    np.savez_compressed(out/'continuous_weights.npz',mu=mus,residual=r,logS=ls,logT=logT,EK=np.array([ek[m] for m in mus]))
    (out/'validation.json').write_text(json.dumps(diagnostics,indent=2)+'\n', encoding="utf-8")
    # Histograms are sufficient to reproduce the weight estimates.
    arrays={}
    for i,hs in enumerate(halves):
        for j,h in enumerate(hs):arrays[f'mu_{i:02d}_half_{j}']=h
    arrays['first10low']=hist['first10low']
    np.savez_compressed(out/'retained_histograms.npz',**arrays)
    print(json.dumps({k:v for k,v in diagnostics.items() if k!='summaries'},indent=2))

if __name__=='__main__':main()
