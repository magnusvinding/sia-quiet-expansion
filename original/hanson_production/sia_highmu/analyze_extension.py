"""Combine retained ordinary-history histograms with the new high-mu runs.

Weights use the common reference (mu=1,q=0), so W_relative=e*mu*E[q**K].
Near-unity q estimates use two-fold cross-fitted linear control variates
with analytic E[K], P(J=1), and P(K=0). No rate/q prior is applied.
"""
from pathlib import Path
import json
import numpy as np
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parent
PRIOR=ROOT/'prior/extracted/sia_shifted_run'
QS=[0.99,0.999,0.9999,0.99999,0.999999,1.0]

def fit(x,y,n):
    mx=np.average(x,axis=0,weights=n);my=np.average(y,weights=n)
    xc=x-mx;yc=y-my
    cov=(xc*n[:,None]).T@xc/n.sum()
    cross=(xc*n[:,None]).T@yc/n.sum()
    return np.linalg.pinv(cov,rcond=1e-12)@cross

def estimate(halves,mu,EK,q):
    # expm1 avoids cancellation when the quiet fraction is very close to 1.
    targets=np.array([EK,-np.expm1(-mu/8),np.exp(-mu)])
    X=[np.column_stack([h[:,0],h[:,1],h[:,0]==0])-targets for h in halves]
    Y=[np.expm1(np.log(q)*h[:,0]) for h in halves]
    Ns=[h[:,2] for h in halves]
    adjusted=[]
    for i in (0,1):
        coef=fit(X[1-i],Y[1-i],Ns[1-i])
        adjusted.append(Y[i]-X[i]@coef)
    N=sum(n.sum() for n in Ns)
    m=sum(np.dot(n,y) for n,y in zip(Ns,adjusted, strict=True))/N
    S=1+m
    var=sum(np.dot(n,(y-m)**2) for n,y in zip(Ns,adjusted, strict=True))/(N-1)
    se=np.sqrt(max(0,var)/N)
    # For tiny S, estimating 1+expm1 is numerically inappropriate. Use direct
    # exponentials and only the K control, or raw sampling if CV is unhelpful.
    if S<1e-5:
        direct=[np.exp(np.log(q)*h[:,0]) for h in halves]
        adj=[]
        for i in (0,1):
            coef=fit(X[1-i],direct[1-i],Ns[1-i])
            adj.append(direct[i]-X[i]@coef)
        S=sum(np.dot(n,y) for n,y in zip(Ns,adj, strict=True))/N
        var=sum(np.dot(n,(y-S)**2) for n,y in zip(Ns,adj, strict=True))/(N-1)
        se=np.sqrt(max(0,var)/N)
    k=np.concatenate([h[:,0] for h in halves]);counts=np.concatenate(Ns)
    z=np.log(q)*k;lograw=logsumexp(z+np.log(counts))-np.log(N)
    ess=np.exp(2*logsumexp(z+np.log(counts))-logsumexp(2*z+np.log(counts)))
    raw_se=np.exp(lograw)*np.sqrt(max(0,N/ess-1)/(N-1))
    return dict(S=float(S),S_SE=float(se),raw_S=float(np.exp(lograw)),raw_S_SE=float(raw_se),raw_ESS=float(ess),samples=int(N),
                raw_by_seed=[float(np.dot(n,np.exp(np.log(q)*h[:,0]))/n.sum()) for h,n in zip(halves,Ns, strict=True)])

def main():
    import sys
    sys.path.insert(0, str(ROOT.parent))
    from history_files import production_histories
    geom=json.loads((ROOT/'geometry.json').read_text(encoding="utf-8"))
    with np.load(PRIOR/'history_summaries.npz') as archive:
        hist = dict(archive)
    rows=[];checks=[]
    for g in geom:
        mu=g['mu']
        if mu<=10000:
            halves=[hist[f'base{mu:g}_half{i}'] for i in range(2)]
        else:
            halves=[]
            for _,a in production_histories(ROOT, mu):
                pairs,ct=np.unique(a[:,:2].astype(int),axis=0,return_counts=True)
                halves.append(np.column_stack([pairs,ct]))
        N=sum(h[:,2].sum() for h in halves)
        meanK=sum(np.dot(h[:,2],h[:,0]) for h in halves)/N
        varK=sum(np.dot(h[:,2],(h[:,0]-meanK)**2) for h in halves)/(N-1)
        checks.append(dict(mu=mu,n=int(N),sample_meanK=float(meanK),analytic_meanK=g['EK'],meanK_SE=float(np.sqrt(varK/N)),z_score=float((meanK-g['EK'])/np.sqrt(varK/N))))
        for q in QS:
            if q==1:
                r=dict(S=1.,S_SE=0.,raw_S=1.,raw_S_SE=0.,raw_ESS=float(N),samples=int(N),raw_by_seed=[1.,1.])
            else:r=estimate(halves,mu,g['EK'],q)
            r.update(mu=mu,q=q,relative_weight=float(np.e*mu*r['S']),relative_weight_SE=float(np.e*mu*r['S_SE']))
            # No-occupation conditional probability has the exact bound
            # E[q^K(1-J)]/E[q^K] <= exp(-mu*v^3)/q^E[K], by Jensen.
            r['log10_unoccupied_upper_bound']=float(min(0,(-mu/8-(0 if q==1 else np.log(q)*g['EK']))/np.log(10)))
            r['late_origin_mean_bound']=g['tail_EK'] if mu>10000 else 0
            rows.append(r)
    out=dict(normalization='W relative to mu=1,q=0: exp(1)*mu*E[q^K]',q_values=QS,results=rows,mean_count_checks=checks)
    (ROOT/'results.json').write_text(json.dumps(out,indent=2)+'\n', encoding="utf-8")
    for c in checks:print('CHECK',c)
    for r in rows:
        print(f"mu={r['mu']:g} q={r['q']:g} Wrel={r['relative_weight']:.9g} SE={r['relative_weight_SE']:.3g} ESS={r['raw_ESS']:.1f}")

if __name__=='__main__':main()
