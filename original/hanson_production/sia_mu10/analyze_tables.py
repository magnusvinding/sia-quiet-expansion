"""Extend the common-reference SIA table through mu=1e10.

Hard low-q cells are bounded from above by a larger-q calculation, using
monotonicity of E[q**K]. We do not identify a sampled underflow with zero.
The numerical upper estimates include five estimated MC standard errors;
they are not claimed to be distribution-free probability guarantees.
"""
from pathlib import Path
import json
import sys
import math
import numpy as np
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'sia_highmu'
PRIOR=PREV/'prior/extracted/sia_shifted_run'
sys.path.insert(0,str(PREV))
from analyze_extension import estimate
sys.path.insert(0, str(ROOT.parent))
from history_files import production_histories
LOW=[0.,.01,.05,.1,.5,.9,.99]
HIGH=[.999,.9999,.99999,.999999,1.]
MUS=[.1,1.,10.]+[10.**i for i in range(2,11)]
AUX={100:.8,1000:.93,10000:.98,1e5:.994,1e6:.997,1e7:.998,1e8:.999,1e9:.9995,1e10:.9998}

def get_halves(mu,hist):
    if mu<=10000:return [hist[f'base{mu:g}_half{i}'] for i in (0,1)]
    parent=PREV if mu<=1e7 else ROOT
    halves=[]
    for _,a in production_histories(parent, mu):
        pairs,ct=np.unique(a[:,:2].astype(int),axis=0,return_counts=True)
        halves.append(np.c_[pairs,ct])
    return halves

def main():
    with np.load(PRIOR/'history_summaries.npz') as archive:
        hist = dict(archive)
    original=json.loads((PRIOR/'results.json').read_text(encoding="utf-8"))['results']
    earlier=json.loads((PREV/'results.json').read_text(encoding="utf-8"))['results']
    orig={(r['mu'],r['q']):r for r in original};old={(r['mu'],r['q']):r for r in earlier}
    geo={r['mu']:r for r in json.loads((PREV/'geometry.json').read_text(encoding="utf-8"))+json.loads((ROOT/'geometry.json').read_text(encoding="utf-8"))}
    out=[];bounds=[];checks=[]
    for mu in MUS:
        halves=get_halves(mu,hist);EK=geo[mu]['EK'];N=sum(h[:,2].sum() for h in halves)
        mean=sum(h[:,0]@h[:,2] for h in halves)/N
        var=sum(((h[:,0]-mean)**2)@h[:,2] for h in halves)/(N-1)
        checks.append(dict(mu=mu,n=int(N),sample_EK=float(mean),analytic_EK=EK,SE_EK=float(np.sqrt(var/N)),z_EK=float((mean-EK)/np.sqrt(var/N))))
        bound=None
        if mu in AUX:
            qaux=AUX[mu];e=estimate(halves,mu,EK,qaux)
            bound=dict(mu=mu,q_aux=qaux,relative_weight=float(math.e*mu*e['S']),SE=float(math.e*mu*e['S_SE']),ESS=e['raw_ESS'])
            bound['upper_estimate']=bound['relative_weight']+5*bound['SE']
            if not (0<bound['upper_estimate']<.001):
                raise ValueError("Invalid upper estimate", (mu,bound))
            bounds.append(bound)
        for q in LOW+HIGH:
            row=dict(mu=mu,q=q)
            if q==0:
                lw=1+math.log(mu)-mu
                row.update(status='exact endpoint',log_relative_weight=lw,relative_weight=math.exp(lw) if lw>-745 else None,display_negligible=lw<math.log(.001))
            elif q==1:
                row.update(status='exact endpoint',relative_weight=math.e*mu,SE=0.,display_negligible=False)
            elif bound is not None and q<=bound['q_aux']:
                row.update(status='estimated below display threshold at equal or higher q',relative_weight=None,upper_estimate=bound['upper_estimate'],q_aux=bound['q_aux'],display_negligible=True)
            elif q in HIGH or (mu>=1000 and q==.99):
                if (mu,q) in old:
                    z=old[mu,q]
                    row.update(status='retained history estimate',relative_weight=z['relative_weight'],SE=z['relative_weight_SE'],display_negligible=False)
                else:
                    e=estimate(halves,mu,EK,q)
                    row.update(status='new history estimate',relative_weight=math.e*mu*e['S'],SE=math.e*mu*e['S_SE'],ESS=e['raw_ESS'],samples=e['samples'],display_negligible=False)
                    if not (row['relative_weight']>0):
                        raise ValueError("Nonpositive weight")
            elif q==.1 and mu==10:
                # Exact no-origin and one-origin contributions plus the stored
                # first-origin importance sample for histories with K>1.
                a=hist['first10low'];k=a[:,0];ct=a[:,3];sw=a[:,4];sw2=a[:,5];n=ct.sum()
                v=np.where(k>1,q**k,0);m=(v@sw)/n
                se=np.sqrt(max(0,((v*v)@sw2-n*m*m)/(n-1)/n))
                P1=json.loads((PRIOR/'first_P1_reference.json').read_text(encoding="utf-8"))['224']['10']
                S=math.exp(-10)+q*P1+m
                row.update(status='retained first-origin importance sample with exact K<=1 contribution',relative_weight=math.e*mu*S,SE=math.e*mu*se,display_negligible=False)
            elif q==.1:
                e=estimate(halves,mu,EK,q)
                row.update(status='retained history estimate',relative_weight=math.e*mu*e['S'],SE=math.e*mu*e['S_SE'],display_negligible=False)
            else:
                z=orig[mu,q];W=math.exp(1+math.log(mu)+z['logS'])
                row.update(status='retained published estimate',relative_weight=W,SE=W*z.get('logS_SE',0),display_negligible=W<.001)
            out.append(row)
    result=dict(model='p=1, v=.5c, h(t)=((t-5)/(t0-5))^5 after 5 Gyr',
        normalization='W_relative = exp(1)*mu*E[q^K]; mu=1,q=0 has weight 1',
        mu_values=MUS,q_low=LOW,q_high=HIGH,negligible_threshold=.001,
        results=out,upper_estimates=bounds,mean_count_checks=checks,
        bound_note='Higher-q estimates plus five estimated MC standard errors; not a distribution-free coverage guarantee.')
    (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n', encoding="utf-8")
    for x in checks:print('CHECK',x)
    for x in bounds:print('BOUND',x)
    for x in out:
        if x['mu']>=1e8 and x['q'] in HIGH:print('NEW',x)
    return result
if __name__=='__main__':main()
