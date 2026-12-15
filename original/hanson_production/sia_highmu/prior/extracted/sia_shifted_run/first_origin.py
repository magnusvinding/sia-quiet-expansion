"""Importance sampling by conditioning on the first origin.

For first-origin coordinates (u,s), u is its candidate-birth CDF and s is
radial-volume fraction. Remove its future domain analytically. Thin the
remaining candidate process by theta, retaining its exact likelihood ratio.
This targets the small-K histories important at very small quiet fractions.
"""
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import logsumexp
from numpy.polynomial.legendre import leggauss

ROOT=Path(__file__).resolve().parent
cfg=json.loads((ROOT/'config.json').read_text(encoding="utf-8"))
with np.load(ROOT/'cosmology_grid.npz') as archive:
    d = {key: archive[key] for key in ('a', 'cdf', 'eta', 't')}
ok=np.r_[False,np.diff(d['cdf'])>0]
eta5=float(PchipInterpolator(d['t'],d['eta'])(5.0))
inv=PchipInterpolator(np.r_[0,d['cdf'][ok]],np.r_[eta5,d['eta'][ok]])
eta0=cfg['eta0_Gly'];kap=cfg['kappa_Gly3_Gyr']
ha=PchipInterpolator(d['eta'],(np.maximum(d['t']-5,0)/(cfg['t0_Gyr']-5))**5*d['a'])

def covered(u,s,v=.5,order=32):
    b=inv(u);r=(eta0-b)*np.cbrt(s)
    edges=np.sort(np.clip(np.stack([b,
        (eta0+v*b-r)/(1+v), (eta0+v*b+r)/(1+v),
        (eta0-v*b-r)/(1-v) if v<1 else np.full_like(b,eta0),
        np.full_like(b,eta0)]),b,eta0),axis=0)
    x,w=leggauss(order);ans=np.zeros_like(b)
    for lo,hi in zip(edges[:-1],edges[1:], strict=True):
        z=(lo+hi)[...,None]/2+(hi-lo)[...,None]/2*x
        R=eta0-z;L=v*(z-b[...,None]);rr=r[...,None]
        full=4*np.pi/3*np.minimum(R,L)**3
        part=np.pi*(R+L-rr)**2*(rr**2+2*rr*(R+L)-3*(R-L)**2)/(12*np.maximum(rr,1e-300))
        inter=np.where(rr>=R+L,0,np.where(rr<=np.abs(R-L),full,part))
        ans+=(hi-lo)/2*np.sum(w*ha(z)*np.maximum(0,inter),axis=-1)
    return ans/kap

def prepare(mu=100.,theta=.05,smin=0.,v=.5):
    # The covered volume uses the whole forward ball. An excluded inner
    # cone with radius fraction below v can intersect that ball.
    if not (0 <= v <= 1 and 0 <= smin < 1 and (smin == 0 or smin >= v**3)):
        raise ValueError("Require 0 <= v <= 1 and smin = 0 or v^3 <= smin < 1")
    # Piecewise-constant proposal; exact within-cell likelihood correction.
    ue=np.unique(np.r_[0,np.geomspace(1e-18,1,241),np.linspace(0,1,101)])
    se=np.unique(np.r_[smin,smin+(1-smin)*np.geomspace(1e-10,1,101),np.linspace(smin,1,81)])
    uc=(ue[1:]+ue[:-1])/2;sc=(se[1:]+se[:-1])/2
    U,S=np.meshgrid(uc,sc,indexing='ij');U=U.ravel();S=S.ravel()
    cov=np.empty(len(U))
    for i in range(0,len(U),1500):cov[i:i+1500]=covered(U[i:i+1500],S[i:i+1500],v)
    M=mu*np.maximum(0,(1-smin)*(1-U)-cov)
    area=(np.diff(ue)[:,None]*np.diff(se)[None,:]).ravel()
    logs=np.log(mu*area)-mu*(1-smin)*U-(1-theta)*M
    probs=np.exp(logs-logsumexp(logs))
    name=f'first_mu{mu:g}_s{smin:g}_theta{theta:g}_v{v:g}'
    np.savetxt(ROOT/(name+'.cells'),np.c_[np.repeat(ue[:-1],len(sc)),np.repeat(ue[1:],len(sc)),
        np.tile(se[:-1],len(uc)),np.tile(se[1:],len(uc)),probs],fmt='%.17g')
    print(name,'proposal_mass',np.exp(logsumexp(logs)),'first u mean',probs@U,'s mean',probs@S,flush=True)
    return name

def references():
    out={};p1={}
    for n in [160,224]:
        x,w=leggauss(n);u=np.exp(-25*(x+1));s=np.exp(-20*(x+1))
        U,S=np.meshgrid(u,s,indexing='ij');cov=np.empty(U.size)
        for i in range(0,U.size,1000):
            cov[i:i+1000]=covered(U.ravel()[i:i+1000],S.ravel()[i:i+1000],order=48)
        cov=cov.reshape(U.shape)
        area=25*w[:,None]*20*w[None,:]*u[:,None]*s[None,:]
        out[str(n)]={};p1[str(n)]={}
        for mu in [10.,100.]:
            p1[str(n)][f'{mu:g}']=float(np.sum(area*mu*np.exp(-mu*(1-cov))))
            for q in [.001,.01,.05,.5]:
                integ=mu*np.exp(-mu*U-(1-q)*mu*(1-U-cov))
                out[str(n)][f'{mu:g},{q:g}']=float(np.exp(-mu)+q*np.sum(area*integ))
    (ROOT/'first_origin_bounds.json').write_text(json.dumps(out,indent=2)+'\n', encoding="utf-8")
    (ROOT/'first_P1_reference.json').write_text(json.dumps(p1,indent=2)+'\n', encoding="utf-8")

if __name__=='__main__':
    u=np.unique(np.r_[0,np.geomspace(1e-26,1e-5,20001),(1-np.cos(np.linspace(0,np.pi,200001)))/2])
    ei=inv(u);ei[0]=eta5;ei[-1]=eta0
    np.savetxt(ROOT/'first_birth_cdf.tsv',np.c_[u,ei],fmt='%.17g')
    eg=np.linspace(0,eta0,200001)
    np.savetxt(ROOT/'first_ha.tsv',np.c_[eg,ha(eg)],fmt='%.17g')
    x,w=leggauss(32);np.savetxt(ROOT/'first_quadrature.tsv',np.c_[x,w],fmt='%.17g')
    for mu in [10.,100.]:
        for smin in [0.,.125]:prepare(mu,smin=smin)
    prepare(3.,theta=.05,v=0.)
    prepare(100.,theta=.5)
    prepare(100.,theta=.5,smin=.125)
    prepare(100.,theta=.3)
    references()
