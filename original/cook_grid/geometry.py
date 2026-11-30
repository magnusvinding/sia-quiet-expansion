"""Single-launch probabilities, conservative coverage bounds and demographic integrals."""
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_simpson, simpson
from scipy.interpolate import PchipInterpolator
from scipy.special import roots_legendre, logsumexp
from rates import load_rate, START, V

CONE = 4*np.pi/3
CENTRE = V**3


def overlap(r, s, d):
    """Intersection volume of two balls, divided by 4pi/3."""
    safe = np.maximum(d,1e-99)
    partial = (r+s-d)**2 * (d**2+2*d*(r+s)-3*(r-s)**2)/(16*safe)
    return np.where(d>=r+s,0.,np.where(d<=np.abs(r-s),np.minimum(r,s)**3,np.maximum(partial,0.)))


def single_source(order):
    t,a,u,h,R,m,F,S,tau=load_rate()
    radius=PchipInterpolator(t,R); shape=PchipInterpolator(t,h)
    x,w=roots_legendre(order); x=(x+1)/2; w=w/2
    birth=START+(t[-1]-START)*x
    by_weight=(t[-1]-START)*w*shape(birth)*CONE*radius(birth)**3/S
    radial=np.r_[x*V, V+(1-V)*x]
    radial_weight=3*radial**2*np.r_[w*V,w*(1-V)]
    weights=by_weight[:,None]*radial_weight
    vols=[]
    for b in birth:
        future=b+(t[-1]-b)*x
        rf=radius(future)
        inside=overlap(rf, V*np.maximum(0,radius(b)-rf),radial[:,None]*radius(b))
        vols.append(inside @ ((t[-1]-b)*w*shape(future)*CONE/S))
    B=np.array(vols)
    # With N candidates, a specified point is the unique actual origin if
    # the remaining N-1 candidates all lie in its forward expansion cone.
    out=np.zeros((209,2))
    for n in range(1,len(out)):
        total=n*weights*B**(n-1)
        out[n]=total[:,order:].sum(),total[:,:order].sum()
    return out


def enclosed(nt=224,nr=160,nb=448):
    ne=nb*140
    t,_,u,h,R,_,_,S,_=load_rate(ne+1)
    dt=(t[-1]-START)/ne
    # e^(t/4) h(t) is nondecreasing: at fixed planetary age the
    # time-dependent factors are the nondecreasing sigmoid, (t-age)^3 and
    # the waiting-time kernel at min(age,t-START), increasing over this interval.
    # This gives one-sided rate sums even without assuming monotone h itself.
    eps=1e-7
    low=h[:-1]*np.exp(-dt/4)*(1-eps)
    high=h[1:]*np.exp(dt/4)*(1+eps)
    Rlo=np.maximum(0,R-eps);Rhi=R+eps
    masslo=low*Rlo[1:]**3*dt; masshi=high*Rhi[:-1]**3*dt
    normlo=masslo.sum()*(1-eps); normhi=masshi.sum()*(1+eps)
    def group(y,n):return y.reshape(n,-1).sum(axis=1)
    src_lo=group(masslo,nt)/normhi; src_hi=group(masshi,nt)/normlo
    tg_lo=group(low*dt,nb)/normhi;tg_hi=group(high*dt,nb)/normlo
    zl=Rlo[::ne//nt];zh=Rhi[::ne//nt];tl=Rlo[::ne//nb];th=Rhi[::ne//nb]
    y=np.linspace(0,1,nr+1);half=nr//2
    wlo=src_lo[:,None]*np.diff(y**3)*(1-eps)
    whi=src_hi[:,None]*np.diff(y**3)*(1+eps)
    lo=[];inner=[];hi=[]
    for i in range(nt):
        dl=zl[i+1]*y[:-1,None]; dh=zh[i]*y[1:half+1,None]
        sl=V*np.maximum(0,zl[i+1]-th[:-1]);sh=V*np.maximum(0,zh[i]-tl[1:])
        lo.append(overlap(tl[1:],sl,dh)@tg_lo)
        inner.append(overlap(V*tl[1:],sl,dh)@tg_lo)
        hi.append(overlap(th[:-1],sh,dl)@tg_hi)
    return dict(win=wlo[:,:half],wout=whi[:,half:], lo=np.maximum(0,np.array(lo)-eps),
                inner=np.maximum(0,np.array(inner)-eps),outside=np.array(hi)[:,half:]+eps)


def quiet_lower(mu, q, data):
    """Lower bound on P(inside|empty); include one inside source and all outside possibilities."""
    if q==0: return 0.
    if q==1: return -np.expm1(-CENTRE*mu)
    lam=mu*q; beta=mu*(1-q)
    if lam*CENTRE>40: return -np.expm1(-lam*CENTRE)
    # The inner-only bound is monotone with beta; capping here conservatively
    # avoids overflow and gives more than sufficient precision.
    b=min(beta,8000.)
    mi=logsumexp(b*data['inner'],b=data['win'])
    start=lam*CENTRE+np.log(-np.expm1(-lam*CENTRE))-np.log(CENTRE)
    best=max(lam*CENTRE, np.logaddexp(0.,start+mi))
    if beta<500:
        mi=logsumexp(beta*data['lo'],b=data['win'])
        outside_gain=np.sum(data['wout']*np.expm1(beta*data['outside']))
        best=max(best,np.logaddexp(0.,start+mi-lam*outside_gain))
    return -np.expm1(-best)


def slab_log_bound(mu,q):
    """Upper bound on log empty probability from early time slices."""
    t,_,u,h,R,m,F,S,_=load_rate()
    dt=np.diff(t)
    # A single quiet germ's future-cone mass in the slice, as a fraction
    # of the full light-cone intensity, is at most Bmax(T).
    high=h[1:]*np.exp(dt/4)*(1+1e-7)
    Bmax=np.r_[0,np.cumsum(CONE*(V*(u[1:]+1e-7))**3*high*dt/S)]*(1+1e-7)
    Fmin=np.r_[0,np.cumsum(CONE*R[1:]**3*h[:-1]*np.exp(-dt/4)*dt/S)]*(1-1e-7)
    beta=mu*(1-q);lam=mu*q
    if q==0:return -mu
    if q==1:return 0.
    keep=beta*Bmax < np.log1p(beta/lam)
    logs=Fmin[keep]*(-beta+lam*np.expm1(beta*Bmax[keep]))
    return min(0.,float(min(logs)))


def prepare_slices():
    t,_,u,h,R,_,_,S,_=load_rate()
    ix=np.arange(0,len(t),128)
    eta=u[ix]
    dt=np.diff(t[ix])
    upper=h[ix[1:]]*np.exp(dt/4)*(1+2e-7)
    lower=h[ix[:-1]]*np.exp(-dt/4)*(1-2e-7)
    hi=CONE*(R[ix[:-1]]+1e-7)**3*upper*dt/S
    lo=np.r_[0,np.cumsum(CONE*np.maximum(0,R[ix[1:]]-1e-7)**3*lower*dt/S)]
    # B[i,j] bounds the fraction a source in interval i can cover through interval j.
    span=np.maximum(0.,eta[1:][None,:]-eta[:-1,None]+2e-7)
    B=np.cumsum(CONE*V**3*span**3*upper[None,:]*dt[None,:]/S,axis=1)
    return hi,lo[1:],B


def fine_slab_bound(mu,q,slices):
    if q==0:return -mu
    if q==1:return 0.
    lam=mu*q; beta=mu*(1-q)
    hi,lo,B=slices
    use=beta*B[0] < 70
    val=-beta*lo[use]+lam*(hi@np.expm1(beta*B[:,use]))
    if not len(val):return slab_log_bound(mu,q)
    return min(0.,float(min(val)),slab_log_bound(mu,q))


if __name__=='__main__':
    out=Path('results')
    exact=single_source(160); check=single_source(100)
    np.savez_compressed(out/'one_source.npz',mass=exact,check=check)
    enc=enclosed()
    np.savez_compressed(out/'coverage_enclosures.npz',**enc)
    for mu in [10,100,177.82794,1000,1e6,1e10]:
        print(mu,'Pinside lower bounds:',[round(float(quiet_lower(mu,q,enc)),7)
              for q in (.0001,.01,.1,.5,.9,.99)])
        print('log W upper:',[round(1+np.log(mu)+slab_log_bound(mu,q),2)
              for q in (.1,.5,.9,.99,.999,.9999)])
