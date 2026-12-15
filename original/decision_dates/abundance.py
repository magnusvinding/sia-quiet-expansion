"""Integrate the shared underlying abundance priors at an arbitrary observer date."""
from functools import lru_cache
import math
import numpy as np
from scipy.special import ndtr, roots_legendre, gammainc, gammaincinv
from scipy.integrate import quad

def normal_primitive(x):
    return x*ndtr(x) + np.exp(-x*x/2)/np.sqrt(2*np.pi)

SOFT_NORM = normal_primitive(8.) - normal_primitive(-3.)

def prior_tail(y):
    """P(log10 original mu0 >= y) for both emergence priors."""
    z = np.clip(y, -1., 10.)
    return np.stack(((10.-z)/11., (normal_primitive(7.-z)-normal_primitive(-3.))/SOFT_NORM),axis=-1)

def exact_empty_weight(ratio):
    """Independent q=0 integral after changing variable from p to intensity."""
    def f(y, is_soft):
        density = ndtr(7.-y)/SOFT_NORM if is_soft else 1./11.
        return density*(-np.expm1(-ratio * 10.**y))
    return np.array([quad(f,-1.,10.,args=(soft,),epsabs=2.e-14,epsrel=5.e-13)[0] for soft in (False,True)])

def count_grid(ratio, discrete_limit=8192, log_step=.1):
    """Exact count sum, then a smooth large-n continuation with midpoint cell edges."""
    cutoff=ratio*1.e10
    upper=math.ceil(cutoff+16.*math.sqrt(cutoff+1.)+60.)
    count=np.arange(min(discrete_limit,upper)+1,dtype=float)
    cell=np.ones_like(count)
    if upper<=discrete_limit:
        return count,cell
    lo,hi=np.log(discrete_limit+.5),np.log(upper+.5)
    edges=np.linspace(lo,hi,max(2,math.ceil((hi-lo)/log_step)+1))
    cut_nodes=cutoff+math.sqrt(cutoff)*np.array([-16,-8,-4,-2,0,2,4,8,16])
    extra=np.log(cut_nodes[(cut_nodes>discrete_limit+.5)&(cut_nodes<upper+.5)])
    edges=np.unique(np.r_[edges,extra])
    nodes,weights=roots_legendre(10)
    width=np.diff(edges)[:,None]
    n=np.exp(edges[:-1,None]+.5*width*(1+nodes))
    dn=.5*width*weights*n
    return np.r_[count,n.ravel()],np.r_[cell,dn.ravel()]

@lru_cache(maxsize=32)
def weights_for_ratio(ratio, discrete_limit=8192, order=16):
    """n and cell-integrated weights including SIA, uniform p, and 1/(n+1)."""
    n,cell=count_grid(ratio,discrete_limit)
    # Integral Poisson(n|mu) prior_tail(log10(mu/ratio)) dmu.
    # A Gamma(n+1,1) quantile turns this into an integral over [0,1].
    # Split at both prior endpoints to resolve the truncation even for tiny past cones.
    lo=gammainc(n+1,ratio*.1); hi=gammainc(n+1,ratio*1.e10)
    result=np.repeat(lo[:,None],2,axis=1)
    abscissa,weight=roots_legendre(order)
    edge=np.array([0.,1e-8,1e-5,.001,.025,.2,.5,.8,.975,.999,1.-1e-5,1.-1e-8,1.])
    nodes=(edge[:-1,None]+(abscissa+1)*np.diff(edge)[:,None]/2).ravel()
    weights=(weight*np.diff(edge)[:,None]/2).ravel()
    indices=np.flatnonzero(hi>lo)
    for block in np.array_split(indices,max(1,int(np.ceil(len(indices)/192)))):
        span=(hi[block]-lo[block])[:,None]
        u=np.clip(lo[block,None]+span*nodes,1e-300,np.nextafter(1.,0.))
        g=gammaincinv(n[block,None]+1,u)
        sf=prior_tail(np.log10(g/ratio))
        result[block] += span*np.einsum("ijk,j->ik",sf,weights)
    if not (np.max(np.abs(result[0]-exact_empty_weight(ratio)))<1.e-8):
        raise ValueError("Numerical and exact empty-sky weights disagree")
    result[0] = exact_empty_weight(ratio)
    return n,result*(cell/(n+1))[:,None]

