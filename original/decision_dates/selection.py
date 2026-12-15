"""Integrate both observer selections over the original uniform p and present-cone abundance priors."""
from functools import lru_cache
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, gammainc, gammaincinv, roots_legendre
from abundance import count_grid, prior_tail, exact_empty_weight, SOFT_NORM

LN10 = np.log(10.)

def expander_tail(x):
    """E[(z/M) 1{M>=z}], z=10^x and M is the present-cone abundance."""
    x = np.asarray(x)
    left = np.clip(x, -1., 10.)
    x = np.minimum(x, 10.)
    lower = 10.**(x-left)
    upper = 10.**(x-10.)
    broad = (lower-upper)/(11.*LN10)
    gaussian = np.exp(LN10*(x-7.) + LN10**2/2.)
    gaussian *= ndtr(7.-LN10-left) - ndtr(-3.-LN10)
    soft = (lower*ndtr(7.-left) - upper*ndtr(-3.) - gaussian)/(LN10*SOFT_NORM)
    return np.maximum(np.stack((broad, soft), axis=-1), 0.)

def expander_empty_weight(ratio):
    def integrate(x, soft):
        lam = ratio*10.**x
        density = ndtr(7.-x)/SOFT_NORM if soft else 1./11.
        return density*gammainc(2.,lam)/lam
    return np.array([quad(integrate,-1.,10.,args=(soft,),epsabs=1.e-14,epsrel=5.e-13)[0]
                     for soft in (False,True)])

@lru_cache(maxsize=48)
def all_weights(ratio, discrete_limit=8192, order=16):
    """Count nodes and integration weights on (count, abundance prior, observer selection)."""
    n,cell = count_grid(ratio,discrete_limit)
    low = ratio*.1
    lo = gammainc(n+1.,low)
    hi = gammainc(n+1.,ratio*1.e10)
    result = np.zeros((len(n),2,2))
    result[:,:,0] = lo[:,None]
    lower_moment = (n+1.)/low*gammainc(n+2.,low)
    result[:,:,1] = lower_moment[:,None]*expander_tail(-1.)
    gx,gw = roots_legendre(order)
    edge = np.array([0.,1e-8,1e-5,.001,.025,.2,.5,.8,.975,.999,1.-1e-5,1.-1e-8,1.])
    nodes = (edge[:-1,None]+(gx+1)*np.diff(edge)[:,None]/2).ravel()
    weights = (gw*np.diff(edge)[:,None]/2).ravel()
    indices = np.flatnonzero(hi>lo)
    for block in np.array_split(indices,max(1,int(np.ceil(len(indices)/192)))):
        span = (hi[block]-lo[block])[:,None]
        u = np.clip(lo[block,None]+span*nodes,1e-300,np.nextafter(1.,0.))
        g = gammaincinv(n[block,None]+1.,u)
        x = np.log10(g/ratio)
        for selection, values in enumerate((prior_tail(x),expander_tail(x))):
            result[block,:,selection] += span*np.einsum("ijk,j->ik",values,weights)
    direct = np.column_stack((exact_empty_weight(ratio),expander_empty_weight(ratio)))
    if not (np.max(np.abs(result[0]-direct)) < 1.e-8):
        raise ValueError("Selection integral differs from direct integration")
    result[0] = direct
    if not ((result >= -1.e-14).all() and (result[:,:,1] <= result[:,:,0]+1.e-12).all()):
        raise ValueError("Selection components are negative or inconsistent")
    return n,result*(cell/(n+1.))[:,None,None]
