"""Retained simulation likelihoods and analytic per-history q integrals."""
from pathlib import Path
import json,math
import numpy as np
from scipy.interpolate import PchipInterpolator
from numpy.polynomial.legendre import leggauss
ROOT=Path(__file__).resolve().parents[1]
META=json.loads((ROOT/'history_metadata.json').read_text())
HIST=np.load(ROOT/'launch_histograms.npz')
MEAN=np.load(ROOT/'mean_count_grid.npz')
EK_INTERP=PchipInterpolator(MEAN['log10_mu'],np.log(MEAN['expected_K']))
Y=np.array([r['log10_mu'] for r in META])
Q_EDGES=np.array([0.,.1,.5,.9,.99,.999,.9999,.99999,.999999,.9999999,1.])
MU_EDGES=10.**np.arange(-1.,11.)
LN10=np.log(10.)
BINS=list(zip(Q_EDGES[:-1],Q_EDGES[1:]))
FUNCTIONS=BINS+[(0.,1.),(.9,1.)]


def expected_K(y):return np.exp(EK_INTERP(y))

def log_g(k,a,b):
    n=np.asarray(k,dtype=float)+1.
    if a==0.:
        return n*np.log(b)-np.log(n) if b<1. else -np.log(n)
    lb=np.log(b)
    return n*lb+np.log(-np.expm1(n*np.log(a/b)))-np.log(n)

def g(k,a,b):return np.exp(log_g(k,a,b))

def dg(k,a,b):
    n=np.asarray(k,dtype=float)+1.
    if a==0. and b==1.:return -1/n**2
    tb=np.exp(n*np.log(b))*np.log(b) if b<1. else np.zeros_like(n)
    ta=np.exp(n*np.log(a))*np.log(a) if a>0. else np.zeros_like(n)
    return (tb-ta-g(k,a,b))/n

def node_data():
    rows=[]
    for row in META:
        y=row['log10_mu'];mu=row['mu'];ek=row['expected_K']
        h=np.concatenate([HIST[f'y{y:.3f}_half{i}'] for i in [0,1]])
        h=h[h[:,0]>0]
        k,n=h[:,0].astype(float),h[:,2].astype(float)
        plus=-np.expm1(-mu);m=ek/plus
        base=np.array([g(m,a,b) for a,b in FUNCTIONS])
        # Convexity makes each residual nonnegative.  Subtracting the known
        # mean K control removes the leading Monte Carlo fluctuation.
        derivatives=np.array([dg(m,a,b) for a,b in FUNCTIONS])
        vals=np.column_stack([g(k,a,b) for a,b in FUNCTIONS])
        residual=vals-base[None,:]-(k[:,None]-m)*derivatives[None,:]
        residual=np.maximum(residual,0.)
        conditional=base+(n[:,None]*residual).sum(axis=0)/n.sum()
        se=plus*np.sqrt(np.sum(n[:,None]*(residual-n@residual/n.sum())**2,axis=0)/max(n.sum()-1,1)/n.sum())
        ratio=np.divide(conditional,base,out=np.ones_like(base),where=base>1e-250)
        total=np.exp(-mu)*np.array([b-a for a,b in FUNCTIONS])+plus*conditional
        np.testing.assert_allclose(total[:10].sum(),total[10],rtol=2e-12,atol=1e-15)
        rows.append(dict(log10_mu=y,mu=mu,mean_K=ek,K=k,n=n,m=m,
                         ratio=ratio,conditional_base=base,residual=residual,
                         integrated_q_kernel=total,se=se))
    return rows

ROWS=node_data()
RATIO=np.array([r["ratio"] for r in ROWS])

class Integrands:
    def __init__(self,mask):
        self.curves=[]
        for j in range(len(FUNCTIONS)):
            good=mask & np.array([r['conditional_base'][j]>1e-250 for r in ROWS])
            self.curves.append(PchipInterpolator(Y[good],np.log(RATIO[good,j]),extrapolate=True))
    def __call__(self,y):
        yy=np.atleast_1d(y);mu=10.**yy;p0=np.exp(-mu);plus=-np.expm1(-mu)
        m=expected_K(yy)/plus
        logcorr=np.column_stack([np.clip(c(yy),0,300) for c in self.curves])
        base=np.column_stack([log_g(m,a,b) for a,b in FUNCTIONS])
        cond=np.exp(np.clip(base+logcorr,-745,700))
        cond[base+logcorr < -745]=0.
        return p0[:,None]*np.array([b-a for a,b in FUNCTIONS])[None,:]+plus[:,None]*cond

def quad_grid(order=16):
    # Split at every simulation node and every displayed mu-bin edge.
    knots=np.unique(np.r_[Y,np.arange(-1,11)])
    x,w=leggauss(order)
    ys=np.concatenate([a+(b-a)*(x+1)/2 for a,b in zip(knots[:-1],knots[1:])])
    ws=np.concatenate([(b-a)*w/2 for a,b in zip(knots[:-1],knots[1:])])
    return ys,ws

FULL=np.ones(len(Y),dtype=bool)
QUARTER=np.isclose(Y*4,np.round(Y*4),atol=1e-8)
HALF=np.isclose(Y*2,np.round(Y*2),atol=1e-8)
