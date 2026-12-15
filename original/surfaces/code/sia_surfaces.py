"""Prepare the three saved SIA weight surfaces on a common display grid."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'sources'
EPS = 1e-7
LN10 = np.log(10)
TICK_R = np.r_[1., 10.**(-np.arange(1,7)), 0.]
Q_LABELS = ['0%', '90%', '99%', '99.9%', '99.99%', '99.999%', '99.9999%', '100%']
TITLES = ['Hanson et al.', 'Olson', 'Cook']
ZMAX = np.log1p(np.e * 1e10) / LN10

def x_from_r(r):
    return np.log10((1+EPS)/(np.asarray(r)+EPS))

def r_from_x(x):
    return np.maximum((1+EPS)*10.**(-np.asarray(x)) - EPS, 0.)

TICK_X = x_from_r(TICK_R)
XMAX = float(TICK_X[-1])

def archived_surfaces():
    surfaces = []
    for archive, path in [
        ('sia_quiet_0_to_100_source.zip','sia_quiet_0_to_100_source/continuous_work/continuous_weights.npz'),
        ('Olson-Ord-SIA-surface-source.zip','continuous_work/continuous_weights.npz')
    ]:
        with ZipFile(DATA/archive) as zf, np.load(BytesIO(zf.read(path))) as data:
            # The ZIPs retain the raw historical estimates. Apply the Poisson
            # bound before interpolation so unresolved cells cannot distort slopes.
            log_t = np.minimum(data["logT"], np.log(data["mu"][:, None]))
            surfaces.append((data["mu"], data["residual"], log_t))
    with ZipFile(DATA/'Cook-gradual-replication.zip') as zf:
        with np.load(BytesIO(zf.read('results/relative_weight_surface.npz'))) as data:
            mu, q, log_w = (data[k] for k in ('mu','q','log_relative_SIA_weight'))
        with zf.open('results/launch_simulation_checks.csv') as table:
            means = pd.read_csv(table)
        if not (np.allclose(mu,means.mu)):
            raise ValueError("Surface abundance coordinates disagree")
        att = (1+np.log(mu[:,None])) - log_w
        res = 1-q
        # Two numerical representations of 10% map to the same residual.
        keep = np.r_[True,np.diff(x_from_r(res))>1e-13]
        res, att = res[keep], att[:,keep]
        log_t = np.column_stack([np.log(att[:,:-1]/res[:-1]),
                                 np.log(means.mean_K_exact.to_numpy())])
        surfaces.append((mu,res,np.minimum(log_t, np.log(mu[:, None]))))
    return surfaces

def common_grid(surfaces,nx,ny):
    x = np.unique(np.r_[np.linspace(0,XMAX,nx),TICK_X])
    yn = np.unique(np.concatenate([np.log10(s[0]) for s in surfaces]))
    y = np.unique(np.r_[np.linspace(-1,10,ny),yn])
    panels = [height(surface,x,y) for surface in surfaces]
    return x,y,panels

def height(surface,x,y):
    mu,r,log_t=surface
    # The original plot interpolates log(-log(P(empty))/(1-q)) over log(mu).
    t_curve = PchipInterpolator(np.log10(mu),log_t,axis=0)(y)
    t = np.exp(PchipInterpolator(x_from_r(r),t_curve,axis=1)(x))
    res = r_from_x(x)
    local_mu = 10.**y
    attenuation = np.minimum(t,local_mu[:,None])*res
    attenuation[:,x==0]=local_mu[:,None]
    attenuation[:,x==XMAX]=0.
    log_w = 1+LN10*y[:,None]-attenuation
    return np.logaddexp(0,log_w)/LN10
