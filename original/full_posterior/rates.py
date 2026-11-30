"""Fixed median Cook shape and light-cone geometry, with times in Gyr."""
from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import PchipInterpolator
from scipy.special import expit, roots_legendre

H0 = 67.4 * (365.25 * 86400 * 1e9) / 3.0856775814913673e19
OM, OR, V = .315, 9.2e-5, .5
OL = 1 - OM - OR
START, L, H = 5.0, 15.36995679983271, 1e10
D, U, C = np.sqrt(.1*4.5), np.sqrt(.99*1e-10), .99
T_SIGMOID = 13.787


def raw_cook(t, order=40, *, gradual=True):
    """Evolution begins at the later of planet birth and 5 Gyr in the gradual run."""
    t = np.asarray(t, dtype=float)
    x, w = roots_legendre(order)
    y, w = (x+1)/2, w/2
    upper = np.sqrt(np.minimum(np.maximum(t, 0.), L))[..., None]
    elapsed = np.maximum(0., t-(START if gradual else 0.))[..., None]
    split = np.minimum(np.sqrt(elapsed), upper)
    lam = 1/D - 1/H
    total = np.zeros_like(t)
    # Separate younger planets from those already present at the onset.
    # Integrating in sqrt(planetary age) also removes the lifetime endpoint cusp.
    for lo, hi in ((0., split), (split, upper)):
        root = lo + (hi-lo)*y
        age = root**2
        birth = np.maximum(0., t[..., None]-age)
        evo = np.minimum(age, elapsed)
        z = lam*evo
        lag = (z+np.expm1(-z))/lam
        small = z < .001
        zs = z[small]
        lag[small] = zs**2/lam * (.5 + zs*(-1/6 + zs*(1/24-zs/120)))
        kernel = np.exp(-evo/H)*lag
        integrand = birth**3*np.exp(-birth/4)*kernel*(1-root/np.sqrt(L))
        total += np.sum((hi-lo)*2*root*w*integrand, axis=-1)
    B = np.log(C/U - 1)
    A = np.log(1/C - 1)
    habit = np.minimum(1, expit((B-A)*t/T_SIGMOID-B)/C)
    return habit*total


def cumulative(y,x):
    return cumulative_simpson(y, x=x, initial=0)


@lru_cache(maxsize=4)
def load_rate(n=65537, *, gradual=True):
    ag = np.linspace(0,1,n)
    denom = H0*np.sqrt(OR+OM*ag+OL*ag**4)
    age = cumulative(ag/denom,ag)
    eta = cumulative(1/denom,ag)
    t = np.linspace(START,age[-1],n)
    a = PchipInterpolator(age,ag)(t)
    u = PchipInterpolator(age,eta)(t)
    u -= u[0]
    R = u[-1]-u
    # The evolutionary waiting-time density vanishes continuously at the onset.
    h = np.concatenate([raw_cook(chunk, gradual=gradual) for chunk in np.array_split(t,16)])/raw_cook(age[-1], gradual=gradual)
    measure = h*(4*np.pi/3)*R**3
    F = cumulative(measure,t)
    S = F[-1]
    F = F/S
    z = h*a
    for _ in range(4):
        z = cumulative(z,u)
    tau = 8*np.pi*V**3*z/S
    return t,a,u,h,R,measure,F,S,tau
