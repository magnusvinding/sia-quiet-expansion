"""Olson (2015) appearance shape and the past light-cone integrals."""
import numpy as np
from scipy.integrate import cumulative_simpson, simpson
from scipy.interpolate import PchipInterpolator

H0 = 67.4 * (365.25*86400*1e9) / 3.0856775814913673e19
OM, OR, V = 0.315, 9.2e-5, 0.5
OL = 1-OM-OR
k = np.log(10.0)
d = k / (13.75-3.0)
def stellar_mass(s):
    t = np.maximum(np.asarray(s,dtype=float),0.)
    x = k*np.minimum(t,3.)
    # Integral of u*10^(u-3)/3. The series avoids cancellation near zero.
    phi = x + (x-1)*np.expm1(x)
    low = x < 0.025
    y = np.where(low,x,0)
    phi = np.where(low, y*y*(1/2+y*(1/3+y*(1/8+y*(1/30+y*(1/144+y*(1/840+y/5760)))))), phi)
    return phi/(3000*k*k) - np.expm1(-d*np.maximum(t-3,0))/d
def raw_shape(t):
    return .5*(stellar_mass(np.asarray(t)-4.5)**2-stellar_mass(np.asarray(t)-6.)**2)
def cumulative(y,x):
    return cumulative_simpson(y,x=x,initial=0)
def load_rate(n=65537):
    # Independent variable a in Friedmann integrals, a(t0)=1.
    a_grid = np.linspace(0,1,n)
    den = H0*np.sqrt(OR+OM*a_grid+OL*a_grid**4)
    time = cumulative(a_grid/den,a_grid)
    t0 = time[-1]
    # Only conformal-time differences after the appearance onset are needed.
    eta = cumulative(1/den,a_grid)
    t = np.linspace(4.5,t0,n)
    a = PchipInterpolator(time, a_grid)(t)
    u = PchipInterpolator(time,eta)(t)
    u -= u[0]
    R = u[-1]-u
    h = raw_shape(t) / raw_shape(t0)
    measure = h*(4*np.pi/3)*R**3
    cdf = cumulative(measure,t)
    S = cdf[-1]
    cdf /= S
    # cumulative cone exposure for a would-be launch at t, at unit mu.
    z = cumulative(h*a,u)
    z = cumulative(z,u)
    z = cumulative(z,u)
    z = cumulative(z,u)
    tau = 8*np.pi*V**3*z/S
    return t,a,u,h,R,measure,cdf,S,tau
if __name__ == '__main__':
    t,a,u,h,R,measure,cdf,S,tau=load_rate()
    print(f't0={t[-1]:.10f}  peak t={t[np.argmax(h)]:.8f}  peak h={h.max():.10f}  S={S:.10f}  tau0={tau[-1]:.11f}  Rmax={R[0]:.10f}')
    print('mu, mean K, time@tau=30, potential proposals before tau=30:')
    for lg in range(-1,11):
        mu=10.**lg
        cut=np.interp(30/mu,tau,t)
        K=mu*simpson(measure*np.exp(-mu*tau),x=t)/S
        cand=mu*np.interp(cut,t,cdf)
        print(f'{mu:.1g}  {K:.10g}   {cut:.7f}  {cand:.7g}')
