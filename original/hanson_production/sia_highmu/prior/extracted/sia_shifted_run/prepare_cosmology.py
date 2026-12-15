"""Prepare the cosmology and inverse candidate-birth CDF for run 1.

Units are Gyr and Gly (c=1). This uses rounded Planck-2018 parameters
and a flat matter+radiation+Lambda Friedmann model. Today's age is derived
from a=1, rather than setting an inconsistent age independently.
"""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import quad, cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parent
H0_KMS_MPC = 67.4
OM = 0.315
OR = 9.2e-5
OL = 1.0 - OM - OR
H0 = H0_KMS_MPC * (365.25 * 86400.0 * 1e9) / 3.0856775814913673e19

def dt_da(a):
    return a / (H0 * np.sqrt(OR + OM*a + OL*a**4))

def deta_da(a):
    return 1 / (H0 * np.sqrt(OR + OM*a + OL*a**4))

def build(points=200001):
    # Uniform a grid avoids the t=0 integrable singularity in conformal time.
    a = np.linspace(0, 1, points)
    t = cumulative_trapezoid(dt_da(a), a, initial=0)
    eta = cumulative_trapezoid(deta_da(a), a, initial=0)
    t0 = quad(dt_da, 0, 1, epsabs=1e-11, epsrel=1e-11)[0]
    eta0 = quad(deta_da, 0, 1, epsabs=1e-10, epsrel=1e-11)[0]
    # Correct tiny common endpoint integration error, then interpolate.
    t *= t0/t[-1]
    eta *= eta0/eta[-1]
    chi = eta0-eta
    density_a = (np.maximum(t-5,0)/(t0-5))**5 * (4*np.pi/3)*chi**3 * dt_da(a)
    cdf = cumulative_trapezoid(density_a, a, initial=0)
    kappa = float(cdf[-1])
    cdf /= kappa
    unique = np.r_[False, np.diff(cdf)>0]
    inv = PchipInterpolator(np.r_[0,cdf[unique]], np.r_[float(PchipInterpolator(t,eta)(5.0)),eta[unique]])
    # The C++ routine samples birth-CDF quantiles. Dense interpolation with
    # extra endpoint resolution is cheap and reproducible.
    z = np.linspace(0, 1, 200001)
    u = (1-np.cos(np.pi*z))/2
    out_eta = inv(u)
    out_eta[0] = float(PchipInterpolator(t,eta)(5.0))
    out_eta[-1] = eta0
    np.savetxt(ROOT/'birth_cdf.tsv', np.c_[u,out_eta], fmt='%.17g')
    cfg = {
        'H0_km_s_Mpc':H0_KMS_MPC,'H0_Gyr_inverse':H0,
        'Omega_m':OM,'Omega_r':OR,'Omega_Lambda':OL,
        't0_Gyr':t0,'eta0_Gly':eta0,'kappa_Gly3_Gyr':kappa,
        'onset_Gyr':5.0,'n':6,'rate_power':5,'p':1.0,'v_fraction_c':0.5,
        'mu_values':[0.1,1.0,10.0,100.0,1000.0,10000.0],
        'q_values':[0.0,0.01,0.05,0.5,0.9,0.99,0.999,0.9999,1.0],
        'A_values_Gly_minus3_Gyr_minus1':[m/kappa for m in [.1,1,10,100,1000,10000]],
        'cosmology_grid_points':points,
        'model':'homogeneous Poisson potential launches; equal speeds; first arrival; persistent quietness; perfect loud detection; observer yield preserved',
    }
    (ROOT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n', encoding="utf-8")
    np.savez(ROOT/'cosmology_grid.npz',a=a,t=t,eta=eta,chi=chi,cdf=cdf)
    print(json.dumps(cfg,indent=2))

if __name__=='__main__':
    build()
