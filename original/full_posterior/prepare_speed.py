"""Tabulate the candidate and backward-cone measures in conformal time."""
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import PchipInterpolator
from scipy.special import roots_legendre

HERE = Path(__file__).resolve().parent


def main():
    from rates import load_rate

    t, a, u, h, r, measure, cdf, volume, old_tau = load_rate()
    n = 32768
    axis = np.linspace(0., u[-1], n + 1)
    source = PchipInterpolator(u, h * a)(axis)
    moments = [cumulative_simpson(source, x=axis, initial=0.)]
    for j in (1, 2, 3):
        moments.append(j * cumulative_simpson(moments[-1], x=axis, initial=0.))
    mass = moments[-1][-1]
    moments = np.array(moments) / mass
    if not (abs(mass*4*np.pi/3/volume-1) < 1e-9):
        raise ValueError("Cone integral differs from expected volume")
    if not (np.max(np.abs(PchipInterpolator(axis,moments[-1])(u)-8*old_tau))<1e-9):
        raise ValueError("Backward exposure differs from the original geometry")
    # F(z) is the mean survival probability of a candidate when mu*v**3=z.
    gx, gw = roots_legendre(16)
    edges = np.linspace(0., u[-1], 121)
    nodes = (edges[:-1, None] + np.diff(edges)[:, None]*(1+gx)/2).ravel()
    weight = (np.diff(edges)[:, None]*gw/2).ravel()
    weight *= PchipInterpolator(u, h*a)(nodes)*(u[-1]-nodes)**3/mass
    unit_exposure = PchipInterpolator(axis, moments[-1])(nodes)
    if not (abs(weight.sum()-1) < 1e-9):
        raise ValueError("Light-cone quadrature is not normalized")
    zg = np.linspace(-16, 10, 5201)
    survive = np.concatenate([np.exp(-10.**section[:,None]*unit_exposure) @ weight
                              for section in np.array_split(zg, 26)])
    np.savez(HERE/'rate.npz', zg=zg, survive=survive, R=u[-1], volume=volume)
    np.r_[float(n), axis[-1], moments.T.ravel(), float(len(zg)), zg[0], zg[-1],
          np.log(survive)].astype('<f8').tofile(HERE/'cosmology.bin')

    # Recreate the observer-cone portion of the inverse table from Cook's gradual run.
    # Using survival probabilities for the upper half avoids cancellation near today.
    subdivisions = 512
    quantiles = np.r_[
        np.concatenate([
            np.ldexp(1 + np.arange(subdivisions)/subdivisions, exponent)
            for exponent in range(-72, -1)
        ]),
        .5,
    ]
    remaining = cumulative_simpson(measure[::-1], x=-t[::-1], initial=0)[::-1]
    remaining /= remaining[0]
    inverse = []
    for probability, time in ((cdf, u), (remaining[::-1], u[::-1])):
        keep = np.r_[True, np.diff(probability) > 0]
        inverse.append(PchipInterpolator(probability[keep], .5*time[keep])(quantiles))
    np.r_[u[-1], u[-1]/2, 0., 0., *inverse].astype('<f8').tofile(HERE/'inverse.bin')
    print('Validated backward cone integrals. Emergence conversion:', volume)


if __name__ == "__main__":
    main()
