"""Shifted six-step Hanson appearance shape and the past light-cone integrals."""

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import PchipInterpolator

H0 = 67.4 * (365.25 * 86400 * 1e9) / 3.0856775814913673e19
OM, OR, V = 0.315, 9.2e-5, 0.5
OL = 1 - OM - OR


def raw_shape(t: float | np.ndarray) -> float | np.ndarray:
    """Unnormalized six-step rate starting at cosmic age five Gyr."""
    return np.maximum(np.asarray(t) - 5.0, 0.0) ** 5


def cumulative(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Integrate from the first grid point, keeping the initial zero."""
    return cumulative_simpson(y, x=x, initial=0)


def load_rate(
    n: int = 65537,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray
]:
    """Build the time, expansion and launch distributions for the full-posterior driver."""
    # Independent variable a in Friedmann integrals, a(t0)=1.
    a_grid = np.linspace(0, 1, n)
    den = H0 * np.sqrt(OR + OM * a_grid + OL * a_grid**4)
    time = cumulative(a_grid / den, a_grid)
    t0 = time[-1]
    # Only conformal-time differences after the appearance onset are needed.
    eta = cumulative(1 / den, a_grid)
    t = np.linspace(5.0, t0, n)
    a = PchipInterpolator(time, a_grid)(t)
    u = PchipInterpolator(time, eta)(t)
    u -= u[0]
    R = u[-1] - u
    h = np.asarray(raw_shape(t) / raw_shape(t0))
    measure = h * (4 * np.pi / 3) * R**3
    cdf = cumulative(measure, t)
    S = cdf[-1]
    cdf /= S
    # cumulative cone exposure for a would-be launch at t, at unit mu.
    z = cumulative(h * a, u)
    z = cumulative(z, u)
    z = cumulative(z, u)
    z = cumulative(z, u)
    tau = 8 * np.pi * V**3 * z / S
    return t, a, u, h, R, measure, cdf, S, tau
