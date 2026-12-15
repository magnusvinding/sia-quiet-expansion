"""Independent light-cone calculation for the forward simulation.

Work in cosmic time and integrate the documented rates numerically. Keeping
this separate from model/ lets the comparison catch errors in those rates.
"""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import fftconvolve
from scipy.special import expit, logit


def olson_rate(t):
    """Accumulate planets, then count those formed between 4.5 and 6 Gyr ago."""
    stars = np.where(t <= 3, (t / 3) * 10 ** (t - 3), 10 ** ((3 - t) / 10.75))
    metals = cumulative_trapezoid(stars, t, initial=0)
    planets = cumulative_trapezoid(stars * metals, t, initial=0)
    return np.interp(t - 4.5, t, planets) - np.interp(t - 6, t, planets)


def cook_rate(t):
    """Convolve the two hard steps, extra delay and system survival up to today."""
    delay = np.sqrt(0.45)
    hard_steps = t * np.exp(-t / 1e10)
    wait = np.exp(-t / delay) * cumulative_trapezoid(hard_steps * np.exp(t / delay), t, initial=0)
    formation = t**3 * np.exp(-t / 4)
    survival = 1 - np.sqrt(t / 15.36995679983271)
    # Systems born before 5 Gyr age normally, but their evolutionary clock
    # starts at 5 Gyr. Later systems start both clocks at formation.
    early = fftconvolve(formation * (t < 5), survival)[: len(t)] * np.interp(t - 5, t, wait)
    late = fftconvolve(formation * (t >= 5), survival * wait)[: len(t)]
    start = logit(np.sqrt(1e-10 / 0.99))
    habitability = np.minimum(0.99, expit(start + (logit(0.99) - start) * t / 13.787))
    # The common time step and other constant factors cancel on normalization.
    return np.where(t > 5, np.maximum(early + late, 0) * habitability, 0)


def light_cone(key, points=131073):
    """Return today's age, the rate-to-count conversion and inverse CDF of lookback radius."""
    a = np.linspace(0, 1, points)
    hubble = 67.4 * (365.25 * 86400 * 1e9) / 3.0856775814913673e19
    radiation, matter = 0.000092, 0.315
    d_eta = 1 / (hubble * np.sqrt(radiation + matter * a + (1 - radiation - matter) * a**4))
    age = cumulative_trapezoid(a * d_eta, a, initial=0)
    lookback = -cumulative_trapezoid(d_eta[::-1], a[::-1], initial=0)[::-1]
    t = np.linspace(0, age[-1], points)
    radius = np.interp(t, age, lookback)
    rate = {"hanson": lambda x: np.maximum(x - 5, 0) ** 5, "olson": olson_rate, "cook": cook_rate}[key](t)
    cumulative = cumulative_trapezoid((rate / rate[-1]) * radius**3, t, initial=0)
    cone = 4 * np.pi * cumulative[-1] / 3
    # Exclude the zero-rate era and roundoff plateaus at the upper end.
    keep = np.r_[np.diff(cumulative) > 0, True]
    # At high mu the first few launches can block many others. Resolve both
    # tails quadratically, with the inverse mapping in forward_check.cpp.
    x = np.linspace(0, 1, 131073)
    probabilities = np.where(x <= .5, 2 * x**2, 1 - 2 * (1 - x)**2)
    quantiles = np.interp(probabilities, cumulative[keep] / cumulative[-1], radius[keep])
    return age[-1], cone, quantiles
