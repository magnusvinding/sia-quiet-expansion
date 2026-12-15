"""Certify a conditional occupancy bound for the shifted Hanson curve at v = 1/2.

See OCCUPANCY_PROOF.md. All comparisons use integers or exact fractions.
"""

import csv
import math
import sys
from fractions import Fraction

CELLS = 100_000
SCALE = 10**17
EARLY = 51_000
LIMITS = ((400, 5), (1_000, 29), (10_000, 382))
# Exact decimal inputs to the model. Keep the enclosure independent of the
# floating-point cosmology integrator, including the conversion to Gyr.
KM_PER_MPC = 30_856_775_814_913_673_000
SECONDS_PER_GYR = 31_557_600_000_000_000
HUBBLE_TIME = Fraction(10 * KM_PER_MPC, 674 * SECONDS_PER_GYR)


def conformal_floor(i: int) -> int:
    """Floor of SCALE times one cell width times dη/da at a = i/CELLS."""
    n = CELLS
    # Ωr + Ωm a + ΩΛ a⁴ in millionths with a common denominator of n⁴.
    polynomial = 92 * n**4 + 315_000 * i * n**3 + 684_908 * i**4
    numerator = (SCALE * HUBBLE_TIME.numerator * n) ** 2 * 1_000_000
    return math.isqrt(numerator // (polynomial * HUBBLE_TIME.denominator**2))


def grid_bounds() -> tuple[list[int], list[int], list[int], list[int]]:
    """Enclose cosmic time and conformal lookback radius on the scale-factor grid."""
    n = CELLS
    d = [conformal_floor(i) for i in range(n + 1)]
    # dη/da decreases. Multiply lower and upper increments by the respective
    # scale-factor endpoints, rounding outwards, to enclose dt = a dη.
    low_time, high_time = [0], [0]
    low_radius, high_radius = [0] * (n + 1), [0] * (n + 1)
    for i in range(n):
        low_time.append(low_time[-1] + d[i + 1] * i // n)
        high_time.append(high_time[-1] + ((d[i] + 1) * (i + 1) + n - 1) // n)
    for i in reversed(range(n)):
        low_radius[i] = low_radius[i + 1] + d[i + 1]
        high_radius[i] = high_radius[i + 1] + d[i] + 1

    return low_time, high_time, low_radius, high_radius


def enclosed_fractions() -> tuple[int, Fraction, Fraction]:
    """Enclose the late threshold and lower-bound the two intensity fractions."""
    n = CELLS
    low_time, high_time, low_radius, high_radius = grid_bounds()
    # The common factors in h(t) and the comoving ball volume cancel.
    # Differences within each cumulative array recover its own cell bounds.
    lower = [max(0, low_time[i] - 5 * SCALE) ** 5 * (low_time[i + 1] - low_time[i]) for i in range(n)]
    total = sum(
        max(0, high_time[i + 1] - 5 * SCALE) ** 5 * (high_time[i + 1] - high_time[i]) * high_radius[i] ** 3
        for i in range(n)
    )
    early = sum(lower[i] * (low_radius[i + 1] - low_radius[EARLY]) ** 3 for i in range(EARLY))
    k = next(i for i in range(EARLY, n) if 2 * high_radius[i] <= low_radius[EARLY])
    late = sum(lower[i] * low_radius[i + 1] ** 3 for i in range(k, n))
    return k, Fraction(early, 8 * total), Fraction(late, 8 * total)


def certify() -> tuple[int, Fraction, Fraction]:
    """Check all three thresholds at the minimum q and μ for their ranges."""
    k, early, late = enclosed_fractions()
    f, b = Fraction(2, 10**9), Fraction(9, 100)
    if k != 70_767 or early < f or late < b:
        raise ArithmeticError("The geometric enclosures do not certify the stated fractions")
    lower_e = sum((Fraction(1, math.factorial(i)) for i in range(13)), Fraction(0))
    for mu, power in LIMITS:
        exponent = mu * b
        if exponent.denominator != 1:
            raise ValueError("This certificate uses only whole powers of e")
        odds = mu * Fraction(1, 10_000) * f * lower_e**exponent.numerator
        if 1 + odds <= 10**power:
            raise ArithmeticError(f"Outside-probability bound failed for μ = {mu}")
    return k, early, late


def main() -> None:
    """Print the certified ranges and rounded diagnostics without exponent underflow."""
    k, early, late = certify()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["min_mu", "min_q", "outside_strictly_below", "late_scale", "f_lower_approx", "b_lower_approx"]
    )
    for mu, power in LIMITS:
        writer.writerow([mu, "0.0001", f"1e-{power}", k / CELLS, float(early), float(late)])


if __name__ == "__main__":
    main()
