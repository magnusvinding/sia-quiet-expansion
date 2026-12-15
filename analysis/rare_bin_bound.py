"""One-sided bounds for the Hanson fixed-speed, low-q posterior. See CALCULATIONS.md."""

from bisect import bisect_right
from fractions import Fraction

from .occupancy_bound import CELLS, SCALE, grid_bounds


def certify() -> tuple[Fraction, Fraction]:
    """Bound one decade from below and the full high-abundance tail from above, in percent.

    Assumes p=1, v=0.5, prior A, log-uniform abundance and 0<q<=0.1.
    Both results include the q=0 atom in the denominator only.
    """
    t_lo, t_hi, r_lo, r_hi = grid_bounds()
    cut = 4665 * CELLS // 10000
    before = 44 * CELLS // 100
    radius = 3 * SCALE // 10
    if t_hi[before] >= 5 * SCALE or r_lo[cut] < radius:
        raise ArithmeticError("Invalid early launch region")

    # Common factors in the intensity and comoving volume cancel. The time
    # increments and radius differences use sums of the same one-sided steps.
    central = reachable = total_hi = 0
    mass_lo = [0]
    cover_hi = [0]
    for i in range(CELLS):
        low = max(0, t_lo[i] - 5 * SCALE) ** 5 * (t_lo[i + 1] - t_lo[i])
        high = max(0, t_hi[i + 1] - 5 * SCALE) ** 5 * (t_hi[i + 1] - t_hi[i])
        total_hi += high * r_hi[i] ** 3
        if i < cut:
            central += low * radius**3
        else:
            inner = min(r_lo[i + 1], max(0, (r_lo[cut] - r_lo[i]) // 2 - radius))
            reachable += low * inner**3
        mass_lo.append(mass_lo[-1] + low * r_lo[i + 1] ** 3)
        spread = max(0, (r_hi[before] - r_hi[i + 1] + 1) // 2)
        cover_hi.append(cover_hi[-1] + high * spread**3)

    # A single central launch, with all other candidates in the region it
    # covers, gives a positive contribution even if no sampled history has K=1.
    if central * 10**12 <= 3 * total_hi or reachable * 100 <= 59 * total_hi:
        raise ArithmeticError("Insufficient one-launch probability")
    # On [100,101] the exponent is at least -41.41. The exponential series
    # gives exp(0.1) <= 1 + 0.1 + 0.005/(1-0.1/3) and exp(0.01) <= 100/99.
    survival = Fraction(580, 641) ** 414 * Fraction(99, 100)
    lower = Fraction(100 * 3, 200 * 10**12) * survival / (1 + 10**8)

    # Bound loud candidates in an early slab. Choose the widest slab whose
    # maximum single-cone mass B satisfies 0.9 * right * B <= 1.
    integral = Fraction(0)
    left = 100
    while left < 10**10:
        right = min(10**10, left + 10 if left < 1000 else (11 * left + 9) // 10)
        last = bisect_right(cover_hi, 10 * mass_lo[-1] // (9 * right)) - 1
        # exp(1)-1 < 2. Round the decay exponent down to tenths, using
        # exp(0.1) > 221/200. Capping the exponent gives a looser upper bound.
        tenths = (9 * left - 2 * right) * mass_lo[last] // total_hi
        integral += Fraction(right - left, 10) * Fraction(200, 221) ** min(1000, tenths)
        left = right
    # The atom alone contributes > 0.99 * 0.9 to the denominator in dmu units.
    # The factor 100 for percentages cancels the 1% continuous prior mass.
    upper = integral / Fraction(891, 1000)
    if not (lower > Fraction(15, 10**39) and upper < Fraction(24, 100_000)):
        raise ArithmeticError("Low-q Hanson posterior certificate failed")
    return lower, upper


if __name__ == "__main__":
    lo, hi = certify()
    print(f"100 <= mu < 1000    lower bound > 1.5e-38%  ({float(lo):.6g}% before rounding)")
    print(f"100 <= mu <= 1e10   upper bound < 0.00024%   ({float(hi):.6g}% before rounding)")
