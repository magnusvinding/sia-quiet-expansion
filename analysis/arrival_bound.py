"""One-sided checks for the Hanson rare-case audit at mu=30, q=0.1, v=0.5.

See ARRIVAL_BOUND.md for the Poisson bounds and numerical enclosures.
Only the displayed diagnostics use floats.
"""

from itertools import pairwise
from typing import TYPE_CHECKING

if not TYPE_CHECKING and __spec__ is None:
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .occupancy_bound import CELLS, SCALE, grid_bounds

UNIT = 10**17  # scale for exponentials and the three certified quantities
RES = 4000  # exponent mesh, reciprocal
STEP = 20  # survival-function mesh, reciprocal
RADIAL = 256  # even, so the observer's cone is an exact union of bins


def ceil_ratio(x: int, y: int) -> int:
    """Divide integers, rounding toward positive infinity."""
    return -(-x // y)


def exponent_table() -> tuple[list[int], list[int]]:
    """Enclose the exponential on an integer grid from 0 to 31."""
    # 1+1/n <= exp(1/n) <= n/(n-1). Round each multiplication outwards.
    lo, hi = [UNIT], [UNIT]
    for _ in range(31 * RES):
        lo.append(lo[-1] * (RES + 1) // RES)
        hi.append(ceil_ratio(hi[-1] * RES, RES - 1))
    return lo, hi


def weighted_volumes(
    radii: list[int], fronts: list[int], mass: list[int], spacing: int, upper: bool
) -> list[int]:
    """Sum the accessible volume at each birth distance. Omit the common 4 pi/3.

    For balls of radii a,b separated by d, the lens in partial overlap has
    16 d V = d^4 - 6(a^2+b^2)d^2 + 8(a^3+b^3)d - 3(a^2-b^2)^2.
    Store coefficient differences over ranges of d. The full overlap
    gives V=min(a,b)^3. No overlap contributes zero.
    """
    n = RADIAL
    c4, c2, c1, c0 = ([0] * (n + 2) for _ in range(4))
    full = 0
    for a, b, w in zip(radii, fronts, mass, strict=True):
        if b <= 0 or a <= 0 or w <= 0:
            continue
        v = 16 * w * min(a, b) ** 3
        full += v
        if not spacing:
            continue
        start = abs(a - b) // spacing + 1
        if start > n:
            continue
        stop = min(n + 1, ceil_ratio(a + b, spacing))
        c1[start] -= v
        if start >= stop:
            continue
        for array, change in (
            (c4, w),
            (c2, -6 * w * (a * a + b * b)),
            (c1, 8 * w * (a**3 + b**3)),
            (c0, -3 * w * (a * a - b * b) ** 2),
        ):
            array[start] += change
            array[stop] -= change
    x4 = x2 = x0 = 0
    x1 = full
    values = []
    for j in range(n + 1):
        x4 += c4[j]
        x2 += c2[j]
        x1 += c1[j]
        x0 += c0[j]
        d = spacing * j
        if d:
            value = ((x4 * d * d + x2) * d + x1) * d + x0
            values.append(ceil_ratio(value, 16 * d) if upper else value // (16 * d))
        else:
            values.append(full // 16)
    return values


def certify() -> tuple[int, int, int]:
    """Bound the K=1 and full joint masses below, and mean arrival above, in units of 1/UNIT."""
    stride = 100
    t0, t1, r0, r1 = grid_bounds()
    n = RADIAL
    floor, ceil = exponent_table()
    last = max(i for i, t in enumerate(t1) if t <= 5 * SCALE)
    end = r1[last]
    start = (last // stride) * stride
    if CELLS % stride or n % 2:
        raise ValueError("Invalid mesh")
    # Use lengths in units of 1/(2*n*SCALE). This makes both speed and
    # radial-bin endpoints exactly representable. Common volume factors cancel.
    low_r = [2 * n * r for r in r0[start::stride]]
    high_r = [2 * n * r for r in r1[start::stride]]

    def masses(t: list[int]) -> list[int]:
        # Integrate (time-5)^5 dt over a slab. Both the endpoints and
        # increments of t0 and t1 respectively bound the exact values.
        primitive = [max(0, tt - 5 * SCALE) ** 6 for tt in t[start::stride]]
        return [b - a for a, b in pairwise(primitive)]

    low, high = map(masses, (t0, t1))
    ml = [w * r**3 for w, r in zip(low, low_r[1:], strict=True)]
    mh = [w * r**3 for w, r in zip(high, high_r[:-1], strict=True)]
    total_lo, total_hi = sum(ml), sum(mh)
    early = [0] * (ceil_ratio(end * STEP, SCALE) + 1)
    late = [0] * len(early)
    single = outside = 0
    for i in range(len(ml)):
        # Expansion and past-light-cone balls grow with radius and their
        # overlap decreases with center separation. Bound all three separately.
        lo = weighted_volumes(
            low_r[i + 1 :],
            [(low_r[i + 1] - r) // 2 for r in high_r[i:-1]],
            low[i:],
            high_r[i] // n,
            False,
        )
        hi = weighted_volumes(
            high_r[i:-1],
            [(high_r[i] - r) // 2 for r in low_r[i + 1 :]],
            high[i:],
            low_r[i + 1] // n,
            True,
        )
        for k in range(n):
            dr = (k + 1) ** 3 - k**3
            chi = min(total_lo, hi[k])
            top = ceil[ceil_ratio(27 * RES * chi, total_lo)]
            if 2 * k >= n:
                outside += 3 * mh[i] * dr * (top - UNIT)
                continue
            clo = lo[k + 1]
            single += 3 * ml[i] * dr * floor[30 * RES * clo // total_hi]
            # Arrival in conformal time after the onset of emergence.
            tmax = end - (n - 2 * (k + 1)) * (low_r[i + 1] // (2 * n)) // n
            j = ceil_ratio(tmax * STEP, SCALE)
            early[j] += 3 * ml[i] * dr * floor[27 * RES * clo // total_hi]
            late[j] += 3 * mh[i] * dr * top
    # Bounds are expressed as integer multiples of 1/UNIT.
    p1 = single * UNIT // (total_hi * n**3 * ceil[30 * RES])
    # Removing the common factor exp(-27 - 3/8) requires exp(219/8).
    joint = sum(early) * UNIT // (total_hi * n**3 * ceil[ceil_ratio(219 * RES, 8)])
    outside_index = ceil_ratio(RES * outside, total_lo * n**3 * UNIT)
    if outside_index >= len(ceil):
        raise ArithmeticError("Outside exponent exceeds the enclosure grid")
    ext = ceil[outside_index]
    low_sum, high_sum, integral = 0, sum(late), 0
    for a, b in zip(early[:-1], late[:-1], strict=True):
        low_sum += a
        high_sum -= b
        # The lower early mass and upper late mass need only bound the
        # same scaled measure. Factor exp(-27-3/8) cancels from the ratio.
        ear = low_sum // (total_hi * n**3)
        idx = ceil_ratio(RES * high_sum, total_lo * n**3 * UNIT)
        if idx >= len(ceil):
            integral += UNIT
            continue
        lat = ceil_ratio((ceil[idx] - UNIT) * ext, UNIT)
        integral += ceil_ratio(UNIT * lat, lat + ear)
    return p1, joint, ceil_ratio(integral, STEP)


if __name__ == "__main__":
    p1, joint, arrival = certify()
    print("Inside and empty from K=1 alone, lower", p1 / UNIT)
    print("Inside and empty, lower", joint / UNIT)
    print("Conditional mean conformal arrival, upper", arrival / UNIT)
    if p1 <= 6 * UNIT // 10**12 or joint <= 28 * UNIT // 10**12 or 10 * arrival >= 94 * UNIT:
        raise ArithmeticError("Certificate did not establish the reported inequalities")
