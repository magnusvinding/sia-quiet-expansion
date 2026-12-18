"""Reproduce the Appendix B table of quiet-to-loud transition dates.

Run with Python 3 and the repository's NumPy and SciPy dependencies:
    python original/appendix_b/timing.py > appendix_b_timing.csv

This combines the original horizon-wait calculation, its 5–15 Gyr extension,
and the cosmology helpers they used. Times are in Gyr since the Big Bang or
Gyr of elapsed time. Speeds are in units of c and distances are in comoving Gly.

Every location broadcasts in all directions at the common claim date.
Territories stay fixed in comoving coordinates. Pick any location x in one
territory and y in another, separated by d. Let R_c and R be the remaining
comoving light-travel distances at claim and at the proposed transition.

    Can a traveler leaving x then reach y?   d < reach_speed * R
    Has y already heard from x?              d <= signal_speed * (R_c - R) / legs

For one leg, y receives the original message from x. For two, y receives
the immediate reply from x to y's own message, sent back at the same speed.
When the two radii are equal, every reachable pair has completed the required
communication at those very locations. This holds for any territory shapes
or sizes. Scaling both speeds equally leaves the transition date unchanged.
"""

import csv
import sys
from itertools import pairwise
from math import exp, isclose, log, sqrt

from numpy import linspace
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq


OMEGA_M = 0.315
OMEGA_R = 9.2e-5
OMEGA_LAMBDA = 1 - OMEGA_M - OMEGA_R
MPC_IN_KM = 3.0856775814913673e19
SECONDS_PER_GYR = 365.25 * 86400 * 1e9
HUBBLE_TIME = MPC_IN_KM / (67.4 * SECONDS_PER_GYR)

CRITERIA = (
    ("Heard from everyone whose light could still reach them", 1.0, 1),
    ("Heard from everyone who could still reach them at 0.9c", 0.9, 1),
    ("Heard from everyone who could still reach them at 0.5c", 0.5, 1),
    ("Heard from everyone who could still reach them at 0.1c", 0.1, 1),
    ("Completed a two-way exchange with everyone whose light could still reach them", 1.0, 2),
)


def age_at_scale(scale):
    """Cosmic age at scale factor a, with a = 1 today."""
    def integrand(a):
        return a / sqrt(OMEGA_R + OMEGA_M * a + OMEGA_LAMBDA * a**4)

    return HUBBLE_TIME * quad(integrand, 0, scale, epsabs=1e-12)[0]


def inverse_hubble(inverse_scale):
    return 1 / sqrt(OMEGA_LAMBDA + OMEGA_M * inverse_scale**3 + OMEGA_R * inverse_scale**4)


def future_light_distance(inverse_scale):
    """Comoving distance light can still travel from inverse scale factor 1/a."""
    return HUBBLE_TIME * quad(inverse_hubble, 0, inverse_scale, epsabs=1e-12)[0]


def transition_age(claim_age, signal_speed, reach_speed, legs):
    """Earliest cosmic age that guarantees contact for every still-reachable pair."""
    claim_scale = brentq(lambda a: age_at_scale(a) - claim_age, 0, 2)
    claim_inverse_scale = 1 / claim_scale
    claim_horizon = future_light_distance(claim_inverse_scale)
    # Solve signal_speed * (R_c - R) / legs = reach_speed * R for R_c - R.
    light_distance = claim_horizon * (legs * reach_speed) / (signal_speed + legs * reach_speed)
    transition_horizon = claim_horizon - light_distance
    transition_inverse_scale = brentq(
        lambda u: future_light_distance(u) - transition_horizon,
        0, claim_inverse_scale, xtol=1e-30,
    )
    elapsed = HUBBLE_TIME * quad(
        lambda y: inverse_hubble(exp(y)), log(transition_inverse_scale), log(claim_inverse_scale)
    )[0]
    return claim_age + elapsed


def main():
    # Cross-check the quadrature by integrating age and conformal distance forward in log(a).
    min_scale, max_scale = 1e-8, 1e5

    def rates(log_scale, _state):
        a = exp(log_scale)
        age_rate = HUBBLE_TIME / sqrt(OMEGA_R / a**4 + OMEGA_M / a**3 + OMEGA_LAMBDA)
        return age_rate, age_rate / a

    radiation_time = HUBBLE_TIME / sqrt(OMEGA_R)
    solution = solve_ivp(
        rates, (log(min_scale), log(max_scale)),
        (radiation_time * min_scale**2 / 2, radiation_time * min_scale),
        dense_output=True, method="DOP853", rtol=3e-13, atol=1e-13,
    )
    if not (solution.success):
        raise ValueError("Cosmological integration failed", solution.message)
    conformal_limit = solution.y[1, -1] + HUBBLE_TIME / (max_scale * sqrt(OMEGA_LAMBDA))

    def checked_age(claim_age, reach_speed, legs):
        start = brentq(lambda y: solution.sol(y)[0] - claim_age, -4, 1)
        start_distance = solution.sol(start)[1]

        def distance_difference(log_scale):
            distance = solution.sol(log_scale)[1]
            return (distance - start_distance) / legs - reach_speed * (conformal_limit - distance)

        end = brentq(distance_difference, start, log(max_scale))
        age = transition_age(claim_age, 1.0, reach_speed, legs)
        if not (isclose(age, solution.sol(end)[0], rel_tol=0, abs_tol=1e-7)):
            raise ValueError("Transition dates disagree between integration methods")
        return age

    # The table labels the first claim age as 5.8 Gyr, using eight Gyr before today.
    example_claims = (age_at_scale(1) - 8, 10.0, 15.0)
    claim_grid = linspace(5.0, 15.0, 201)
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8", newline="")
    table = csv.writer(sys.stdout, lineterminator="\n")
    table.writerow([
        "Quiet expansionists go loud once they have...",
        "Wait after space is fully claimed",
        "Transition date if space is claimed at 5.8",
        "Transition date if space is claimed at 10",
        "Transition date if space is claimed at 15",
    ])

    for label, reach_speed, legs in CRITERIA:
        waits = [checked_age(age, reach_speed, legs) - age for age in claim_grid]
        if not (all(later > earlier for earlier, later in pairwise(waits))):
            raise ValueError("Transition waits are not increasing")
        transition_dates = [checked_age(age, reach_speed, legs) for age in example_claims]
        table.writerow([label, f"{waits[0]:.1f}–{waits[-1]:.1f}",
                        *(f"{age:.1f}" for age in transition_dates)])


if __name__ == "__main__":
    main()
