"""SIA with independent 0.1% point masses at p = 0 and q = 1 (Hanson, v = 0.5)."""

import csv
import sys
from typing import TYPE_CHECKING

import numpy as np

if not TYPE_CHECKING and __spec__ is None:  # Also support python analysis/point_masses.py
    from _checkout import source_spec

    __spec__ = source_spec(__file__)

from .common import LN10, PRIORS, prior_tail
from .fixed import likelihood, quadrature


def main() -> None:
    """Print the endpoint and continuous-prior weights as a CSV table."""
    mass = 0.001
    either = 2 * mass - mass**2  # Count the intersection only once.
    y, dy = quadrature()  # y = log10(mu), where mu = p * mu0
    # Sum the integrals over q bins for the continuous, uniform q prior.
    empty_sky = likelihood("hanson", for_integration=True)(y).sum(axis=1)

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "mu0_prior",
            "prior_each_pct",
            "prior_either_pct",
            "endpoint_weight",
            "continuous_weight",
            "posterior_either_pct",
        ]
    )
    for prior in PRIORS:
        # With uniform p, mu0 dp = dmu. Integrating out mu0 leaves its
        # upper-tail probability at mu, multiplied by dmu.
        weights = prior_tail(y, prior) * LN10 * 10.0**y * dy
        continuous = np.dot(weights, empty_sky)
        # Either endpoint guarantees empty skies. Its weight is E[mu0],
        # equivalently the integral of P(mu0 >= mu) over mu.
        endpoint = weights.sum()
        evidence = either * endpoint + (1 - either) * continuous
        posterior = either * endpoint / evidence
        writer.writerow([prior, 100 * mass, 100 * either, endpoint, continuous, 100 * posterior])


if __name__ == "__main__":
    main()
