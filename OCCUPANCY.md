# How far does the high-occupancy statement extend?

The [fixed-parameter occupancy calculation](replication_results/hanson_fixed_occupancy.csv) concerns the shifted Hanson emergence shape with p = 1 and v = 0.5. Its high-abundance rows have μ = 100 and 1,000. The quiet share q is a fraction, so 0.01 percent corresponds to q = 0.0001.

## A bound valid between grid points

Let J indicate that an expansion front has reached the observer, E denote the matched evidence at fixed model parameters, and v be the common expansion speed in units of light speed. Under the essay’s neutral-history model,

$$P(J=1\mid E,\mu,q,v)\ \geq\ 1-\exp(-q\mu v^3).$$

To see this, first generate the neutral potential launches outside the observer’s backward expansion cone. Let K₀ be the number of actual launches in that history. Now add the independent Poisson number N of potential launches inside the cone, whose mean is μv³. At a fixed cosmic birth date this inner cone occupies the fraction v³ of the past-light-cone volume. A pre-existing suppressed launch stays suppressed after adding potential launches. At equal speed, a predecessor that suppresses its suppressor can reach it as well. Consequently the total number K of actual launches satisfies K ≤ K₀ + N.

An empty sky has conditional weight qᴷ. Because 0 ≤ q ≤ 1, its average weight is at least $\mathbb{E}[q^{K_0}]\exp(\mu v^3(q-1))$. A location is unreached precisely when N = 0, so the matching-and-unreached weight is $\mathbb{E}[q^{K_0}]\exp(-\mu v^3)$. Dividing gives the bound. At q = 1 it is an equality.

For v = 0.5, μ ≥ 100 and q ≥ 0.9, the lower bound is 1 − exp(−11.25), about 99.9987%. It applies to every intermediate μ in this range. The bound weakens for small q. For example, at μ = 100 and q = 0.0001 it is about 0.125%.

## Low quiet fractions

The 0.01% column uses two calculations. At μ = 0.1, 1 and 10, [recompute.py](original/hanson_tables/recompute.py) weights the saved launch counts by qᴷ at q = 0.0001. The resulting probabilities are 0.000125%, 0.00130% and 0.0218%, respectively.

At μ = 100 and 1,000, the table uses the numerical lower estimates for the interval 0.0001 ≤ q ≤ 0.01. Both entries appear as ≈100%. The CSV also gives the upper estimates for the log probability of being outside quiet territory, since the probability of being inside can round to 1 in floating-point arithmetic.

At μ = 100, the [archived rare-event checks](replication_results/hanson_small_q_checks.csv) gave interval-by-interval numerical lower estimates above 99.995% across q from 0.0001 to 1. There are also checks at μ = 1,000 and 10,000. These estimates use finite simulation samples. An additional [change-of-measure bound](replication_results/hanson_high_abundance_occupancy_bound.csv) with numerical quadrature supports near-unit occupancy throughout μ ≥ 50,000 for q ≥ 0.0001. Neither result establishes the whole continuum down to μ = 100 at every small q.

The article’s headline probabilities come from integrating the matching and inside-territory weights over the parameter priors. This fixed-parameter statement is one way to interpret those calculations.
