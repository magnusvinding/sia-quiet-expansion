# How far does the high-occupancy statement extend?

The [fixed-parameter occupancy calculation](replication_results/hanson_fixed_occupancy.csv) concerns the shifted Hanson emergence shape with p = 1 and v = 0.5. Its high-abundance rows have μ = 100 and 1,000. The quiet share q is a fraction, so 0.01 percent corresponds to q = 0.0001.

## A bound valid between grid points

Let J indicate that an expansion front has reached the observer, E denote the matched evidence at fixed model parameters, and v be the common expansion speed in units of light speed. Under the essay’s neutral-history model,

$$P(J=1\mid E,\mu,q,v)\ \geq\ 1-\exp(-q\mu v^3).$$

To see this, first generate the neutral potential launches outside the observer’s backward expansion cone. Let K₀ be the number of actual launches in that history. Now add the independent Poisson number N of potential launches inside the cone, whose mean is μv³. At a fixed cosmic birth date this inner cone occupies the fraction v³ of the past-light-cone volume. A pre-existing suppressed launch stays suppressed after adding potential launches. At equal speed, a predecessor that suppresses its suppressor can reach it as well. Consequently the total number K of actual launches satisfies K ≤ K₀ + N.

An empty sky has conditional weight qᴷ. Because 0 ≤ q ≤ 1, its average weight is at least $\mathbb{E}[q^{K_0}]\exp(\mu v^3(q-1))$. A location is unreached precisely when N = 0, so the matching-and-unreached weight is $\mathbb{E}[q^{K_0}]\exp(-\mu v^3)$. Dividing gives the bound. At q = 1 it is an equality.

For v = 0.5, μ ≥ 100 and q ≥ 0.9, the lower bound is 1 − exp(−11.25), about 99.9987%. It applies to every intermediate μ in this range. The bound weakens for small q. For example, at μ = 100 and q = 0.0001 it is about 0.125%.

## A stronger bound for the shifted Hanson shape

At v = 0.5 an early quiet launch can block every potential launch in a large, later part of the expansion cone. Comparing this event with the event that the cone is empty gives a second bound. For every q ≥ 0.0001, the [geometric proof](OCCUPANCY_PROOF.md) gives these upper limits on the probability of being outside quiet territory given empty skies.

| Abundance range | Outside probability |
| --- | ---: |
| μ ≥ 400 | < 10⁻⁵ |
| μ ≥ 1,000 | < 10⁻²⁹ |
| μ ≥ 10,000 | < 10⁻³⁸² |

These limits apply between grid points. They do not measure how much posterior probability the parameters receive. Run `python analysis/occupancy_bound.py` to check the inequalities. At μ = 100 and very small q the conclusion still relies on numerical estimates.

## Low quiet fractions

The 0.01% column uses two calculations. At μ = 0.1, 1 and 10, [recompute.py](original/hanson_tables/recompute.py) weights the saved launch counts by qᴷ at q = 0.0001. The resulting probabilities are 0.000125%, 0.00130% and 0.0218%, respectively.

At μ = 100 and 1,000, the table uses the numerical lower estimates for the interval 0.0001 ≤ q ≤ 0.01. Both entries appear as ≈100%. The CSV also gives the upper estimates for the log probability of being outside quiet territory, since the probability of being inside can round to 1 in floating-point arithmetic.

### Extended runs at high abundance

At μ = 10,000, two [extended simulations](SIMULATIONS.md#extending-the-hanson-runs-to-small-q) estimate the empty-sky probability $S(q)=\mathbb{E}[q^K]$ directly at q = 0.0001. Each reproduces the corresponding archived run through q = 0.01 and continues for 48 more stages.

The probability of an unreached location is $\exp(-\mu v^3)=\exp(-1250)$. Requiring empty skies as well can only decrease this probability. Since $S(q)$ increases with q, the following inequality holds throughout $0.0001 \le q \le 0.01$.

$$P(J=0\mid E,\mu,q,v) \le \frac{\exp(-1250)}{S(q)} \le \frac{\exp(-1250)}{S(0.0001)}.$$

The [first run](data/hanson_small_q/extended10000_0.tsv) gives ln S ≈ −1150.02 and the [second](data/hanson_small_q/extended10000_1.tsv) gives −1144.28. Averaging the two estimates of S before taking the logarithm gives −1144.97. Substituting this estimate gives an upper estimate of **−105.03 for ln P(outside)**, or about **2.4 × 10⁻⁴⁶ for P(outside)**.

The estimates of S differ by a factor of about 311. Using each run separately gives upper estimates of 3.8 × 10⁻⁴⁴ and 1.2 × 10⁻⁴⁶. Both support approximately 100% inside quiet territory. With only two runs, the precise magnitude of the upper estimate is uncertain. The inequality is exact for the true S. The numerical estimates carry no statistical coverage guarantee.

### Sensitivity below the simulated range

The original runs end at q = 0.01. As a function of $\log q$, $\log S$ is convex. Its derivative is the mean of K under weights proportional to $q^K$. The first extrapolation uses that tangent at q = 0.01. The second uses the larger of the estimated derivative and the secant slope from q = 0.01 to 0.05. Extrapolating to the left with a steeper slope gives a smaller denominator and a weaker occupancy estimate. Finite samples introduce uncertainty in both slopes.

The [small-q table](replication_results/hanson_small_q_checks.csv) reports these upper estimates of the natural log of the outside probability over 0.0001 ≤ q ≤ 0.01.

| μ | Main estimate | Main method | Tangent | Steeper slope |
|---:|---:|---|---:|---:|
| 100 | −36.28 | Tangent extrapolation | −36.28 | −33.37 |
| 1,000 | −226.43 | Tangent extrapolation | −226.43 | −212.88 |
| 10,000 | −105.03 | Extended simulations | −45.20 | 0 |

At μ = 10,000 the steeper extrapolation gives only the trivial upper limit of 1 on the outside probability. The extended runs remove the need for extrapolation at this μ. Only the first two rows enter the fixed-parameter table. The prior-integrated posteriors use none of these estimates.

### Other checks

At μ = 100, the [archived rare-event checks](replication_results/hanson_small_q_checks.csv) gave interval-by-interval numerical lower estimates above 99.995% across q from 0.0001 to 1. There are also checks at μ = 1,000 and 10,000. These estimates use finite simulation samples. An additional [change-of-measure bound](replication_results/hanson_high_abundance_occupancy_bound.csv) with numerical quadrature supports near-unit occupancy throughout μ ≥ 50,000 for q ≥ 0.0001. The geometric bound covers μ ≥ 400 independently of these runs. The numerical estimates at μ = 100 do not certify every intermediate value from 100 to 400 at small q.

The article’s headline probabilities come from integrating the matching and inside-territory weights over the parameter priors. This fixed-parameter statement is one way to interpret those calculations.
