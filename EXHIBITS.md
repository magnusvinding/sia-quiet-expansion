# Exhibits by essay section

Find each table, figure, video or worked example by section heading and description. The [video guide](videos/) gives the rendering commands and dependencies. The result links point to the numerical files used for the exhibits. Conceptual illustrations describe model assumptions. The [calculation index](CALCULATIONS.md) links the implementations.

## Summary

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| High quiet fraction and quiet occupation | Joint and marginal probabilities from the mixed-prior integrals | [full_headlines.csv](replication_results/full_headlines.csv) |

## Extending the grabby-aliens model

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Three types of aliens | Conceptual illustration | Classification of strategies. |

## The Self-Indication Assumption

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| SIA example | Analytic calculation | [sia_example.csv](replication_results/sia_example.csv) |
| Anthropic prediction of the cosmological constant | Collapse model of [Martel et al. (1998)](https://doi.org/10.1086/305016) with Planck 2018 parameters, a Gaussian filter of comoving radius 1 Mpc, and equal core and shell volumes (*s* = 1). Positive core overdensities follow a half-Gaussian distribution. | The [figure script](analysis/cosmological_constant_figure.py) weights a flat prior over positive values of the cosmological constant by the fraction of matter that forms galaxies. The central 95% interval spans 0.22 to 126 times the observed value. |

To render the cosmological constant figure, run `python analysis/cosmological_constant_figure.py` from the repository root. The script saves the figure as `analysis/cosmological_constant_observers.png`.

## Applying SIA to the extended model

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Quiet and grabby expansion in space and time | Conceptual illustration | An illustrative history. |

## The core calculation

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Amplitude and emergence shape | Conceptual illustration | Definition of r(t) = A h(t). |
| Distance reached after a common launch | Analytic calculation | [front_distance_example.csv](replication_results/front_distance_example.csv) |
| Two launches in one observer’s cone | Worked example | The diagram specifies K = 2 and J = 1. |

## The probability that we are in quiet-expansionist territory

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Weight of observers inside quiet territory | Match histories with weight qᴷ and require a front to have reached the observer | [Model and notation](README.md) |

## Hanson et al.’s shape

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Hanson emergence rate | Analytic calculation | [emergence_shapes.csv](replication_results/emergence_shapes.csv) |

## Varying μ and q

| Exhibit | Calculation | Result or interpretation |
| --- | --- | --- |
| Relative SIA weights, q from zero to 99% | Production estimates with a [stratified estimate](SIMULATIONS.md#benchmark-grids-at-fixed-speed) at μ = 10, q = 10% | [hanson_point_weights.csv](replication_results/hanson_point_weights.csv) |
| Relative SIA weights, q from 99.9% to one | Recovered grid and production estimates | [hanson_point_weights.csv](replication_results/hanson_point_weights.csv) |
| Relative-weight surface | [Hanson plotting command](SIMULATIONS.md#weight-surfaces) | [Hanson grid](original/hanson_surface/continuous_weights.npz) |
| [Turning up the emergence rate](https://www.youtube.com/watch?v=Gg_oTp_cQf4) (video) | A slice through the 3D model today as μ rises from 0.1 to 10¹⁰ · [Script](videos/emergence_rate.py) | [How the animation estimates launch counts and relative SIA weights](videos/README.md#turning-up-the-emergence-rate) |
| High-q relative-weight surface | [Hanson plotting command](SIMULATIONS.md#weight-surfaces) | [Hanson grid](original/hanson_surface/continuous_weights.npz) |
| Quiet territory at fixed μ and q | Stratified calculation at low μ and rare-event estimates at high μ, including the [0.01% column](OCCUPANCY.md#low-quiet-fractions) | [hanson_fixed_occupancy.csv](replication_results/hanson_fixed_occupancy.csv) |
| Launch counts, dates, claimed space and civilizations | Recovered structural integrals | [hanson_launch_statistics.csv](replication_results/hanson_launch_statistics.csv) |
| Galactic scales at fixed μ | Recovered structural integrals | [hanson_launch_statistics.csv](replication_results/hanson_launch_statistics.csv) |

## Adding priors over μ and q

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| The three skeptical priors over q | Analytic prior masses | [quiet_prior_bins.csv](replication_results/quiet_prior_bins.csv) |
| [Joint q and μ, log-uniform abundance](SIMULATIONS.md#hanson-joint-posteriors) | Reintegration of recovered Hanson grid | [fixed_q_mu_joint.csv](replication_results/fixed_q_mu_joint.csv) |
| Soft-cutoff abundance prior | Analytic prior masses | [emergence_prior_bins.csv](replication_results/emergence_prior_bins.csv) |
| [Joint q and μ, soft cutoff](SIMULATIONS.md#hanson-joint-posteriors) | Reintegration of recovered Hanson grid | [fixed_q_mu_joint.csv](replication_results/fixed_q_mu_joint.csv) |

## Varying p and comparing the separate influences of q and p

| Exhibit | Calculation | Result or interpretation |
| --- | --- | --- |
| Intrinsic and quiet weight surfaces | [Hanson plotting command](SIMULATIONS.md#weight-surfaces) | [Intrinsic weights](replication_results/intrinsic_surface.csv) and [quiet weights](original/hanson_surface/continuous_weights.npz) |
| Quiet versus intrinsic weights at matched fractions (table and curve) | Historical integration | [matched_fraction_weights.csv](replication_results/matched_fraction_weights.csv) |
| The same potential civilizations and grabby dispositions in both panels | Conceptual illustration | An earlier quiet expansionist can prevent a later grabby launch. An intrinsically non-expanding civilization cannot. |
| [Two ways to be non-grabby](https://www.youtube.com/watch?v=6j2r7CJqd_g) (video) | Intrinsic non-expansion versus quiet expansion at μ₀ = 10,000, with 99.9% non-grabby in both panels · [Script](videos/same_universe.py) | [The 2D illustration and the corresponding 3D result](videos/README.md#two-ways-to-be-non-grabby) |

## Evaluating the joint influence of q and p

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| [Joint q and intrinsic non-expansion, log-uniform abundance](SIMULATIONS.md#hanson-joint-posteriors) | Reintegration of recovered Hanson grid | [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv) |
| [Joint q and intrinsic non-expansion, soft cutoff](SIMULATIONS.md#hanson-joint-posteriors) | Reintegration of recovered Hanson grid | [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv) |
| [Joint q and intrinsic non-expansion, uniform q](SIMULATIONS.md#hanson-joint-posteriors) | Reintegration of recovered Hanson grid | [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv) |
| Point masses of 0.1% at *p* = 0 and *q* = 1 | [Worked example](CALCULATIONS.md#point-masses-at-the-extremes) | The posterior probability of either extreme is 99.6% under the log-uniform prior over μ₀ and 98.7% under the soft-cutoff prior. |
| Hanson path weights | Reintegration of recovered Hanson grid | [path_weights.csv](replication_results/path_weights.csv) |

## Varying v

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Two expansion speeds | Conceptual illustration | Two illustrative histories with specified speeds. |
| Hanson speed table | Historical speed-node calculations and dedicated 0.5c integration | [benchmark_speed.csv](replication_results/benchmark_speed.csv) |
| [Joint q and speed](SIMULATIONS.md#hanson-joint-posteriors) | Recovered speed-node integration | [hanson_q_speed_joint.csv](replication_results/hanson_q_speed_joint.csv) |

## Implications of the full SIA posterior

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| [Hanson explanations for empty skies](SIMULATIONS.md#full-sia-posterior-figures) | Reconstructed partition using historical Hanson evidence and exact void terms | [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv) |
| [Hanson outcomes for our civilization](SIMULATIONS.md#full-sia-posterior-figures) | Recovered Hanson outcome integrator | [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv) |
| [Hanson medians and intervals](SIMULATIONS.md#full-sia-posterior-figures) | Weighted [Hanson histories](data/full/hanson/) with realized launch counts and dates | [hanson_conditional_full.csv](replication_results/hanson_conditional_full.csv) |

## Olson’s shape

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Olson and Hanson emergence rates | Analytic calculation | [emergence_shapes.csv](replication_results/emergence_shapes.csv) |

## Varying μ and q (Olson’s shape)

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Olson and Hanson relative weights | Historical numeric surfaces | [original/surfaces/sources/](original/surfaces/sources/) |

## Evaluating the joint influence of q and p (Olson’s shape)

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| [Olson joint q and intrinsic non-expansion](SIMULATIONS.md#olson-and-cook-joint-posteriors) | Reintegration of historical Olson counts, checked against archived bar data | [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv) |
| Olson path weights | Reintegration of recovered Olson grid | [path_weights.csv](replication_results/path_weights.csv) |

## Varying v (Olson’s shape)

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Olson speed table | Dedicated 0.5c grid, recovered uniform-speed moments and independent fixed 0.1c / 0.9c draws | [benchmark_speed.csv](replication_results/benchmark_speed.csv) |

## Implications of the full SIA posterior (Olson’s shape)

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| [Olson explanations for empty skies](SIMULATIONS.md#full-sia-posterior-figures) | Independent histories with the recovered full-posterior estimator. Historical numeric export also available | [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv) |
| [Olson outcomes for our civilization](SIMULATIONS.md#full-sia-posterior-figures) | Independent full-posterior histories for the Olson shape | [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv) |
| [Olson medians and intervals](SIMULATIONS.md#full-sia-posterior-figures) | Weighted [Olson histories](data/full/olson/) with realized launch counts and dates. The [independent comparison](reference/olson_full.csv) uses the corrected stellar-density columns where applicable. | [olson_conditional_full.csv](replication_results/olson_conditional_full.csv) |

## Cook’s shape

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Three emergence rates | Analytic calculation | [emergence_shapes.csv](replication_results/emergence_shapes.csv) |

## Varying μ and q (Cook’s shape)

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Three relative-weight surfaces | [Plotting command for the essay’s viewing angle](SIMULATIONS.md#weight-surfaces) | [Original grids](original/surfaces/sources/) |

## Evaluating the joint influence of q and p (Cook’s shape)

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| [Cook joint q and intrinsic non-expansion](SIMULATIONS.md#olson-and-cook-joint-posteriors) | Reintegration of historical Cook kernels, checked against archived bar data | [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv) |
| Three shapes, posterior high-q probability at 0.5c | Dedicated fixed-speed integrations for all three shapes | [fixed_headlines.csv](replication_results/fixed_headlines.csv) |
| Cook path weights | Reintegration of recovered Cook kernels | [path_weights.csv](replication_results/path_weights.csv) |

## Varying v (Cook’s shape)

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Cook speed table | Recovered Cook speed analysis | [benchmark_speed.csv](replication_results/benchmark_speed.csv) |

## Implications of the full SIA posterior (Cook’s shape)

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| [Cook explanations for empty skies](SIMULATIONS.md#full-sia-posterior-figures) | Recovered full Cook estimator and original moments | [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv) |
| [Cook outcomes for our civilization](SIMULATIONS.md#full-sia-posterior-figures) | Recovered full Cook estimator and original moments | [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv) |
| [Cook medians and intervals](SIMULATIONS.md#full-sia-posterior-figures) | Original [Cook moments and weighted distributions](original/full_posterior/) with realized launch counts and dates | [cook_conditional_full.csv](replication_results/cook_conditional_full.csv) |

## Implications across shapes

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Quiet occupation across eight shapes | Integration of archived evidence components with a separate estimate from spatial histories | [eight_shape_occupancy.csv](replication_results/eight_shape_occupancy.csv) |
| [Territory medians across eight shapes](SIMULATIONS.md#full-sia-posterior-figures) | Original seeded eight-shape calculation and archived quantiles | [eight_shape_territories.csv](replication_results/eight_shape_territories.csv) |

## Are the upper tails of our priors over μ₀ and q too high?

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Unsuppressed emergence per planet | Analytic calculation with shape-specific rates | [planet_frequencies.csv](replication_results/planet_frequencies.csv) |
| Alternative prior with 1% above q = 99.9% | Recovered mixed-prior integration from original moments | [alternative_q_prior.csv](replication_results/alternative_q_prior.csv) |

## What changes under SSA?

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| SSA and SIA across the Hanson, Olson and Cook shapes, under uniform *q* and prior A | [Same-date SSA likelihood and independent simulation check](original/ssa/) | [Six-row comparison](replication_results/ssa_comparison.csv) |
| Probability that μ₀ ≤ 10 under prior A | Same-date SSA with the soft-cutoff prior over μ₀ and uniform *p* and *v* | The `mu0_le_10` column in the [SSA output](original/ssa/results.csv) gives 93.29% for each shape at two decimal places. |
| SSA across all cosmic dates for Olson and Cook, and through 20 or 50 Gyr for Hanson | [Reference classes and results](original/ssa/README.md#ssa-across-cosmic-dates) | [SSA output](original/ssa/results.csv), columns `q_ge_0.9` and `inside_quiet` |

## What changes under FNC?

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Evidence for A (mostly quiet) over B (mostly grabby) | The figure shows 12 black dots in A and 4 in B. The SIA weight ratio is 12/4. The [FNC approximation](CALCULATIONS.md#what-changes-under-fnc) gives (12ε)/(4ε). | Both give a threefold increase in the odds of A over B. |
| Probability of being inside quiet territory | Of the black dots, 9 in A and 1 in B lie in the blue regions. | In A, 9/12 = (9ε)/(12ε) = 75%. In B, 1/4 = ε/(4ε) = 25%. |

## Could SIA reasoning itself help motivate quiet expansion?

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Choice of expansion strategy | Conceptual illustration | Decision setting for an independently expanding civilization. |
| High-q posterior at five cosmic ages | Recovered decision-date histograms and abundance integration | [decision_dates.csv](replication_results/decision_dates.csv) |

## Appendix A: What if most observers like us are simulated?

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Boltzmann brains and ordinary observers in two cosmologies | Conceptual illustration | A cyclic universe could have a higher spacetime density of observers with our evidence than an eternally expanding universe dominated by Boltzmann brains. |

## Two self-locating questions

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Quiet occupation within a simulation and among its simulators | Conceptual illustration | The two questions have four combinations of answers. |
| Conditioning on the simulation scenario | Conceptual illustration | Scope of the two self-locating questions. |

## Quiet expansion within simulations

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Equal-volume simulation runs and matching observers | Analytic mixture of original evidence components | [simulation_allocation.csv](replication_results/simulation_allocation.csv) |

## Quiet expansion among simulators

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Initial quiet expansion and a possible later transition | Conceptual illustration | Illustrative timescales. |

## Appendix B: How long might a quiet phase last?

| Exhibit | Calculation | Result or interpretation |
| --- | --- | --- |
| Waiting times and quiet-to-loud transition dates | [Horizon timing calculation](original/appendix_b/timing.py) in flat ΛCDM | Run `python original/appendix_b/timing.py` from the repository root to print the table as CSV. |
| [Two rules for going loud](https://www.youtube.com/watch?v=TaluS_YtV4w) (video) | The first and last rows of the table for a claim date of 5.8 Gyr · [Script](videos/signal_waits.py) | [The two rules give transition dates of 16.8 and 23.8 Gyr after the Big Bang.](videos/README.md#two-rules-for-going-loud) |
