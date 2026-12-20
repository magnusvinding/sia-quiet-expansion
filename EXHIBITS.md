# Exhibits by essay section

Find each table, figure, video or worked example by section heading and description. The [video guide](videos/) gives the rendering commands and dependencies. The result links point to the numerical files used for the exhibits. Conceptual illustrations describe model assumptions. The [calculation index](CALCULATIONS.md) links the implementations.

The [19 published PNGs](figures/essay/) include ten [full posterior charts](SIMULATIONS.md#full-sia-posterior-figures) and nine [3D figures](SIMULATIONS.md#published-3d-figures). The PNG links for the 3D figures below open the published versions. For the two Hanson *q*–μ figures, see the [note on flat tiles and unresolved cells](SIMULATIONS.md#hanson-joint-posteriors).

Run `python analysis/essay_examples.py` from the repository root to print the [worked examples](CALCULATIONS.md#worked-examples), including the SIA doomsday comparison and the probabilities in the SSA multiverse figure. Add `--csv` for the unrounded values.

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

To render the cosmological constant figure, run `python analysis/cosmological_constant_figure.py` from the repository root. It saves `cosmological_constant_observers.png` under `reproduced/figures/`. To choose another directory, use `python analysis/cosmological_constant_figure.py --out figs`.

## Applying SIA to the extended model

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Quiet and grabby expansion in space and time | Conceptual illustration | An illustrative history. |

## The core calculation

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Amplitude and emergence shape | Conceptual illustration | Definition of r(t) = A h(t). |
| Distance reached from 5 Gyr at 0.5*c* and *c* | Solid curves use `comoving_radius_Gly`. Dashed curves use `static_radius_Gly` for the same speeds without cosmic expansion. | [front_distance_example.csv](replication_results/front_distance_example.csv) |
| Two launches in one observer’s cone | Worked example | The diagram specifies K = 2 and J = 1. |

## The probability that we are in quiet-expansionist territory

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Weight of observers inside quiet territory | Match histories with weight qᴷ and require a front to have reached the observer | [Model and notation](README.md) |

## Hanson et al.’s shape

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| [Hanson emergence rate](replication_results/figures/hanson_shape.png) | [Analytic curve](analysis/hanson_olson_shape_figures.py) | [emergence_shapes.csv](replication_results/emergence_shapes.csv) |

## Varying μ and q

| Exhibit | Calculation | Result or interpretation |
| --- | --- | --- |
| Relative SIA weights across μ and q | [Hanson plotting command](SIMULATIONS.md#weight-surfaces) | [Hanson grid](original/hanson_surface/continuous_weights.npz) and [weights at selected values](replication_results/hanson_point_weights.csv) |
| Empty skies at μ = 10¹⁰ and *q* = 99.999% | [Divide the relative weight by *e*μ](analysis/essay_examples.py) | 4.86% of potential observers see empty skies. |
| [Turning up the emergence rate](https://www.youtube.com/watch?v=Gg_oTp_cQf4) (video) | A slice through the 3D model today as μ rises from 0.1 to 10¹⁰ · [Script](videos/emergence_rate.py) | [How the animation estimates launch counts and relative SIA weights](videos/README.md#turning-up-the-emergence-rate) |
| Quiet territory at fixed μ and q | Stratified calculation at low μ and rare-event estimates at high μ, including the [0.01% column](OCCUPANCY.md#low-quiet-fractions) | [hanson_fixed_occupancy.csv](replication_results/hanson_fixed_occupancy.csv) |
| Launch counts, dates, claimed space and civilizations | Recovered structural integrals | [hanson_launch_statistics.csv](replication_results/hanson_launch_statistics.csv) |
| Galactic scales at fixed μ | Structural integrals and [conversion to Milky Way equivalents](CALCULATIONS.md#stellar-mass-density) | [hanson_launch_statistics.csv](replication_results/hanson_launch_statistics.csv) |

## Adding priors over μ and q

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| The three skeptical priors over q | [Point masses, tail probabilities and densities](analysis/skeptical_q_priors.py) | [PNG](replication_results/figures/skeptical_q_priors.png) · [SVG](replication_results/figures/skeptical_q_priors.svg) · [quiet_prior_bins.csv](replication_results/quiet_prior_bins.csv) |
| [Joint q and μ, log-uniform abundance](SIMULATIONS.md#hanson-joint-posteriors) | Reintegration of recovered Hanson grid | [PNG](figures/essay/hanson_q_mu_log_uniform.png) · [fixed_q_mu_joint.csv](replication_results/fixed_q_mu_joint.csv) |
| Soft-cutoff abundance prior | [Prior masses](replication_results/emergence_prior_bins.csv) and [density per unit of log₁₀ μ](analysis/emergence_figures.py) | [PNG](replication_results/figures/soft_cutoff_prior.png) and [SVG](replication_results/figures/soft_cutoff_prior.svg) |
| [Joint q and μ, soft cutoff](SIMULATIONS.md#hanson-joint-posteriors) | Reintegration of recovered Hanson grid | [PNG](figures/essay/hanson_q_mu_soft_cutoff.png) · [fixed_q_mu_joint.csv](replication_results/fixed_q_mu_joint.csv) |

## Varying p and comparing the separate influences of q and p

| Exhibit | Calculation | Result or interpretation |
| --- | --- | --- |
| Intrinsic and quiet weight surfaces | [Hanson plotting command](SIMULATIONS.md#weight-surfaces) | [Intrinsic weights](replication_results/intrinsic_surface.csv) and [quiet weights](original/hanson_surface/continuous_weights.npz) |
| [Quiet versus intrinsic weights at matched fractions](replication_results/figures/matched_fraction_weights.png) | Historical integration and [plotting code](analysis/matched_weight_figure.py) | [matched_fraction_weights.csv](replication_results/matched_fraction_weights.csv) |
| The same potential civilizations and grabby dispositions in both panels | Conceptual illustration | An earlier quiet expansionist can prevent a later grabby launch. An intrinsically non-expanding civilization cannot. |
| [Two ways to be non-grabby](https://www.youtube.com/watch?v=6j2r7CJqd_g) (video) | Intrinsic non-expansion versus quiet expansion at μ₀ = 10,000, with 99.9% non-grabby in both panels · [Script](videos/same_universe.py) | [The 2D illustration and the corresponding 3D result](videos/README.md#two-ways-to-be-non-grabby) |
| Corresponding 3D comparison at μ₀ = 10,000 | [Divide the two weights](analysis/essay_examples.py) at *q* = 99.9% with *p* = 1 and at 1 − *p* = 99.9% with *q* = 0 | Quiet expansion receives about 6,610 times as much SIA weight. |

## Evaluating the joint influence of q and p

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| [Joint q and intrinsic non-expansion, log-uniform abundance](SIMULATIONS.md#hanson-joint-posteriors) | Reintegration of recovered Hanson grid | [PNG](figures/essay/hanson_q_intrinsic_log_uniform.png) · [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv) |
| [Joint q and intrinsic non-expansion, soft cutoff](SIMULATIONS.md#hanson-joint-posteriors) | Reintegration of recovered Hanson grid | [PNG](figures/essay/hanson_q_intrinsic_soft_cutoff.png) · [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv) |
| [Joint q and intrinsic non-expansion, uniform q](SIMULATIONS.md#hanson-joint-posteriors) | Reintegration of recovered Hanson grid | [PNG](figures/essay/hanson_q_intrinsic_uniform_q.png) · [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv) |
| Point masses of 0.1% at *p* = 0 and *q* = 1 | [Worked example](CALCULATIONS.md#point-masses-at-the-extremes) | The posterior probability of either extreme is 99.6% under the log-uniform prior over μ₀ and 98.7% under the soft-cutoff prior. |
| Hanson path weights | Reintegration of recovered Hanson grid | [path_weights.csv](replication_results/path_weights.csv) |
| Odds multiplier for uniform *q* versus *q* = 0 | [Ratio of the two uniform-*p* entries](analysis/essay_examples.py) at 0.5c | About 3,480 under the log-uniform prior and 192 under the soft cutoff |

## Varying v

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Two expansion speeds | Conceptual illustration | Two illustrative histories with specified speeds. |
| Hanson speed table | Historical speed-node calculations and dedicated 0.5c integration | [benchmark_speed.csv](replication_results/benchmark_speed.csv) |
| [Joint q and speed](SIMULATIONS.md#hanson-joint-posteriors) | Recovered speed-node integration | [PNG](figures/essay/hanson_q_speed.png) · [hanson_q_speed_joint.csv](replication_results/hanson_q_speed_joint.csv) |

## Implications of the full SIA posterior

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| [Hanson explanations for empty skies](SIMULATIONS.md#full-sia-posterior-figures) | Reconstructed partition using historical Hanson evidence and exact void terms | [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv) |
| [Hanson outcomes for our civilization](SIMULATIONS.md#full-sia-posterior-figures) | Recovered Hanson outcome integrator | [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv) |
| Learning that we would expand if unimpeded | [Condition on the prevented and independent expansion categories](CALCULATIONS.md#expansion-probabilities) under prior A | The probability of quiet occupation rises from 70% to 94% under the soft cutoff and from 98% to 99.8% under the log-uniform prior. |
| [Hanson medians and intervals](SIMULATIONS.md#full-sia-posterior-figures) | Weighted [Hanson histories](data/full/hanson/) with realized launch counts and dates | [hanson_conditional_full.csv](replication_results/hanson_conditional_full.csv) |

## Olson’s shape

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| [Olson and Hanson emergence rates](replication_results/figures/olson_and_hanson_shapes.png) | [Analytic curves](analysis/hanson_olson_shape_figures.py) | [emergence_shapes.csv](replication_results/emergence_shapes.csv) |

## Evaluating the joint influence of q and p (Olson’s shape)

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| [Olson joint q and intrinsic non-expansion](SIMULATIONS.md#olson-and-cook-joint-posteriors) | Reintegration of historical Olson counts, checked against archived bar data | [PNG](figures/essay/olson_q_intrinsic_log_uniform.png) · [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv) |
| Olson path weights | Reintegration of recovered Olson grid | [path_weights.csv](replication_results/path_weights.csv) |

## Varying v (Olson’s shape)

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Olson speed table | Dedicated 0.5c grid, recovered uniform-speed moments and independent fixed 0.1c / 0.9c draws | [benchmark_speed.csv](replication_results/benchmark_speed.csv) |

## Implications of the full SIA posterior (Olson’s shape)

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| [Olson explanations for empty skies](SIMULATIONS.md#full-sia-posterior-figures) | Four explanations from the [64-scramble Olson run](data/eight_shapes/olson.npz) | [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv) |
| [Olson outcomes for our civilization](SIMULATIONS.md#full-sia-posterior-figures) | Four outcomes from the same [64-scramble Olson run](data/eight_shapes/olson.npz) | [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv) |
| [Olson medians and intervals](SIMULATIONS.md#full-sia-posterior-figures) | Weighted [Olson histories](data/full/olson/) with realized launch counts and dates. The [independent comparison](reference/olson_full.csv) uses the corrected stellar-density columns where applicable. | [olson_conditional_full.csv](replication_results/olson_conditional_full.csv) |

## Cook’s shape

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Three emergence rates | [Rates relative to today](replication_results/emergence_shapes.csv) and [plotting code](analysis/emergence_figures.py) | [PNG](replication_results/figures/emergence_shapes.png) and [SVG](replication_results/figures/emergence_shapes.svg) |

## Varying μ and q (Cook’s shape)

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Three relative-weight surfaces | [Plotting command for the essay’s viewing angle](SIMULATIONS.md#weight-surfaces) | [PNG](figures/essay/weights-by-shape.png) · [Original grids](original/surfaces/sources/) |

## Evaluating the joint influence of q and p (Cook’s shape)

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| [Cook joint q and intrinsic non-expansion](SIMULATIONS.md#olson-and-cook-joint-posteriors) | Reintegration of historical Cook kernels, checked against archived bar data | [PNG](figures/essay/cook_q_intrinsic_log_uniform.png) · [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv) |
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
| SIA doomsday argument | [Compare *q* = 0 with prior A](CALCULATIONS.md#expansion-probabilities) under log-uniform μ₀ and uniform *p* and *v*. | The probability of expanding if unimpeded rises from 4% to 33–46%. The probability of actually expanding falls from 4% to 0.03–0.14%. |
| Quiet occupation across eight shapes | Olson uses the same draws as the two bar charts. The other seven shapes use the archived evidence components. | [eight_shape_occupancy.csv](replication_results/eight_shape_occupancy.csv) |
| [Territory medians across eight shapes](SIMULATIONS.md#full-sia-posterior-figures) | Original seeded eight-shape calculation and archived quantiles | [eight_shape_territories.csv](replication_results/eight_shape_territories.csv) |

## Are the upper tails of our priors over μ₀ and q too high?

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| [Emergence priors and unsuppressed emergence per planet](replication_results/figures/emergence_priors.png) | Shape-specific rates at every power of ten from μ₀ = 10 through 10¹³ and [plotting code](analysis/emergence_prior_figure.py) | [planet_frequencies.csv](replication_results/planet_frequencies.csv) |
| Alternative prior with 1% above q = 99.9% | Recovered mixed-prior integration from original moments | [alternative_q_prior.csv](replication_results/alternative_q_prior.csv) |
| Uniform and declining priors over q | [Tail areas and densities](analysis/quiet_fraction_priors.py) | [PNG](replication_results/figures/quiet_fraction_priors.png) · [SVG](replication_results/figures/quiet_fraction_priors.svg) |
| SIA posteriors under the declining prior | [Weight each draw by 2(1 − q)](CALCULATIONS.md#declining-prior-over-q) with uniform p and v | [Three shapes and both emergence priors](replication_results/declining_q_prior.csv) |

## What changes under SSA?

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| SSA and SIA across the Hanson, Olson and Cook shapes, under uniform *q* and prior A | [Same-date SSA likelihood and independent simulation check](original/ssa/) | [Six-row comparison](replication_results/ssa_comparison.csv) |
| Probability that μ₀ ≤ 10 under prior A | Same-date SSA with the soft-cutoff prior over μ₀ and uniform *p* and *v* | The `mu0_le_10` column in the [SSA output](original/ssa/results.csv) gives 93.29% for each shape at two decimal places. |
| SSA across all cosmic dates for Olson and Cook, and through 20 or 50 Gyr for Hanson | [Reference classes and results](original/ssa/README.md#ssa-across-cosmic-dates) | [SSA output](original/ssa/results.csv), columns `q_ge_0.9` and `inside_quiet` |
| One world with rival hypotheses versus one multiverse with equal volume shares | [Count matching observers in H₁ and H₂](CALCULATIONS.md#one-world-and-many-regions) | In one world, H₁ gets 50% under SSA restricted to matches, 33⅓% under SSA with all observers and 75% under SIA. With equal volume shares all three give 75%. |
| Each region independently has a 50% chance of being H₁ | [Average over the possible region counts](analysis/essay_examples.py) | Both SSA probabilities approach 75% as the number of regions grows. SIA gives 75% for every positive number of regions. |

## What changes under FNC?

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Evidence for A (mostly quiet) over B (mostly grabby) | The figure shows 12 black dots in A and 4 in B. The [SIA weight ratio](analysis/essay_examples.py) is 12/4. The [FNC approximation](CALCULATIONS.md#what-changes-under-fnc) gives (12ε)/(4ε). | Both give a threefold increase in the odds of A over B. |
| Probability of being inside quiet territory | Of the black dots, 9 in A and 1 in B lie in the blue regions. | In A, 9/12 = (9ε)/(12ε) = 75%. In B, 1/4 = ε/(4ε) = 25%. |

## Could SIA reasoning itself help motivate quiet expansion?

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Choice of expansion strategy | Conceptual illustration | Decision setting for an independently expanding civilization. |
| Probability that *q* ≥ 90% given empty skies and an independent launch | [199 cosmic ages](SIMULATIONS.md#decision-dates-at-199-cosmic-ages) from 5.1 Gyr to today, with uniform priors over *q*, *p* and *v*. Run `python reproduce.py --figures` for `figures/decision_dates.png`. | [All six curves](replication_results/decision_dates_dense.csv) and [five-date check](replication_results/decision_dates.csv) |

## Appendix A: What if most observers like us are simulated?

### Two self-locating questions

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Quiet occupation within a simulation and among its simulators | Conceptual illustration | The two questions have four combinations of answers. |
| Conditioning on the simulation scenario | Conceptual illustration | Scope of the two self-locating questions. |

### Quiet expansion within simulations

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Equal-volume simulation runs and matching observers | Analytic mixture of original evidence components | [simulation_allocation.csv](replication_results/simulation_allocation.csv) |

### Quiet expansion among simulators

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Initial quiet expansion and a possible later transition | Conceptual illustration | Illustrative timescales. |

## Appendix B: How long might a quiet phase last?

| Exhibit | Calculation | Result or interpretation |
| --- | --- | --- |
| Waiting times and quiet-to-loud transition dates | [Horizon timing calculation](original/appendix_b/timing.py) in flat ΛCDM | Run `python original/appendix_b/timing.py` from the repository root to print the table as CSV. |
| [Two rules for going loud](https://www.youtube.com/watch?v=TaluS_YtV4w) (video) | The first and last rows of the table for a claim date of 5.8 Gyr · [Script](videos/signal_waits.py) | [The two rules give transition dates of 16.8 and 23.8 Gyr after the Big Bang.](videos/README.md#two-rules-for-going-loud) |

## Appendix C: Does SIA imply we are Boltzmann brains?

| Table, figure or example | Calculation | Result or interpretation |
| --- | --- | --- |
| Boltzmann brains and ordinary observers in two cosmologies | Conceptual illustration | A cyclic universe could have a higher spacetime density of observers with our evidence than an eternally expanding universe dominated by Boltzmann brains. |
