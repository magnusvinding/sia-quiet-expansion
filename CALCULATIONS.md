# Calculations in the essay

Look up a calculation below or open the [section-by-section exhibit index](EXHIBITS.md) for individual tables, figures and videos. The [video guide](videos/) explains which calculations use simplified 2D models and how the animated curves are estimated. Running `python reproduce.py` writes fresh tables to `reproduced/` and leaves the [bundled reference tables](replication_results/) unchanged. Columns ending in `_percent` or `_pct` use a 0–100 scale. Probability columns normally use 0–1. Each CSV includes its column names.

| Essay section | Calculation | Implementation | Numerical output |
| --- | --- | --- | --- |
| The Self-Indication Assumption | SIA example with three hypotheses | [ancillary.py](analysis/ancillary.py) multiplies the prior of each hypothesis by its observer count | [sia_example.csv](replication_results/sia_example.csv) |
| Hanson et al.’s shape · Olson’s shape · Cook’s shape | Cosmology and the emergence shapes | [shapes.py](model/shapes.py), [geometry.py](model/geometry.py), [ancillary.py](analysis/ancillary.py). See [sources and benchmark choices](#sources-for-the-emergence-shapes) for the formulas, parameter medians and timing assumptions. | [emergence_shapes.csv](replication_results/emergence_shapes.csv), [shape_constants.csv](replication_results/shape_constants.csv) |
| The core calculation | Front distances after a launch at 5 Gyr | [ancillary.py](analysis/ancillary.py) multiplies the elapsed conformal time (solid curves) or elapsed cosmic time with no expansion of space (dashed curves) by each speed, 0.5*c* and *c*. | [front_distance_example.csv](replication_results/front_distance_example.csv) |
| Varying μ and q · Varying μ and q (Olson’s shape) · Varying μ and q (Cook’s shape) | Relative SIA weights at fixed μ and q | [Hanson production](original/hanson_production/), [Olson counts](original/olson_grid/), [Cook counts](original/cook_grid/). Each applies qᴷ to accepted launches. Exact endpoints and rare-event methods are retained. | [hanson_point_weights.csv](replication_results/hanson_point_weights.csv), [hanson_weight_bounds.csv](replication_results/hanson_weight_bounds.csv), [olson_point_weights.csv](replication_results/olson_point_weights.csv), [cook_point_weights.csv](replication_results/cook_point_weights.csv) |
| Varying μ and q · Varying μ and q (Olson’s shape) · Varying μ and q (Cook’s shape) | All-q and high-q surfaces, including the three-shape comparison | [Hanson grid](original/hanson_surface/build_data.py), [Olson grid](original/olson_surface/build_grid.py), [Cook grid](original/cook_grid/surface.py), [original comparison renderer](original/surfaces/plot.py) | The point-weight CSVs above and the dense surface grids in the corresponding original directories |
| The probability that we are in quiet-expansionist territory · Varying μ and q | Conditional quiet territory at specified μ and q | [Analytic high-abundance bound](OCCUPANCY_PROOF.md), [exact arithmetic](analysis/occupancy_bound.py), [stratified low-rate calculation](original/hanson_tables/recompute.py), [archived high-rate and shell calculation](original/hanson_production/sia_highmu/prior/extracted/sia_shifted_run/assemble.py), [small-q and high-abundance checks](analysis/rare.py) | [hanson_fixed_occupancy.csv](replication_results/hanson_fixed_occupancy.csv), [hanson_small_q_checks.csv](replication_results/hanson_small_q_checks.csv), [hanson_high_abundance_occupancy_bound.csv](replication_results/hanson_high_abundance_occupancy_bound.csv) |
| Varying μ and q | Unconditioned launch counts, median launch dates, claimed space, civilizations per territory and galactic scales | [Hanson structural integrals](original/hanson_tables/recompute.py) and [Cook geometry and analysis](original/cook_grid/analyze.py). These statistics pool launches or volumes before conditioning on observers. | [hanson_launch_statistics.csv](replication_results/hanson_launch_statistics.csv), [cook_launch_statistics.csv](replication_results/cook_launch_statistics.csv) |
| Varying μ and q | Stellar mass per comoving Gly³ | [Conversion to Milky Way equivalents](#stellar-mass-density) | [model_diagnostics.csv](replication_results/model_diagnostics.csv), row `stellar_mass_density` |
| Adding priors over μ and q | Priors, q-only posteriors, and the shift from log-uniform to soft cutoff | [Fixed-speed integration](analysis/fixed.py). Integrates q over each interval before integrating over abundance, and handles the atom at q = 0 separately. | [quiet_prior_bins.csv](replication_results/quiet_prior_bins.csv), [emergence_prior_bins.csv](replication_results/emergence_prior_bins.csv), [fixed_q_mu_joint.csv](replication_results/fixed_q_mu_joint.csv), [fixed_headlines.csv](replication_results/fixed_headlines.csv) (select `p = 1`) |
| Varying p and comparing the separate influences of q and p | Intrinsic non-expansion alone and matched q versus 1 − p | [Exact intrinsic-only case](analysis/ancillary.py), [matched-fraction integration](original/hanson_tables/compare_q_intrinsic.py) | [intrinsic_surface.csv](replication_results/intrinsic_surface.csv), [intrinsic_only_posterior.csv](replication_results/intrinsic_only_posterior.csv), [matched_fraction_weights.csv](replication_results/matched_fraction_weights.csv) |
| Evaluating the joint influence of q and p · Evaluating the joint influence of q and p (Olson’s shape) · Evaluating the joint influence of q and p (Cook’s shape) | Varying p and q together, each route alone, and both together | [fixed.py](analysis/fixed.py). Integrates the joint distribution using μ = pμ₀, including μ below 0.1. Each path has the same abundance prior and baseline within a comparison. | [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv), [path_weights.csv](replication_results/path_weights.csv), [fixed_headlines.csv](replication_results/fixed_headlines.csv) (select `p = uniform`) |
| Evaluating the joint influence of q and p | Point masses at *p* = 0 and *q* = 1 | [point_masses.py](analysis/point_masses.py) | [Worked example for both abundance priors](#point-masses-at-the-extremes) |
| Evaluating the joint influence of q and p | Odds of uniform *q* relative to *q* = 0, with uniform *p* | [essay_examples.py](analysis/essay_examples.py) divides `both` by `p_only` in [path_weights.csv](replication_results/path_weights.csv) for Hanson at 0.5c | 3,478.537 (log-uniform) and 192.287 (soft cutoff) |
| Varying v · Varying v (Olson’s shape) · Varying v (Cook’s shape) | Varying v, joint q and v, posterior probability that v exceeds 0.5 | [Hanson nodes and integrals](original/hanson_speed/), [Cook speed simulation](original/cook_speed/), [Olson fixed-speed grid](analysis/fixed.py), [uniform-speed integration](original/mixed_prior/decision_weights.py) and [spatial calculation](analysis/spatial.py) | [benchmark_speed.csv](replication_results/benchmark_speed.csv), [hanson_q_speed_joint.csv](replication_results/hanson_q_speed_joint.csv), [hanson_marginal_speed.csv](replication_results/hanson_marginal_speed.csv) |
| Summary | Article summary, high q and quiet occupation jointly under the full posterior | [Mixed-prior moments](original/mixed_prior/decision_weights.py) and [archived.py](analysis/archived.py). The joint share equals the high-q share minus the share that is both high-q and outside. | [full_headlines.csv](replication_results/full_headlines.csv), especially `high_q_and_inside_given_evidence_pct` |
| Implications of the full SIA posterior · Implications of the full SIA posterior (Olson’s shape) · Implications of the full SIA posterior (Cook’s shape) | Full posterior, explanations for empty skies, and our civilization’s expansion outcomes | [Hanson disposition probabilities](original/hanson_outcomes/), [four-way formulas and spatial moments](original/full_posterior/summarize.py), [Olson sampling](analysis/eight_shapes.py), [archived.py](analysis/archived.py) | [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv). In the CSV, `figure = 1` categories 1–4 denote inside quiet territory, quiet launches yet to reach us, other civilizations but no launches, and no other civilization. For `figure = 2`, categories 1–4 denote intrinsic non-expansion inside, expansion prevented inside, intrinsic non-expansion outside, and independent expansion. |
| Implications of the full SIA posterior · Implications of the full SIA posterior (Olson’s shape) · Implications of the full SIA posterior (Cook’s shape) | Full posterior conditional on being inside quiet territory | [rebuild_full.py](analysis/rebuild_full.py), [C++ spatial estimator](original/full_posterior/full_history.cpp), [realized origin counts and launch dates](original/full_posterior/correct_quantiles.py) | [hanson_conditional_full.csv](replication_results/hanson_conditional_full.csv), [olson_conditional_full.csv](replication_results/olson_conditional_full.csv), [cook_conditional_full.csv](replication_results/cook_conditional_full.csv). Each has eight quantities and the 5th, 50th and 95th percentiles under both abundance priors. |
| Implications of the full SIA posterior · Implications across shapes | SIA doomsday argument and quiet occupation given that we would expand if unimpeded | [Expansion probabilities](#expansion-probabilities) from [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv) and [all-grabby integrals](analysis/common.py) | Run `python analysis/essay_examples.py` for both emergence priors and all three shapes. |
| Implications across shapes | Eight-shape occupancy sensitivity | [Archived evidence components](data/paper_shape_evidence.csv), [prior mixing](analysis/ancillary.py), [seeded spatial simulation](analysis/eight_shapes.py) | [eight_shape_occupancy.csv](replication_results/eight_shape_occupancy.csv), [eight_shape_occupancy_independent.csv](replication_results/eight_shape_occupancy_independent.csv) |
| Implications across shapes | Stellar mass per territory, distance to origin, civilizations per Milky Way equivalent and per territory across eight shapes | [Original seeded calculation](analysis/eight_shapes.py) and [model](model/). These rows condition on quiet occupation. Each statistic is calculated on the same sampled scenario before taking its weighted quantiles. | [eight_shape_territories.csv](replication_results/eight_shape_territories.csv) |
| Are the upper tails of our priors over μ₀ and q too high? | Implied frequency per planet for μ₀ = 10 through 10¹³ | [ancillary.py](analysis/ancillary.py). For a shape with light-cone integral S and time-integral H, civilizations per Milky Way stellar mass equal μ₀H/(Sρ), with ρ the present stellar mass density in Milky Way equivalents. | [planet_frequencies.csv](replication_results/planet_frequencies.csv) |
| Are the upper tails of our priors over μ₀ and q too high? | Prior with 1% above q = 99.9%, plus 50% at pure grabby | [Original mixed-prior integrator](original/mixed_prior/decision_weights.py) | [alternative_q_prior.csv](replication_results/alternative_q_prior.csv) |
| Are the upper tails of our priors over μ₀ and q too high? | Declining prior with 1% above q = 90% | [Prior and posterior calculation](#declining-prior-over-q) and [figure code](analysis/quiet_fraction_priors.py) | [declining_q_prior.csv](replication_results/declining_q_prior.csv) |
| What changes under SSA? | P(q ≥ 90%) and P(inside quiet territory) for observers at our stage at our cosmic date, across the three main shapes | [SSA likelihood, sampler and independent checks](original/ssa/). The [comparison calculation](analysis/archived.py) combines the saved SSA evidence with SIA estimates under the same priors. | [ssa_comparison.csv](replication_results/ssa_comparison.csv) |
| What changes under SSA? | Observers at our stage across cosmic dates | [SSA sampler](original/ssa/run.py) and [reference classes](original/ssa/README.md#ssa-across-cosmic-dates) | [results.csv](original/ssa/results.csv), with `reference` set to `all_dates`, `through_20_Gyr` or `through_50_Gyr` |
| What changes under SSA? | Rival hypotheses, equal volume shares and independent regions | [Multiverse calculation](#one-world-and-many-regions) in [essay_examples.py](analysis/essay_examples.py) | Posterior probability of H₁ under both SSA reference classes and SIA |
| What changes under FNC? | Scenario weights and the probability of being inside quiet territory | [Why the common factor cancels](#what-changes-under-fnc) and [dot counts](analysis/essay_examples.py) | The [SIA posteriors](replication_results/full_headlines.csv) also apply under the FNC approximation. See the [worked example](EXHIBITS.md#what-changes-under-fnc). |
| Could SIA reasoning itself help motivate quiet expansion? | Probability that *q* ≥ 90% given empty skies and successful independent expansion at 199 cosmic ages | The [date calculation](SIMULATIONS.md#decision-dates-at-199-cosmic-ages) fixes the prior on today’s μ₀ and uses each age’s light-cone integral for the same underlying amplitude. The likelihood includes being unreached and the launch probability *p*. The [original calculation](original/decision_dates/calculate.py) checks five of the ages. | [decision_dates_dense.csv](replication_results/decision_dates_dense.csv), [five-date check](replication_results/decision_dates.csv) |
| Quiet expansion within simulations | Simulation appendix, approximately 1,000 purely grabby runs per quiet-allowed run | [ancillary.py](analysis/ancillary.py). For G purely grabby runs and one run with a uniform quiet fraction, the observer share in quiet territory is I/(GZ + U), using the inside evidence I, atom evidence Z and quiet-allowed evidence U. The appendix uses G = 999 (prior B) and the log-uniform abundance prior. The separate 99:1 soft-cutoff example uses prior A. | [999:1 allocation](replication_results/simulation_allocation.csv) and [occupancy by prior](replication_results/eight_shape_occupancy.csv) |
| Appendix B: How long might a quiet phase last? | Waiting times after space is fully claimed and transition dates for five signaling criteria | [Horizon timing calculation](original/appendix_b/timing.py) · [Extension to whole territories](#why-the-single-point-calculation-applies-to-whole-territories) | `python original/appendix_b/timing.py` prints the table as CSV. |

## Worked examples

Run [essay_examples.py](analysis/essay_examples.py) from the repository root to print the examples. The script reads the bundled tables by default and writes no files.

```sh
python analysis/essay_examples.py
```

To export the 58 values at full precision, run

```sh
python analysis/essay_examples.py --csv > examples.csv
```

Each row identifies the example, case, quantity, unit and value. Probabilities are percentages. To use the tables from `python reproduce.py --out reproduced`, pass `reproduced` as the results directory, for example `python analysis/essay_examples.py reproduced --csv`.

Both `python reproduce.py` and `python reproduce.py --verify-only` check the same quantities. Look for `Worked example /` in [verification.csv](replication_results/verification.csv). The [checks](analysis/verify.py) use archived weights, other table entries and separate calculations, including a direct sum over region counts for the multiverse example.

### Fixed-speed comparisons

For Hanson at 0.5c with *p* = 1, divide the [relative SIA weight](replication_results/hanson_point_weights.csv) by *e*μ to get the probability of empty skies. At μ = 10¹⁰ and *q* = 99.999%, this gives 4.86%. For the 3D comparison at μ₀ = 10,000, divide the weight for *q* = 99.9% by the [intrinsic-only weight](replication_results/intrinsic_surface.csv) for 1 − *p* = 99.9%. The ratio is 6,610.22.

### Expansion probabilities

Use the rows with `figure = 2` and `q_prior = A` in [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv). For each shape and emergence prior, let *c₁* through *c₄* be the four category percentages. Both *p* and *v* have uniform priors.

| Question | Calculation | Hanson, log-uniform | Hanson, soft cutoff |
| --- | --- | ---: | ---: |
| Would we expand if unimpeded? | *c₂* + *c₄* | 38.01% | 27.97% |
| Do we actually expand? | *c₄* | 0.0903% | 1.7264% |
| Are we inside quiet territory? | *c₁* + *c₂* | 97.78% | 70.08% |
| Are we inside given that we would expand if unimpeded? | 100 × *c₂* / (*c₂* + *c₄*) | 99.76% | 93.83% |

Category 2 counts civilizations whose expansion is prevented. Category 4 counts those that launch. When *q* = 0, seeing empty skies rules out a prior expansionist blocking us. The first two probabilities then coincide. Dividing the launch weight by the matching weight in [`exact_evidence`](analysis/common.py) gives 4.0485% for every shape under the log-uniform prior.

### One world and many regions

In the figure, 6 of 12 observers in H₁ and 2 of 2 in H₂ match our evidence. With *k* regions of type H₁ out of *n*, the number of matches in H₁ is *A* = 6*k*, the total number of matches is *M* = *A* + 2(*n* − *k*), and the total observer count is *T* = 12*k* + 2(*n* − *k*).

For independent regions, average over *k* drawn from a binomial distribution with parameters *n* and ½. SSA with all observers gives E[*A* / *T*] / E[*M* / *T*]. Restricting the reference class to matches gives E[*A* / *M*]. SIA gives E[*A*] / E[*M*]. With fixed equal volume shares, *k* = *n*/2 and all three give 75%.

### Stellar mass density

[Driver et al. (2022)](https://doi.org/10.1093/mnras/stac472) estimate 2.97 × 10⁸ *h*₇₀ solar masses per Mpc³. With *h*₇₀ = 67.4/70, this is about 2.86 × 10⁸. The model uses a rounded 3 × 10⁸ and a Milky Way stellar mass of 5 × 10¹⁰ solar masses ([Bland-Hawthorn & Gerhard, 2016, §6.4.4](https://arxiv.org/abs/1602.07702)). Dividing gives 0.006 Milky Way equivalents per Mpc³. One Gly is about 306.6014 Mpc. The [geometry module](model/geometry.py) multiplies 0.006 by the cube of this conversion factor and checks the result against the archived value of 172,931.3 Milky Way equivalents per comoving Gly³.

The [regression tests](tests/test_essay_examples.py) compare the three archived copies with the model and check the rounded value of 173,000 used in Cook’s launch statistics.

## Sources for the emergence shapes

[The model](model/shapes.py) uses cosmic time in Gyr. Each benchmark rate is normalized to one at the model’s present age, about 13.7907 Gyr. [The shape tests](tests/test_shapes.py) check the formulas independently of the bundled tables.

**Hanson et al.** The [hard-steps model](https://doi.org/10.3847/1538-4357/ac2369) gives a cumulative power law with exponent n. The essay uses six steps and starts the clock at 5 Gyr. The rate is therefore proportional to (t − 5)⁵ after 5 Gyr and zero earlier.

**Olson.** In [Olson’s appearance model, p. 6](https://arxiv.org/pdf/1411.4359#page=6), the planet-formation rate is proportional to the star-formation rate times its cumulative integral M. Since M′ is the star-formation rate, integrating over planet ages from 4.5 to 6 Gyr gives [M(t − 4.5)² − M(t − 6)²] / 2. M is zero before the Big Bang.

**Cook.** The essay uses [Cook’s appearance-rate model](https://longtermrisk.org/research/replicating-and-extending-the-grabby-aliens-model/) with fixed parameter values. It starts evolution at the later of planet formation and 5 Gyr. The planet’s habitable lifetime still starts at formation.

| Quantity | Value and source |
| --- | --- |
| Formation and survival | For a planet formed at b, [the formation term](https://colab.research.google.com/drive/1MVyf_Ljkc8OLWTBcHPtke2Qcveg1TSjB#scrollTo=ONdswtTykqk8) is proportional to b³ exp(−b/4). At age a ≤ Lₘₐₓ, [the surviving fraction](https://colab.research.google.com/drive/1MVyf_Ljkc8OLWTBcHPtke2Qcveg1TSjB#scrollTo=IxWiGanfPH-k) is 1 − √(a/Lₘₐₓ). It is zero at later ages. |
| Maximum habitable lifetime | **15.3699568 Gyr** is the median of [Cook’s notebook sampler](https://colab.research.google.com/drive/1MVyf_Ljkc8OLWTBcHPtke2Qcveg1TSjB#scrollTo=alrrlcy92Ow5). It draws X from an exponential distribution with scale 0.71, sets Lₘₐₓ = 5 × 10<sup>X</sup> Gyr and rejects values above 20,000 Gyr. The article gives 5 + 10<sup>X</sup> with parameter 0.7. Interpreting 0.7 as the scale and applying the same cap gives about 8.05 Gyr. The essay follows the notebook here. |
| Hard steps | Two is the median of [the balanced prior](https://colab.research.google.com/drive/1MVyf_Ljkc8OLWTBcHPtke2Qcveg1TSjB#scrollTo=pow4SIGugDSg). The article takes the geometric mean of log-uniform draws from 1 to 10²⁰ Gyr. Its median gives the essay’s mean wait of 10¹⁰ Gyr per step. [The notebook’s log sum](https://colab.research.google.com/drive/1MVyf_Ljkc8OLWTBcHPtke2Qcveg1TSjB#scrollTo=CJsFHxVU3R4B) starts at 1, which multiplies this median by e for two steps. The essay follows the article here. |
| Additional delay | The mean is √(0.1 × 4.5) ≈ 0.671 Gyr, the median of [the log-uniform prior](https://colab.research.google.com/drive/1MVyf_Ljkc8OLWTBcHPtke2Qcveg1TSjB#scrollTo=VMBZBHjzPYSR). The model uses the article’s full convolution of the two hard steps and an exponential delay at all ages. [The notebook](https://colab.research.google.com/drive/1MVyf_Ljkc8OLWTBcHPtke2Qcveg1TSjB#scrollTo=zyHbFlptx-dW) approximates the delay by its mean once the elapsed time reaches that mean. |
| Early habitability | The parameter u = √(10⁻¹⁰ × 0.99) is the median of [Cook’s log-uniform prior](https://colab.research.google.com/drive/1MVyf_Ljkc8OLWTBcHPtke2Qcveg1TSjB#scrollTo=VEga8CXiN807). [The logistic factor](https://colab.research.google.com/drive/1MVyf_Ljkc8OLWTBcHPtke2Qcveg1TSjB#scrollTo=bmtrlMVHMCkU) applies at emergence. After division by 0.99 it reaches one at [Cook’s reference age of 13.787 Gyr](https://colab.research.google.com/drive/1MVyf_Ljkc8OLWTBcHPtke2Qcveg1TSjB#scrollTo=H5T3fQHckqk7) and it stays at one thereafter. |

## Fixed-speed integration

Let $N$ be the Poisson number of would-be launches with mean $\mu$, and $K$ the actual count. Blocking can only remove launches, so $q^N \le q^K \le 1$ for $0\le q\le 1$. For each positive interval $(a,b]$ this gives

$$
e^{-\mu(1-b)}\frac{1-e^{-\mu(b-a)}}{\mu}
\le \int_a^b E[q^K]\,dq \le b-a .
$$

For Cook at $0 < \mu \le 100$, the [main analysis](analysis/fixed.py) and [standalone calculation](original/cook_grid/analyze.py) average the fixed-count simulations directly at every integration point. With $G_n(a,b)=E[\int_a^b q^K\,dq\mid N=n]$, they use

$$
\sum_{n=0}^{208} e^{-\mu}\frac{\mu^n}{n!}G_n(a,b).
$$

The first two terms use $K=N$. For larger counts, the calculation retains the separate one-launch contribution and the reached and unreached strata. The omitted Poisson probability is largest at μ = 100, where it is about 1.4 × 10⁻²¹. Using the fixed counts removes interpolation in μ over this range. Sampling uncertainty in the conditional probabilities remains. The change from the bounded interpolator moved every Cook headline by less than 0.00017 percentage points.

For Hanson’s shape the calculation pools the two archived fixed-count runs, each with a million histories at each count up to 42. It mixes these counts directly through μ = 10, where the omitted Poisson probability is below 10⁻¹⁴. The interpolator above 10 joins the measured mixture at 10 and regains its original values at the next simulation node. Olson uses its fixed-count runs through μ = 100.

Above μ = 100 the Cook calculation uses the original grid interpolator. For all three shapes, a second lower bound follows from the convexity of $q^K$ in $K$ at fixed positive $q$. With $m=E[K]$ from the [geometric survival integral](analysis/common.py), Jensen’s inequality gives

$$
\int_a^b E[q^K]\,dq \ge \int_a^b q^m\,dq
= \frac{b^{m+1}-a^{m+1}}{m+1}.
$$

Two upper bounds also constrain high quiet fractions. Write $s=1-q$. The first candidate always launches, so $K=0$ exactly when $N=0$. Taylor’s inequality for $(1-s)^K$ gives the second bound, using $K(K-1)\le N(N-1)$ and $E[N(N-1)]=\mu^2$.

$$
E[q^K] \le \min\left(1-(1-e^{-\mu})s,\quad 1-E[K]s+\tfrac12\mu^2 s^2\right).
$$

The [calculation](analysis/kernel_bounds.py) integrates each bound over the bin. Since $q^K$ is nondecreasing in $q$, the average likelihood in a bin cannot exceed the average in any later bin. Each upper bound on a bin average therefore also applies to all earlier bins.

At each μ the calculation saves the total across all q before applying any bounds. It clips the bin integrals to their bounds, then restores the original total by adjusting the bins that can still change in proportion to their weights. An infeasible total takes the nearest feasible value. If adjacent bin averages still decrease, the calculation pools them using their widths as weights (isotonic regression). This preserves the integral and respects the bounds. Above μ = 100 both abundance integrations divide each grid interval into four parts to resolve changes in which bounds apply. These constraints cannot recover missing rare histories.

Both joint tables [flag unresolved cells](analysis/joint_bins.py) and leave their probabilities blank. The same conservative reporting limits apply across shapes and priors. The [current Hanson plotting code](analysis/hanson_figures.py) skips those cells. The [published *q*–μ figures](SIMULATIONS.md#hanson-joint-posteriors) retain flat tiles for eight of them per panel.

| Positive q interval | First unresolved μ decade starts at | Reason |
| --- | ---: | --- |
| (0, 0.1] | 10 | Rare low launch counts |
| (0.1, 0.5] | 1,000 | Numerical resolution |
| (0.5, 0.9] | 10,000 | Numerical resolution |
| (0.9, 0.99] | 100,000,000 | Numerical resolution |

The log interpolation of bin fractions uses a positive floor of 10⁻³⁰⁰. For each of the last three rows the cutoff starts at the earliest decade in which changing the floor to 10⁻²⁵⁰ or 10⁻²⁰⁰ affected a reported cell in any shape at relative tolerance 10⁻⁸. This rule also hides numerical underflows in those tails. For Hanson, the correction to the launch-count approximation is held at its last fitted value once its baseline becomes too small to estimate the correction. The point mass at q = 0 always uses the analytic likelihood exp(−μ), which can round to zero.

The [tests](tests/test_mathematics.py) check the bin constraints, vary the interpolation floor and use a separate Poisson recurrence on both sides of the switch at μ = 100. The [verifier](analysis/verify.py) evaluates the Jensen bound using the launch-count integral for each bin, allowing a relative shortfall of 10⁻⁹ for roundoff. It checks that bin averages are nondecreasing and reconstructs each reported fixed-speed cell using the unbinned evidence for normalization. The Cook 24-point and 32-point integrations share the underlying simulations. Their reported joint cells must agree within relative tolerance 2 × 10⁻⁶. For p = 1 the allowed differences are 10⁻⁸ percentage points for the high-q and zero-q probabilities and 10⁻⁶ percentage points for occupancy, which uses different shell estimates.

The [Cook summary](replication_results/cook_fixed_p1.csv) also checks the high-q posterior without using the adjusted bins. The [standalone calculation](original/cook_grid/analyze.py) integrates $q^K$ separately over [0, 1] and [0, 0.9] from the same launch histories. Through μ = 100 it averages both integrals over the Poisson distribution of would-be launch counts. Above μ = 100 it interpolates each integral on a log scale. Subtracting the second integral from the first gives the continuous weight for $q \ge 0.9$. The denominator uses the first integral and the analytic likelihood at zero, each weighted by its prior mass. The column `independent_q_bin_closure` records the binned posterior minus this estimate in probability units. The verifier allows an absolute difference of 10⁻⁸ percentage points.

The frozen [Cook summary](reference/cook_fixed_p1.csv) and [plot data](reference/cook_fixed_joint.csv) use the earlier interpolation. To check the historical q and intrinsic non-expansion plots, the verifier reconstructs the bars before applying the bin constraints. Across 440 bars per shape, the largest [reconstruction differences](replication_results/verification.csv) are about 2.11 × 10⁻⁶ percentage points for [Olson](reference/olson_fixed_joint.csv) and 3.83 × 10⁻⁶ for Cook. Rounding the larger difference up gives a common tolerance of 4 × 10⁻⁶ percentage points. This measures agreement with the archived bars and says nothing about the sampling error of either estimate. The Cook summary tolerance is 10⁻⁷ in probability, except for the soft-cutoff high-q comparison, which allows 3 × 10⁻⁷.

### Checking the odds boost

At fixed abundance and speed, a uniform prior on $q$ gives the empty-sky likelihood

$$
\int_0^1 E[q^K]\,dq = E\left[\frac{1}{K+1}\right] \geq \frac{1}{E[K]+1}.
$$

The inequality follows from convexity. At $v=0.5c$, the [verifier](analysis/evidence_checks.py) computes $E[K]$ by integrating the probability that a would-be launch is unblocked over the past light cone. This calculation needs no sampled launch counts. The verifier integrates the lower bound with the same SIA and prior weights as the pure grabby likelihood $e^{-\mu}$, then divides the two integrals.

For uniform $p$, the numerical lower bounds and [estimated odds multipliers](replication_results/path_weights.csv) are as follows. The estimates use the ratio of the rows labeled `both` and `p_only`.

| Shape | Log-uniform lower bound | Estimate | Soft-cutoff lower bound | Estimate |
| --- | ---: | ---: | ---: | ---: |
| Hanson | 3,477.75 | 3,478.54 | 191.67 | 192.29 |
| Olson | 7,940.12 | 7,942.14 | 198.16 | 198.74 |
| Cook | 2,508.92 | 2,509.66 | 188.95 | 189.58 |

The inequality is exact. The displayed bounds depend on numerical quadrature. They concern the evidence for a uniform quiet fraction relative to $q=0$. A bound on the posterior probability of $q \geq 0.9$ would also require information about how the evidence is distributed across $q$.

## Rare-launch bounds

In [fixed_q_mu_joint.csv](replication_results/fixed_q_mu_joint.csv), the continuous bin 0 < *q* ≤ 0.1 is marked `unresolved=True` from μ = 10 onward. Its blank percentages represent missing estimates. The *q* = 0 atom has a separate, analytic likelihood. The same reporting rule applies to all three shapes as a precaution. The bounds below are specific to Hanson’s shape at *p* = 1 and *v* = 0.5.

For one successful launch, every other candidate must be reachable from that launch. Let ν be the normalized intensity of potential origins and B(x) the fraction reachable from x. The Poisson process gives P(K = 1) = μ ∫ exp[−μ(1 − B(x))] dν(x). These histories alone contribute 0.005 P(K = 1) to the integral over the first positive *q* bin. At μ = 100 the lowest count among the 100,000 retained histories was 31. Controlling the mean launch count cannot recover this missing tail.

The internal [quadrature weights](analysis/fixed.py) still enter the aggregate calculations. In each panel the weights omitted from the current plots sum to less than 0.000001 percentage points. This describes the numerical integration. A bound on the true probability requires a separate argument. The verification step recomputes that contribution before checking normalization.

Run `python -m analysis.rare_bin_bound` for [bounds using integer and rational arithmetic](analysis/rare_bin_bound.py). With prior A and log-uniform abundance, the posterior mass of **100 ≤ μ < 1,000 and 0 < q ≤ 0.1 exceeds 1.5 × 10⁻³⁸%**. The posterior mass of **100 ≤ μ ≤ 10¹⁰ and 0 < q ≤ 0.1 is below 0.00024%**.

Including the preceding decade, **all unresolved Hanson cells in 0 < q ≤ 0.1 together** carry less than 0.033% under prior A, 0.0033% under B and 0.00033% under C. These limits apply separately to each panel under either abundance prior. Holding the relative weights of the other cells fixed, [varying this first-bin mass from zero to these limits](tests/test_mathematics.py) leaves all six probabilities of *q* ≥ 90% unchanged at one decimal place. This check isolates the uncertainty in the first positive q bin. The separate numerical-resolution flags in other q bins carry no such guarantee.

- **Lower bound.** Restrict μ to [100, 101]. Until scale factor 0.4665, a central ball of radius 0.3 comoving Gly contains more than 3 × 10⁻¹² of the total intensity. A later region reachable from every such launch contains more than 0.59. Requiring exactly one candidate in the ball and all others in that region gives a probability of at least μ × 3 × 10⁻¹² × exp(−0.41μ). Integrate its *q* weight. In dμ units the total evidence is at most 1 + 0.01 × 10¹⁰ since every likelihood is at most one and the atom integrates to less than one.
- **Upper bounds.** Empty skies require every loud candidate in an early time interval to lie in the union of quiet candidates’ forward cones. Let F be the interval’s intensity fraction and B an upper bound on the fraction covered there by one quiet candidate. For each of N quiet candidates, adding B overestimates the union. With β = μ(1 − q) and λ = μq, averaging exp[−β(F − NB)] over N distributed as Poisson(λF) gives exp{F[−β + λ(exp(βB) − 1)]}. The true likelihood increases with *q*, so use *q* = 0.1. On each abundance interval choose an early interval with βB ≤ 1 and use exp(1) − 1 < 2.
- **Including 10 ≤ μ < 100.** Since E[qᴷ] is convex in *q*, its average on [0, 0.1] is at most the mean of its endpoint values. Use exp(−μ) at zero and the preceding bound at 0.1. For the denominator, the atom alone on 0.1 ≤ μ ≤ 10 contributes at least 0.99 × (exp(−0.1) − exp(−10)) > 0.891 in dμ units. The soft cutoff multiplies the integrand by a decreasing function, so it discounts the numerator at least as much as this denominator contribution. Priors B and C reduce the numerator by factors of 10 and 100 and increase the atom.

## Declining prior over q

The declining prior has density 2(1 − q) on [0, 1] and no point mass at zero. In the [figure](replication_results/figures/quiet_fraction_priors.png), the area above a threshold 1 − ε is a triangle of width ε and height 2ε. Its area is ε². Each additional nine divides this probability by 100. Under the uniform prior the area is ε, so each nine divides it by 10.

The [sampler](original/mixed_prior/decision_weights.py) multiplies the weight of each draw by 2(1 − q) before grouping draws into q intervals. We sum the weights of matching observers, those outside quiet territory and those with q ≥ 90%. Dividing the high-q sum by the total gives the high-q posterior. Subtracting the outside share from one gives the probability of being inside quiet territory.

With independent uniform priors over *p* and *v*, the [three shapes](replication_results/declining_q_prior.csv) give the following ranges under the declining prior.

| Prior over μ₀ | Posterior probability of q ≥ 90% | Probability of being inside quiet territory |
| --- | ---: | ---: |
| Log-uniform | 24–53% | 35–59% |
| Soft cutoff | 13–17% | 24–29% |

## Point masses at the extremes

For Hanson et al.’s shape at *v* = 0.5, give *p* a point mass of 0.1% at 0 and *q* a point mass of 0.1% at 1. Assume the two priors are independent and spread the remaining 99.9% of each uniformly over [0, 1]. The prior probability of at least one extreme is *s* = 1 − 0.999² = 0.1999%, counting the overlap once.

Either extreme guarantees empty skies, so its integrated SIA weight equals the prior mean of μ₀, denoted by *M*. Let *C* be the integrated weight when both *p* and *q* are uniform, calculated from the [fixed-speed launch histories](analysis/fixed.py). The posterior probability of at least one extreme is *sM* / [*sM* + (1 − *s*) × *C*]. It is **99.6%** for the log-uniform prior over μ₀ and **98.7%** for the soft-cutoff prior.

Run this command from the repository root to print both weights and the prior and posterior probabilities as CSV.

```sh
python analysis/point_masses.py
```

## What changes under FNC?

Full Non-indexical Conditioning (FNC) weights each scenario by the probability that at least one observer has our full set of memories ([Neal, 2006, sec. 2.3](https://arxiv.org/abs/math/0608592)). The essay assumes the same finite comoving volume in each scenario and neglects duplicate matches. It also assumes that each observer matching our stage, cosmic date and empty skies has the same probability ε of sharing the rest of our memories, regardless of scenario or location.

Let *N* be the number of observers matching the modeled evidence and *N*<sub>Q</sub> the number of these observers inside quiet territory. The [worked example](EXHIBITS.md#what-changes-under-fnc) uses fixed counts. The [simulation](README.md#how-a-history-becomes-a-probability) averages over expansion histories, so the SIA weights *W* and *W*<sub>Q</sub> are proportional to E[*N*] and E[*N*<sub>Q</sub>].

With duplicates negligible, the probability of at least one full match is approximately the expected number of full matches, ε E[*N*]. For a full match inside quiet territory, it is approximately ε E[*N*<sub>Q</sub>]. The common factor ε cancels when we normalize the scenario weights. It also cancels in the probability of being inside quiet territory because it multiplies both the prior-weighted sum of *W*<sub>Q</sub> and the prior-weighted sum of *W*. No separate simulation is needed.

## Why the single-point calculation applies to whole territories

The center of the circles in the [Appendix B animation](videos/README.md#two-rules-for-going-loud) could be **any location** in any territory. Every location broadcasts in all directions at the same cosmic date, and territories stay fixed in comoving coordinates. In this homogeneous cosmology, moving the center changes neither radius.

Let $R_c$ and $R$ be the remaining comoving distances light can travel at the start of signaling and at the proposed transition. For message speed $s$ and travel speed $v$ in units of $c$, the [timing calculation](original/appendix_b/timing.py) sets

$$
\frac{s(R_c-R)}{n} = vR.
$$

The left side is the radius within which a location has received messages ($n=1$) or replies ($n=2$, with immediate replies at the same speed). The right side is the limiting range of a trip starting at the transition.

Suppose a traveler setting out at the transition could reach point $y$ in one territory from point $x$ in another. Their separation must be less than $vR$ for the trip to finish in finite time. By the equality above, the original message from $x$ has already reached $y$ under the one-way rule. Under the two-way rule, a message from $y$ has already made the round trip via $x$.

So if **any part of one territory could still reach any part of another**, those very locations have already communicated. This holds for every pair of points simultaneously, whatever the sizes and shapes of the territories.

At any earlier date, a pair with a separation between the two radii could still make the trip while communication was incomplete. The table therefore gives the earliest date that works for every possible layout. Particular territories may satisfy the rule sooner. The calculation requires only local receipt. Relaying messages to a central location or having travelers meet halfway would be different criteria.

**Example.** Consider two spherical territories of radius 3 comoving Gly with centers 18 Gly apart. Their nearest points are 12 Gly apart. If signaling starts at 5.8 Gyr and both speeds equal $c$, the one-way transition occurs at 16.83 Gyr, when both ranges are 13.93 Gly. The nearest points have heard from each other, even though a message from either center would have to travel at least 15 Gly to reach the other territory.

Run `python -m unittest discover -s tests -p test_standalone.py -k appendix_b` to [check](tests/test_standalone.py) this example, a two-way case and all five rows of the table.

## Interpreting the numerical checks

- Near-zero cells in the fixed-parameter grids sometimes have only an upper estimate or bound. The regenerated Cook table includes [sampling errors for fixed-count estimates](SIMULATIONS.md#cook-point-weight-uncertainty). A blank point estimate can therefore carry information. Probabilities extremely close to one can round to exactly one in floating-point arithmetic. For rare occupancy cells, inspect the log probability of being outside or its bound.
- For 0.0001 ≤ q ≤ 0.01, both [extrapolations](OCCUPANCY.md#sensitivity-below-the-simulated-range) support near-unit occupancy at μ = 100 and 1,000. At μ = 10,000, [two extended simulations](OCCUPANCY.md#extended-runs-at-high-abundance) estimate the empty-sky probability directly at q = 0.0001. They give a pooled upper estimate of about 2.4 × 10⁻⁴⁶ for the probability of being outside quiet territory. The individual estimates differ substantially but both imply approximately 100% inside. These runs cover one value of μ and leave the prior-integrated posteriors unchanged.
- The separate high-abundance bound covers q ≥ 0.0001 at μ ≥ 50,000. At each of the seven high-abundance grid points, the verification script requires the upper bound on P(outside) to stay below 10⁻⁹ after adding the absolute change from finer quadrature to the log bound. The simulations at lower μ do not establish the result at every intermediate μ.
- The outcome categories partition the posterior separately in each figure. Conditional territory quantities have the same distribution under the uniform and A/B/C quiet priors because their continuous components have the same shape and the q = 0 atom cannot give quiet occupation.
- A launch date pooled over all unconditioned launches differs from the posterior distribution of the median launch date within a realized observer history. The latter uses the realized-history correction. The planetary frequencies use the unsuppressed abundance, whereas the territory statistics account for competition among expansionists.
- For Olson, the historical concluding-figure CSV includes two stellar-density conventions. The checks select its columns converted to 172,931 Milky Way equivalents per Gly³ for the affected panels. Small differences between the three-shape concluding figures and the later eight-shape figure can also arise from separate simulation estimates.
- The two Milky Way columns in [Cook’s launch statistics](replication_results/cook_launch_statistics.csv) retain the [original calculation’s](original/cook_grid/analyze.py) rounded stellar density of 173,000 Milky Way equivalents per comoving Gly³. This changes those conversions by about 0.04% compared with the 172,931.3 used for the full posterior. It has no effect on launch probabilities or SIA weights.
- The [numerical reference exports](reference/README.md) supply archive and independent-estimator comparisons. The astronomical rates, priors, spatial samples and quadrature supply the numbers in the result tables. The eight-shape table and Appendix A use the same 64-scramble Olson sample as the two posterior bar charts. For the other seven shapes, the table uses the archived evidence components. The seeded estimates in `eight_shape_occupancy_independent.csv` provide independent checks for these seven shapes. For Olson, the independent check comes from the 32-scramble `olson_full_outcomes.csv`.

For the Olson speed table, [benchmark_speed.csv](replication_results/benchmark_speed.csv) uses the spatial sampler at 0.1c and 0.9c, the dedicated fixed-speed integral at 0.5c, and full-posterior moments for the uniform-speed column. The [comparison by cell](replication_results/speed_estimators.csv) records each estimator and whether it uses independent samples.
