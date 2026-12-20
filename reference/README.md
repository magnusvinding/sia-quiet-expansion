# Numerical reference data

These are machine-readable exports from earlier calculations. The verification code compares them with regenerated quantities. Additional original inputs and run-specific exports are in [original/](../original/). The [verification report](../replication_results/verification.csv) gives the tolerance units, number of comparisons and maximum difference for each calculation.

| Calculation | Reference files |
| --- | --- |
| Conditional territory distributions across eight shapes | [Quantiles](eight_shape_quantiles.csv) |
| Hanson fixed-abundance weights, bounds and quiet occupation | [Production tables](hanson_tables.json) and [stratified occupation estimates](hanson_occupancy.json) |
| Hanson expansion speeds and outcomes | [Speed estimates](hanson_speed.csv), [joint distribution of q and speed](hanson_qv.csv), [speed marginal](hanson_speed_marginal.csv) and [own expansion](hanson_own_expansion.csv) |
| Olson point weights and posteriors | [Launch grid](olson_grid.csv), [fixed-speed joint distribution](olson_fixed_joint.csv) and [full posterior](olson_full.csv) |
| Cook point weights and posteriors | [Launch grid](cook_grid.csv), [fixed-p posterior](cook_fixed_p1.csv), [fixed-speed joint distribution](cook_fixed_joint.csv), [speed estimates](cook_speed.csv) and [full posterior](cook_full.csv) |
| Three-shape posteriors and the alternative q prior | [Original mixed-prior export](mixed_prior_and_selection.csv) |
| Uniform and declining priors over q | [Original estimates](declining_q_prior.csv) from summing weights directly over the same draws. The replay sums within three q intervals first. Both use the same seeds. |
| Decision-date posteriors | [Original date-specific export](../original/decision_dates/quiet-expansion-by-date.csv) |

The historical exports retain their field names and units. In the mixed-prior export, `Proposed` denotes the prior with 50% at zero, 49% below 0.999 and 1% at or above 0.999. In the Olson full posterior, columns ending in `_at_172931` give the affected quantities using 172,931 Milky Way equivalents per comoving Gly³.

[The Cook grid](cook_grid.csv) preserves the original export, including blank standard errors for fixed-count strata. The [regenerated table](../replication_results/cook_point_weights.csv) adds the [relative Monte Carlo standard errors](../SIMULATIONS.md#cook-point-weight-uncertainty) for the 131 fixed-count rows that report a weight.

## What the verifier checks

`python reproduce.py` checks the freshly generated tables. `python reproduce.py --verify-only` checks the bundled tables. The [verification report](../replication_results/verification.csv) lists each comparison and its largest absolute difference. The [summary](../replication_results/verification_summary.csv) groups the 35,795 numerical comparisons by purpose.

| Purpose | Values checked |
| --- | ---: |
| Reproduce archived values or runs with the original seeds | 24,709 |
| Reconstruct individual fixed-speed joint cells | 5,744 |
| Check consistency across tables or integration methods | 2,170 |
| Test analytic bounds, identities and normalization | 2,916 |
| Compare independent estimators | 256 |

Verification checks the [columns and data types](../analysis/table_columns.json), row counts and unique keys in all [53 scientific CSVs](../analysis/scientific_outputs.txt). The numerical checks cover selected quantities, including headline probabilities, the four paths to empty skies, all 96 speed estimates and all 144 conditional percentiles.

Separately, 16,275 range checks require every reported probability in 50 percentage columns to lie between 0 and 100. A value can pass a range check and still be wrong. The verifier lists tables with only range checks and those with no numerical checks. The [numerical report](../replication_results/verification.csv) includes all 58 values from the [worked examples](../CALCULATIONS.md#worked-examples).

### Independent checks and shared inputs

The verifier checks both front speeds from 5 Gyr to the present by integrating 1/a in cosmic time and computing the distances without cosmic expansion. It also checks the six [decision-date curves](../replication_results/decision_dates_dense.csv) against their evidence weights and compares all 30 shared probabilities with the [original calculation](../replication_results/decision_dates.csv) to within 0.000001 percentage points. The simulations share seeds, so this agreement checks reproducibility.

The [evidence checks](../analysis/evidence_checks.py) recompute absolute planetary frequencies and the intrinsic-only posterior by separate integrals. They also [bound the odds boost for quiet expansion](../CALCULATIONS.md#checking-the-odds-boost) from expected launch counts alone. The verifier checks the matched-fraction comparison against the archived quiet weights and a separate integral for intrinsic non-expansion. It tests all 192 conditional territory percentiles against their spatial histograms.

In each of 112 outcome panels, the probability of being inside quiet territory must equal the sum of two probabilities. We either live inside and would never have expanded, or live inside and were prevented from expanding. The verifier also checks the split between the last two explanations. Given that no one launched, the probability of there being no other civilization is E[μ₀ exp(−μ₀)] / E[1 − exp(−μ₀)] under uniform p. This depends only on the abundance prior. Swapping the two explanations preserves the panel total but violates this identity.

For the [joint speed and quiet-fraction estimates](../SIMULATIONS.md#reading-the-joint-speed-and-quiet-fraction-estimates), the verifier checks the total and the high-q marginal of each of the 64 panels. It also recomputes all 7,040 probabilities, standard errors and bound flags from the saved cells, using their sum for normalization. These 21,120 comparisons use the same draws as the estimates, so they check the calculation without independently measuring its accuracy.

For a separate [forward simulation](../original/ssa/README.md#independent-checks-and-supplementary-runs), run `python original/ssa/validate.py` with a C++17 compiler available. For Hanson, Olson and Cook it generates every potential launch and compares SIA and same-date SSA estimates with the main spatial sampler over μ ≤ 30. At μ = 1,000 and 100,000 it also checks the mean launch count and the empty-sky probability averaged over uniform *q* at speed 0.5*c*.

The tests cover the point-mass example, all five Appendix B rows and the cosmological-constant interval and figure. CI also renders and checks all figures from `reproduce.py --figures`. The Windows job runs the full replay with Python UTF-8 mode disabled and verifies the bundled results. It also checks native samplers on small inputs, tests replacement of spatial samples and renders a three-shape surface. The [small-q check](../OCCUPANCY.md#extended-runs-at-high-abundance) compares two extrapolations with simulations extending to q = 0.0001 at μ = 10,000.

### Fixed-speed tables

The joint-cell checks reconstruct 2,328 reported q–μ entries and 2,640 q–intrinsic non-expansion entries from their parameter intervals and launch kernels. They also compare all 776 reported Cook entries from the separate 24-point integration with the 32-point calculation. Both integrations share the launch histories. The verifier checks all eight Cook high-q probabilities against a [separate calculation using the full and low-q integrals](../CALCULATIONS.md#fixed-speed-integration). For each shape it checks the Jensen lower bound, both upper bounds and the ordering of adjacent bin averages across all abundance integration points. The historical Hanson half-speed comparison replays its original grid integration. The current benchmark uses the fixed-count calculation described above.

In the [fixed-speed joint table](../replication_results/fixed_q_mu_joint.csv) and [separate Cook export](../replication_results/cook_p1_joint.csv), a blank value with `unresolved=True` marks a bin vulnerable to rare unsampled launch histories or the numerical floor used for interpolation. See [fixed-speed integration](../CALCULATIONS.md#fixed-speed-integration) for the reporting thresholds and [rare-launch bounds](../CALCULATIONS.md#rare-launch-bounds) for the first positive q bin.

### Comparing every cell

The separate command `python analysis/compare_results.py reproduced` compares every cell in all 53 tables with the published results. It rejects comparisons against the same directory or files linked to the published copies. GitHub Actions runs this comparison on Linux and Windows. It matches rows by key and allows for floating-point roundoff. Even very small nonzero probabilities must remain nonzero. In [speed_estimators.csv](../replication_results/speed_estimators.csv), subtracting two nearly equal percentages can amplify relative roundoff. For the difference between separate estimates, the comparison also allows an absolute error of 10⁻¹² percentage points. When both columns use the same estimate, their difference must be exactly zero. The same 10⁻¹² percentage point allowance applies to `batch_SE_pp` in the dense date table because the jackknife subtracts nearly identical percentages.
