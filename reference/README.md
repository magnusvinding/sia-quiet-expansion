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
| Decision-date posteriors | [Original date-specific export](../original/decision_dates/quiet-expansion-by-date.csv) |

The historical exports retain their field names and units. In the mixed-prior export, `Proposed` denotes the prior with 50% at zero, 49% below 0.999 and 1% at or above 0.999. In the Olson full posterior, columns ending in `_at_172931` give the affected quantities using 172,931 Milky Way equivalents per comoving Gly³.

[The Cook grid](cook_grid.csv) preserves the original export, including blank standard errors for fixed-count strata. The [regenerated table](../replication_results/cook_point_weights.csv) adds the [relative Monte Carlo standard errors](../SIMULATIONS.md#cook-point-weight-uncertainty) for the 131 fixed-count rows that report a weight.
