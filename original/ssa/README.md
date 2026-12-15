# What changes under SSA?

The essay first takes observers in civilizations at our stage at our cosmic date as the reference class. Under the Self-Sampling Assumption (SSA), each scenario is weighted by the fraction of these observers who see empty skies. Here we use the soft-cutoff prior over μ₀ and independent uniform priors over the intrinsic probability of expansion *p* and speed *v*. The first column gives the prior probability that at least 90% of expansionists are quiet.

| Prior on *q* | Emergence shape | SSA P(*q* ≥ 90%) | SIA P(*q* ≥ 90%) | SSA P(inside quiet territory) | SIA P(inside quiet territory) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Uniform**<br>(P(*q* ≥ 90%) = 10%) | Hanson et al. | 15.9% | 99.05% | 11.5% | 98.82% |
| | Olson | 15.6% | 99.33% | 10.9% | 99.13% |
| | Cook | 15.9% | 98.97% | 11.4% | 98.72% |
| **A**<br>(P(*q* ≥ 90%) = 0.1%) | Hanson et al. | 0.198% | 70.2% | 0.144% | 70.1% |
| | Olson | 0.193% | 76.2% | 0.134% | 76.1% |
| | Cook | 0.198% | 68.4% | 0.142% | 68.2% |

With prior A, the probability that μ₀ ≤ 10 rises from 25% to about 93% under SSA for all three shapes. Switching to the log-uniform prior over μ₀ changes each **SSA** value in the table by less than 0.01 percentage points. The two SIA columns use the corresponding four-parameter results for the same shapes and priors. [Table at full precision](../../replication_results/ssa_comparison.csv) · [SSA estimates and numerical errors](results.csv) · [SIA source table](../../replication_results/full_headlines.csv)

## SSA across cosmic dates

When the reference class includes observers at our stage across cosmic dates, our date becomes part of the evidence. Each scenario is weighted by the fraction of those observers who both arise around our date and see empty skies. The calculation assumes that quiet expansion leaves emergence rates unchanged throughout the period considered.

| Emergence shape | `reference` in [results.csv](results.csv) | P(*q* ≥ 90%), uniform *q* | P(inside), uniform *q* | P(*q* ≥ 90%), prior A | P(inside), prior A |
| --- | --- | ---: | ---: | ---: | ---: |
| Olson | `all_dates` | 15.3% | 10.4% | 0.19% | 0.13% |
| Cook | `all_dates` | 11.7% | 9.6% | 0.074% | 0.06% |
| Hanson et al. | `through_20_Gyr` | 12.2% | 10.2% | 0.070% | 0.059% |
| Hanson et al. | `through_50_Gyr` | 3.7% | 3.3% | 0.00012% | 0.00011% |

For each shape and reference class, select `speed = uniform`, `p_prior = uniform`, `mu0_prior = Soft cutoff` and `q_prior = Uniform` or `A`. The columns `q_ge_0.9` and `inside_quiet` give the two probabilities in percent. “Inside” means inside quiet territory.

The Olson and Cook time integrals extend to 240 Gyr and are checked at 320 Gyr. The growing Hanson power law requires a chosen endpoint, so its two illustrative runs end at 20 and 50 Gyr. The cross-date evidence columns omit the common date-density factor for each shape and horizon and are suitable for comparisons within that shape and horizon.

## Reproduce the calculation

From the repository root, install the [pinned Python requirements](../../requirements.txt). The standard command rebuilds the comparison from the saved evidence, alongside the other essay tables.

```sh
python reproduce.py
```

To generate fresh SSA estimates and run the independent checks, use Python 3.12 and a C++17 compiler. Set `CXX` to choose a compiler. Each command builds its own temporary geometry and binaries.

```sh
python original/ssa/run.py
python original/ssa/validate.py
```

The commands write `fresh/ssa/results.csv` and `fresh/ssa/validation.json`. Both accept `--output PATH`. The full simulation uses 64 independently scrambled Sobol batches of 131,072 draws per shape and speed choice. To locate the same-date rows in the [224-row output](results.csv), use the same filters as above with `reference = our_date`. Probability columns are percentages and their `_se` columns give estimated sampling errors in percentage points. Those errors exclude interpolation, quadrature and the choice of time horizon.

## Same-date SSA likelihood

Write μ = *p*μ₀ for the number of potential launches expected in our past light cone before expansionist interference. Let *K* count the actual launches in that cone and let *J* equal one if a front reaches our location. With expansion histories sampled before assigning quiet or grabby labels, the two joint weights per potential observer are

```text
F       = E[q^K]
Finside = E[q^K J]
```

The fraction of locations unclaimed today is exp(−μv³). At a claimed location, the first owner is quiet with probability *q*. Quiet ownership leaves the emergence rate of civilizations at our stage unchanged, and grabby ownership suppresses it. In a large comoving volume with equal observer yield per such civilization, the fraction of potential stage observers who actually arise today is therefore

```text
D = q + (1 − q) exp(−μv³).
```

At fixed model parameters, the SSA likelihood for empty skies is *F/D*. The joint likelihood for empty skies and being inside quiet territory is *Finside/D*. For each parameter prior, integrate the joint likelihood and divide by the integrated empty-sky likelihood. For P(*q* ≥ 90%), restrict the numerator to *q* ≥ 0.9. The point mass at *q* = 0 has empty-sky likelihood exp[−μ(1 − v³)] and contributes zero to both posterior numerators.

In [run.py](run.py), `sample_batch` evaluates the positive-*q* integrals using the shared [spatial sampler](../../model/spatial.hpp). `atom_sky` handles *q* = 0 separately, and `mixture_metrics` combines the two branches with their prior weights. The [table calculation](../../analysis/archived.py) uses the saved branch evidence and the matching SIA results to rebuild the six rows above.

## Independent checks and supplementary runs

[validate.py](validate.py) integrates the all-grabby likelihood directly over the original abundance and speed priors. It also checks SIA and same-date SSA for Hanson, Olson and Cook. The [independent geometry calculation](forward_geometry.py) integrates each emergence curve in cosmic time and checks the present age and the conversion from emergence rate to μ. The [forward simulation](forward_check.cpp) then generates every potential origin in the light cone and tests whether an earlier front blocked it.

The comparison uses a log-uniform prior on μ₀ and independent uniform priors on *p*, *q* and *v*. It restricts the integrals to μ = *p*μ₀ ≤ 30 so that generating every launch is practical. For each shape and assumption it checks the empty-sky evidence and its joint weights with *q* ≥ 0.9 and with being inside quiet territory. This tests the numerical methods over that range. The full posteriors also depend on larger μ, and both methods use the same physical assumptions.

Each pair of estimates uses the same abundance and speed draws and separate simulation seeds. The script estimates the standard error of each difference from 24 independently scrambled batches of 65,536 draws. A discrepancy of 4.5 or more standard errors fails the check. In `fresh/ssa/validation.json`, `forward_check_*` gives the SSA results and `sia_forward_check_*` gives the SIA results. The [earlier validation report](validation.json) records the original Hanson SSA check.

At *v* = 0.5 the script also generates 2,048 complete histories per shape at μ = 1,000 and 128 at μ = 100,000. The first few launches can block many later ones, so the inverse distribution of launch dates uses more closely spaced probabilities near both ends. The `high_mu_half_speed_*` entries compare the simulated mean launch count with its geometric expectation. For each history, integrating *q*ᴷ over uniform *q* gives 1/(*K* + 1). The script compares the average of these values with the [fixed-speed grid](../../analysis/fixed.py) and a fresh [spatial estimate](../../model/spatial.hpp) from 32 batches of 8,192 stratified draws.

These comparisons use the same 4.5 standard error threshold. For the stored grid the check measures differences in units of the forward simulation's standard error, treating the grid as a fixed reference. For the fresh estimate it combines the two independent standard errors in quadrature. These six points leave other speeds, individual rare values of *q* and the full high-abundance posterior untested by the forward simulation.

For across-date runs we tabulate log survival against log₁₀(μv³) at 4,641 knots and use cubic splines. The same-date case uses its exact exponential. At every midpoint of the four across-date grids we compare the spline with direct integration using the original time mesh. The largest relative discrepancy in survival was 1.7 × 10⁻¹⁰. Doubling both integration orders for the all-grabby branch changed each component by less than 6 × 10⁻¹² of its evidence. These checks isolate different numerical effects. Extending the Olson and Cook horizon from 240 to 320 Gyr with a finer time mesh is a separate test.

The full output also covers priors B and C, fixed *p* = 1 and fixed *v* = 0.5.
