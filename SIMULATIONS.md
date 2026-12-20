# Running the simulations

`python reproduce.py` is the short replay. It integrates priors, computes probabilities and quantiles, and runs the numerical checks using the included data. This guide covers regenerating the expensive inputs.

**Use a separate copy for production runs.** Several historical scripts under `original/` replace inputs that the short replay reads. Interrupting a run can leave those files incomplete. From the root of a Git checkout, create and enter a separate copy of the current commit with

```sh
git worktree add --detach ../sia-production HEAD && cd ../sia-production
```

If you downloaded a ZIP, extract it a second time into a new directory. Keep the first copy for comparison.

The native samplers require a C++17 compiler. The fast spatial, full-posterior and mixed-prior wrappers accept `g++`, `clang++` or `c++`, or the executable selected through `CXX`. The original Hanson production programs and the decision-date sampler also use OpenMP. The shell examples assume Linux and GNU C++.

## Computing requirements

These sample runs used Linux on an AMD EPYC 9V45, Python 3.12, the pinned dependencies and GNU C++ 14. They exclude installation, figures and the space for the source checkout. Peak memory sums the resident sizes of the process and its children, so shared pages can count more than once. Working space includes temporary files and outputs. The measurements were sampled at intervals of about 0.15 seconds.

| Calculation | Wall time | Peak memory | Working space |
| --- | ---: | ---: | ---: |
| Default replay | 28 s | 381 MiB | 64 MiB |
| Replay including `--resimulate-spatial` | 37 s | 457 MiB | 66 MiB |
| Cook fixed-speed grid, `run.py` | 64 s | 255 MiB | 15 MiB |
| Olson fixed-speed grid, `run_all.py` | 121 s | 157 MiB | 28 MiB |

These timings predate the dense decision-date calculation. Its three compressed files add about 11.3 MiB to the temporary copy. The full set of tables now occupies about 2 MiB. The grid rows cover all 53 abundance values and the fixed-count samples with eight workers, starting with empty run directories. They exclude lookup preparation, compilation and the separate follow-up calculations below. Timings depend on CPU availability and the number of workers.

The Hanson production sequence is longer. Its initial ordinary and first-origin simulations alone took about two minutes and produced over 670 MiB of histories. Summarizing those histories used about 275 MiB of RAM. Allow additional time and space for the tempered runs, high-abundance extensions and supplementary grid. For the full posterior, each raw draw contains 11 eight-byte values. This amounts to 88 MiB per Hanson or Olson run and 1,408 MiB for Cook at the budgets below, before intermediate files. Allow several GiB of free space for those jobs.

## Source layout

Keep the directory structure intact when building from source. The active [analysis scripts](analysis/) reuse the [Hanson likelihood](original/hanson_grid/analysis/likelihood_core.py), conditional quantiles and several historical grid calculations under `original/`. The spatial and grid drivers include [probe.hpp](model/probe.hpp), [spatial.hpp](model/spatial.hpp) and [grid.hpp](model/grid.hpp) from the checkout. The [shared sampling header](model/sampling.hpp) defines the random number generator and squared-distance helper. The full-posterior wrappers compile the sources by path and stage inputs in the run directory. The probe, spatial and grid executables also accept an optional final input directory. By default they read inputs from the working directory. The Hanson production scripts also honor `CXX` and need an OpenMP-capable compiler.

The grid simulator and the Hanson `simulate_fast`, `simulate_tree` and `simulate_outside` drivers use [sample_output.hpp](model/sample_output.hpp). They write to a temporary file in the output directory and replace the requested file only after the new file closes successfully. The grid simulator uses the native container size for event indices. The binary format retains signed 32-bit records, encoding a reached observer as K and an unreached one as −1 − K. A count above 2³¹ − 1 aborts the run before replacement.

Some historical directories retain local copies of the Cook rate model or the Hanson sampler. Compile the Hanson drivers in the checkout so they can include the shared output header. [Tests](tests/test_standalone.py) check the copies that are intended to match. The [source tree before this cleanup](https://github.com/magnusvinding/sia-quiet-expansion/tree/679b71073609602cbcdddbe65fe9a3d7382bffb7) preserves the earlier layout. The earlier inputs and numerical reference exports remain available alongside the [extended Hanson histories](data/hanson_small_q/).

## Self-Sampling Assumption

Run these commands from the repository root to regenerate the SSA estimates and compare them with the archived rows. The middle command also runs a [separate forward simulation](original/ssa/README.md#independent-checks-and-supplementary-runs) for all three benchmark shapes. It checks SIA and same-date SSA over μ ≤ 30 and tests the fixed-speed calculation at μ = 1,000 and 100,000. The [SSA guide](original/ssa/) gives the likelihood, parameter choices and six-row comparison with SIA.

```sh
python original/ssa/run.py
python original/ssa/validate.py
python tests/check_ssa.py fresh/ssa/results.csv
```

## Eight-shape estimates and independent speed calculations

For an end-to-end rerun of the three fast benchmark samples and the prior integrations, use `python reproduce.py --resimulate-spatial --out resampled`. New samples record their calculation and emergence shape. For older archives without these labels, the spatial and eight-shape summaries require a SHA-256 match to the bundled file for that shape. Regenerate any other unlabeled caches with `--simulate`. After the identity check, scientific array names, dimensions, data types and non-floating values must match exactly. Each floating-point value must be finite and differ from its reference by at most 10⁻⁹ times the absolute reference value plus 10⁻¹² times the largest absolute value in that reference array. The absolute allowance accommodates rounding in nearly empty bins. A failed comparison stops the run before integration.

The three analysis scripts below require an explicit `--cache` outside `data/`, `replication_results/` and the original Cook archive in `original/full_posterior/` when using `--simulate`. Without `--simulate`, they read the bundled data by default. These scripts and `analysis/fixed.py` write replayed tables under `reproduced/` unless you specify `--out`.

To generate and analyze the complete eight-shape caches on your own toolchain, run the following from the repository root. These commands write fresh samples to the specified directories and summarize them without comparing their bit patterns to the reference.

```sh
python analysis/eight_shapes.py --simulate --cache fresh/eight_shapes --workers 4
python analysis/eight_shapes.py --cache fresh/eight_shapes --out fresh/tables
python analysis/spatial.py --simulate --cache fresh/spatial --batches 32 --power 15 --workers 4
python analysis/spatial.py --cache fresh/spatial --out fresh/tables
```

The first command repeats the original eight-shape median run with 64 scrambles, 131,072 samples per scramble and starting index 4400. The medians are recovered from weighted empirical distributions. The same draws provide the primary Olson evidence for both [posterior charts](#full-sia-posterior-figures) and the occupancy table. For the other seven shapes they provide an independent estimate of the evidence in the occupancy workbook. The second sampler provides an independent check on the eight shapes and the three fixed speeds for the benchmark shapes. Subsetting `--shapes` is supported for sampling. Summarizing a new cache expects all eight shape files.

The model geometry is computed in [model/geometry.py](model/geometry.py). The importance sampler in [model/spatial.hpp](model/spatial.hpp) uses causal first arrivals, importance weights, analytic void terms and geometry lookups. The low-abundance launch-count simulators in the benchmark directories provide separate checks. Files under `data/spatial/` and `data/eight_shapes/` contain the retained per-scramble moments and binned weights used by the short replay.

### Reading the joint speed and quiet-fraction estimates

The [supplementary eight-shape table](replication_results/speed_q_joint.csv) reports raw Monte Carlo estimates. In the narrowest bins near q = 1, a few draws can dominate a cell. Use the [speed comparison](replication_results/speed_comparison.csv) for the total probability of q ≥ 0.9. The [Hanson figure](#hanson-joint-posteriors) uses a separate integration.

- `mc_se_percentage_points` estimates sampling error by leaving out one of the 32 independent scrambles at a time. Each omission changes both the cell weight and the total used to normalize it. The q = 0 atom has an exact weight, but its normalized probability can still vary. A standalone run with one scramble leaves this column blank.
- `exceeds_evidence_bound` flags a cell whose estimated weight before normalization exceeds the model's upper bound. With continuous prior mass ε, bin width Δq and speed width 0.1, the weight is at most 0.1 ε Δq E[μ₀] because the probability of empty skies cannot exceed one. The flag allows a relative rounding tolerance of 10⁻¹⁰ and excludes the separate atom.

Treat flagged cells as unresolved. For example, the Olson run with log-uniform μ₀ and uniform q flags the bin from 0.8c to 0.9c and q ≥ 0.9999999. Its estimate is 0.0450% with a standard error of 0.0072 percentage points. The table keeps these estimates so that summing cells recovers the original marginals. Check the standard errors even for unflagged cells.

## Full observer-conditioned results

To rebuild the three `*_conditional_full.csv` files from the included runs, use `python reproduce.py`. For panels 1, 4, 5, 6, 7 and 8, the [exporter](analysis/rebuild_full.py) reads the 5th, 50th and 95th percentiles saved in each run’s `summary.npz` ([Hanson](data/full/hanson/), [Olson](data/full/olson/), [Cook](original/full_posterior/)). As in the [original export](original/full_posterior/export_results.py), only panels 2 and 3 use the second-stage estimates from realized histories. Verification checks 108 percentiles against the stored values and recomputes the other 36 from the realized launch histories. These checks cover all eight panels for each shape and both abundance priors.

The age histograms in panels 4 and 6 have different upper limits across runs. Reinterpreting an older histogram with another run’s limits rescales all three percentiles. Fresh runs save the upper limit in `geometry.npz` as `age_max_gyr`. It is the larger of 8.8 Gyr and the time since the start of the emergence curve plus 0.020 Gyr for Hanson and Olson or 0.005 Gyr for Cook.

These commands regenerate the three full-posterior runs with the sample budgets used for the distributed cache. Each one needs a new shape subdirectory under `--cache`. All three can share the same parent. The wrapper validates each run in a temporary directory, then renames that directory to publish the complete set of tables, its cache files and a manifest together. If you omit `--out` during simulation, the tables go alongside the new cache files in the shape’s subdirectory.

```sh
python analysis/rebuild_full.py hanson --simulate --batches 32 --power 15 --direct-batches 32 --direct-power 4 --cache fresh/full --out fresh/tables
python analysis/rebuild_full.py olson --simulate --batches 32 --power 15 --direct-batches 12 --direct-power 3 --cache fresh/full --out fresh/tables
python analysis/rebuild_full.py cook --simulate --batches 128 --power 17 --direct-batches 32 --direct-power 4 --cache fresh/full --out fresh/tables
```

To replay the new Cook run, use `python analysis/rebuild_full.py cook --cache fresh/full --out fresh/tables`. The script prints the directory it reads. With an explicit `--cache`, replay requires the four core files in the chosen shape’s subdirectory and stops if any are missing. Omit `--cache` to use the default location, which falls back to the original Cook archive when `data/full/cook/` is absent.

New runs record the model, sample budgets, seeds and SHA-256 hashes of the source files, sampler inputs and all replay files in `manifest.json`. Source hashes use repository-relative paths and normalize CRLF line endings to LF. For the staged `rates.py`, the manifest names the selected shape’s source and hashes the copy used by the run. A separate `--out` directory is updated only after the new cache has been published. Replay checks the model, the recorded batch and replicate counts and the file hashes. It also checks the geometry against the requested emergence curve, the proposal schedule against the summary, and each realized history against the schedule. These last checks also apply to older four-file caches without a manifest. Only explicitly scheduled zero-weight proposals can lack a realized history.

The Cook line uses the original full-resolution budget. These jobs can write several GB of intermediate draws. To keep them, supply `--work` followed by a new directory separate from the shape cache. For example, use `--work fresh/work/cook` with `--cache fresh/full`. For manual reruns in a retained directory, run `run_posterior.py` before `summarize.py` to write the current batch list in `draws/schedule.json`. A summary can be reused only when its input batch and analysis settings still match. The posterior outcomes come from weighted sampling moments. For launch counts in our past light cone and the median launch time in a history, the second stage samples realized histories around the candidate quantiles. Host age, arrival age and origin distance use the first expansion to reach the observer.

### Realized launch counts and dates

Panels 2 and 3 need the distribution of realized histories. A mean launch count or a rate-based median date is only a proxy. The [second stage](original/full_posterior/correct_quantiles.py) starts with the proxy CDF and adds the weighted difference between two indicators. For an integer count $k$ the difference is $1_{K\le k}-1_{m\le k+1/2}$, where $K$ is the realized count and $m$ its conditional mean. For dates the thresholds coincide. The correction is signed. With finite samples its cumulative sum can cross the same probability several times.

The [inversion](original/full_posterior/quantile_inversion.py) fits a nondecreasing CDF by weighted least squares and clips it to [0, 1]. It reports the first crossing of the requested probability. Each count window is centered on the uncorrected quantile $a$, with radius $\max(16,8\sqrt a)$ and one value per integer. Date windows extend 0.045 Gyr on each side. Their grid includes both sides of each empirical jump, the histogram knots and 4,097 equally spaced points. Each segment contributes half its length at each end. If a small run lacks a crossing, the code widens the window. All distributed estimates and their splits fit in the initial windows. Halving and doubling the window kept all 18 count estimates fixed and moved date estimates by at most 1.7 × 10⁻⁸ Gyr.

The Olson command above adds two independently scrambled supplements for each prior’s 95th count percentile. Each uses 12 groups of 512 proposals. Three quarters of the speed proposal is uniform in $v^3$ up to 0.18 and the rest is uniform over the entire unit interval. The [focused runs](data/full/olson/tail_draws.txt) use the original Student-t scale in log exposure. The [broader runs](data/full/olson/broad_draws.txt) use four times that scale. Of 24,576 additional proposals, 15,438 were within the abundance range. The others have zero weight and stay in the average. The pooled estimator weights each proposal density in proportion to its scheduled sample count, including the original twelve proposal groups. The archived draw IDs identify the seeds and parameters generated by `tail_jobs`. The timing column has no statistical role.

| Olson 95th percentile | Focused only | Broad only | Positive weights | Pooled | Approx. combined sampling SE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Log-uniform | 78,078 | 78,060 | 78,079 | 78,078 | 71 |
| Soft cutoff | 56,029 | 56,109 | 56,129 | 56,080 | 74 |

The positive-weight check uses the broad sample. It divides the proxy window into cells of width $\sqrt a$ and distributes each cell’s proxy probability over its realized counts using normalized positive weights. It retains the proxy mass outside the window on its original side. The table uses a radius of $8\sqrt a$. The [diagnostics](reference/realized_quantiles.csv) include radii of 4 and 12 as well. This check shares the proxy histogram and broad draws with the pooled estimate. It is a sensitivity test. The focused and broad samples have independent second-stage seeds.

For each shape, replay with `--work` pointing to a new directory to retain `realized_quantiles.csv`. The [reference file](reference/realized_quantiles.csv) combines these outputs. Metric 1 is the count and metric 2 is the median date in Gyr. The error columns concern simulation precision.

- `proxy_SE` describes the original uncorrected quantile. The corrected estimate has two separate jackknife errors. We omit each of eight equal-sized groups of first-stage scrambles, refit the CDF and recompute the normalization for `histogram_SE`. We omit each complete second-stage replicate and refit for `correction_SE`.
- `combined_SE` adds those two variance estimates and takes the square root. It is approximate. It holds the proposal targets fixed, omits higher-order interactions and can be unstable for discrete percentiles. A zero component can mean all deletion estimates fell on one integer. The even and odd splits and the alternative windows provide additional checks.
- `crossing_histories` counts nonzero indicator differences at the proxy threshold. Histories have unequal weights, so this count is not an effective sample size.

The archived first-stage runs were regenerated to save local cumulative masses for the eight groups in `proxy_groups.npz`. The moments, histograms, percentiles and original percentile errors matched exactly for all three shapes. Fresh runs save these groups when the batch count is a multiple of eight. Older four-file caches can still be replayed without these diagnostics. The original Cook date export predates the monotone fit. Verification compares that export to its archived estimates and checks all current corrected percentiles separately against a fresh inversion and the recorded fits.

The [standalone Cook export](original/full_posterior/export_results.py) uses `combined_SE` for the corrected launch counts and dates in panels 2 and 3. Under the log-uniform prior, the 95th percentile is 427,894 launches, with an approximate Monte Carlo standard error of 114.74 launches. If the eight equal-sized groups are unavailable, the combined errors are blank. When a retained run changes to a batch count that is not divisible by eight, the summarizer moves the old groups to `intermediates/previous_proxy_groups.npz`.

The [Cook validation script](original/full_posterior/replicate.sh) writes its results in place. To regenerate `Cook-full-SIA-posterior.csv` while preserving the original exports, run it in a fresh copy from the repository root.

```sh
(
  set -e
  mkdir -p fresh
  work=$(mktemp -d fresh/cook-export.XXXXXXXX)
  cp -R original/full_posterior/. "$work/"
  bash "$work/replicate.sh" retained
  echo "$work/Cook-full-SIA-posterior.csv"
)
```

## Decision dates at 199 cosmic ages

Run `python reproduce.py --figures` to produce `reproduced/figures/decision_dates.png`. The two panels show the SIA posterior probability that *q* ≥ 90% given empty skies and a successful independent launch. We use independent uniform priors over *q*, *p* and *v*. The likelihood includes the probability *p* of launching. The prior over μ₀ refers to today's past light cone in both panels. At each earlier age we rescale its mean by the ratio of that cone's exposure to today's for the same emergence shape.

The six curves connect [1,194 calculated values](replication_results/decision_dates_dense.csv) with straight segments. From 5.1 Gyr the spacing is 20 Myr to 7 Gyr, 40 Myr to 8 Gyr, 50 Myr to 10 Gyr and 100 Myr to 13.7 Gyr. The last point uses the calculated present age of 13.79069 Gyr. The [five-date calculation](replication_results/decision_dates.csv) checks the values at 5.5, 6, 8 and 10 Gyr and today.

For a given shape and date, the ratio of past light-cone exposures is the same under both abundance priors. It increases with cosmic age. Verification checks both properties to catch mislabeled dates, even when the weights still give the reported posterior.

The [sampler](original/decision_dates/dense/histories.cpp) conditions on the launch site being unreached. With *n* candidates the probability of this event at speed *v* is (1 − *v*³)ⁿ. Given this event and uniform *v*, the distribution of *v*³ is Beta(1/3, *n* + 1). The sampler draws the candidates in the remaining shell. For *K* successful launches, the integrals of *q*ᴷ over all *q* and below 0.9 are $1/(K+1)$ and $0.9^{K+1}/(K+1)$, respectively.

Each [shape archive](original/decision_dates/dense/) contains the dates, exposure ratios, counts, batch sizes, two simulation correction sums per batch and the [abundance quadrature](original/decision_dates/dense/weights.py) integrated against the cubic interpolation terms. The [replay](original/decision_dates/dense/replay.py) checks the schedule and fits the corrections in log(1 + *n*) for the full sample and each of 36 batch deletions. The analytic tail replaces the simulated correction gradually from *n* = 4,800 to 9,600. Multiplying `high_q_weight / total_weight` by 100 recovers `posterior_percent`. The jackknife error `batch_SE_pp` measures sampling uncertainty in percentage points. The dates and shapes share random draws, so their errors are correlated. This estimate excludes interpolation, tail and model uncertainty.

To regenerate the archives from scratch, use a fresh working copy on little-endian Linux with GNU C++17 and OpenMP. These commands start in the repository root and leave the bundled archives intact. The sampler checks the full [55-job schedule](original/decision_dates/inputs/jobs.csv) and replaces `cache/batches.bin` only after a successful run. It uses the original three seeds and the first 49 count strata, for 4,136,100 histories per shape and date. The [preparation step](original/decision_dates/dense/prepare.py) checks the compressed quadrature against direct evaluation at every age. The resulting CSV is in the printed working directory under `outputs/`.

```sh
(
  set -e
  mkdir -p fresh
  # Keep this directory under fresh/ so the compiler can find model/sample_output.hpp.
  work=$(mktemp -d fresh/dense_dates.XXXXXX)
  cp -R original/decision_dates/. "$work/"
  cd "$work"
  pwd
  cd dense
  python cones.py
  g++ -O3 -std=c++17 -march=native -ffp-contract=off -fopenmp histories.cpp -o histories
  OMP_NUM_THREADS=6 ./histories ../inputs/jobs.csv cache/batches.bin 12
  python prepare.py
  python replay.py
)
```

## Decision dates and the alternative q prior

Run these commands from the repository root. The decision-date scripts write to their working copy, so the commands create a separate directory under `fresh/` for the 12 new histograms and their date table.

```sh
(
  set -e
  mkdir -p fresh
  work=$(mktemp -d fresh/decision_dates.XXXXXX)
  cp -R original/decision_dates/. "$work/"
  cd "$work"
  pwd
  python geometry.py
  g++ -O3 -std=c++17 -fopenmp outside_histograms.cpp -o outside_histograms
  python run_simulations.py
  python calculate.py
)
```

The runner checks the 55-job schedule and validates the counts in every batch and scenario across all 12 files before replacing any histories. The date calculation repeats these checks and writes to `outputs/quiet-expansion-by-date.csv` in the working copy. With `--resampling` it also writes `outputs/numerical-sensitivity.csv`. The original date table stays available for independent comparison.

The [job schedule](original/decision_dates/inputs/jobs.csv) contains 55 whitespace-separated pairs of potential count and base repeats. It was reconstructed from the bundled histograms. Each of 12 batches uses `max(2, ceil(repeats × scale / 12))` histories, with scale 1.5 or 2 depending on the seed. Several base counts give the same rounded totals. The schedule uses the largest compatible integer for each count and reproduces the observed totals at all four speeds. OpenMP can change the order of the rows. Compare histograms after sorting by `n, batch, scenario, k`.

The date calculation is conditional on the location remaining unreached and the civilization independently launching. The published rows use a uniform speed and a uniform quiet fraction. The alternative-q table instead conditions on the ordinary observer evidence at today’s date. The two scripts retain separate inputs and apply those different conditions explicitly.

### Full-posterior headline probabilities

For [full_headlines.csv](replication_results/full_headlines.csv), `reproduce.py` uses the saved simulation data in `original/mixed_prior/batch_moments.npz` even with `--resimulate-spatial`. To try a different emergence shape, edit the [mixed-prior sampler’s own shape definitions](original/mixed_prior/model/shapes.py) in a working copy and run this command from the repository root.

```sh
python original/mixed_prior/decision_weights.py --batches 96 --power 15 --workers 4
```

The command writes the new estimates to `original/mixed_prior/outputs/results.csv` and saves `batch_moments.npz` alongside them. The bundled inputs stay unchanged. Use `--out DIR` to choose another directory. To recalculate the CSV from saved moments, use `--from-moments` for the bundled input or `--from-moments PATH` for a new file. The jackknife standard errors require at least two batches per shape.

### Declining prior over q

The [comparison](replication_results/declining_q_prior.csv) uses the same 96 scrambled Sobol batches of 2¹⁵ draws per shape as the uniform prior. The [declining density](CALCULATIONS.md#declining-prior-over-q) varies within each q interval, so the sampler applies it to individual draws and saves separate batch sums. The two columns starting with `se_` give jackknife standard errors in percentage points across batches.

Run `python reproduce.py --figures` to regenerate the comparison and the [prior figure](replication_results/figures/quiet_fraction_priors.png) in PNG and SVG formats. This uses the bundled [declining-prior moments](original/mixed_prior/declining_moments.npz), including with `--resimulate-spatial`. To regenerate these moments with a C++17 compiler, run the following command.

```sh
python original/mixed_prior/decision_weights.py --declining --batches 96 --power 15 --workers 4
```

This writes `declining_results.csv` and `declining_moments.npz` under `original/mixed_prior/outputs/`. Use `--declining --from-moments` to replay the bundled file or `--declining --from-moments PATH` to replay a new one.

## Extending the Hanson runs to small q

The [two runs at μ = 10,000](data/hanson_small_q/) use the same seeds (8249671 and 8544844), 64 particles, 750 moves per stage and v = 0.5 as the original runs. The [sampler](original/hanson_production/sia_highmu/prior/extracted/sia_shifted_run/tempered.cpp) follows the [original schedule](original/hanson_production/sia_highmu/prior/extracted/sia_shifted_run/schedule10000_fixed.txt) through q = 0.01 and then takes 48 equal steps in −ln q to reach q = 0.0001. The extra steps were fixed before running either simulation.

To regenerate just these two histories, run the following from the repository root in Bash. Choose an unused directory for `work`. The last argument to Python selects the extension. Without it, the historical driver runs the full production jobs.

```bash
(
  set -e
  src=original/hanson_production/sia_highmu/prior/extracted/sia_shifted_run
  work=fresh/hanson-small-q
  mkdir -p fresh
  mkdir "$work"
  cp "$src"/{run_all.py,prepare_cosmology.py,first_origin.py,tempered.cpp,schedule10000_fixed.txt} "$work/"
  python "$work/run_all.py" 8 --extend-small-q
  for i in 0 1; do
    cmp "$work/extended10000_$i.tsv" "data/hanson_small_q/extended10000_$i.tsv"
  done
)
```

The commands use eight OpenMP threads. The archived results were generated with GNU C++ 14.2.0 on Linux. Other standard libraries or compilers may produce different random draws or rounding. The default `python reproduce.py` checks the saved histories against the original stages, validates both extensions and uses each seed once in the [occupancy estimate](OCCUPANCY.md#extended-runs-at-high-abundance).

## Benchmark grids at fixed speed

**Hanson et al.** The early, middle and high-abundance production runs build on one another. The last command also fills in the 53-point analysis grid. These are substantial production jobs.

```sh
(
  cd original/hanson_production/sia_highmu/prior/extracted/sia_shifted_run
  python run_all.py 4
  python summarize_histories.py
)
python original/hanson_production/sia_highmu/run_extension.py 4
python original/hanson_production/sia_mu10/run_new.py 4
python original/hanson_grid/analysis/prepare_counts.py
python original/hanson_grid/analysis/calculate_continuous.py
```

The ordinary Hanson simulations use two halves of the sample to fit and apply statistical adjustments. Each block of 10,000 draws has its own random seed. The simulator writes blocks in a fixed order so that the same draws go into each half regardless of which worker finishes first.

The original runs wrote blocks as workers finished. Two of the historical splits differ from what increasing block order gives. We reconstructed those splits from the archived counts of launches and reach indicators in each half. Counting from zero, the μ = 0.1 run exchanges blocks 49 and 50, and the supplementary μ = 1,000 run exchanges blocks 4 and 5. These [fixed job inputs](original/hanson_production/sia_highmu/prior/extracted/sia_shifted_run/run_all.py) reproduce the historical split. The simulator checks that each specified order uses every block exactly once. It needs no archived results to generate the draws.

The Hanson simulations truncate late births once the expected number of remaining successful launches falls below a threshold. The production threshold is [10⁻³⁰ for μ = 10⁵, 10⁶ and 10⁷](original/hanson_production/sia_highmu/prepare_extension.py) and [10⁻⁴⁵ for μ = 10⁸, 10⁹ and 10¹⁰](original/hanson_production/sia_mu10/prepare_new.py). The [supplementary grid](original/hanson_grid/analysis/prepare_counts.py) uses 10⁻²⁰ for the intermediate high rates. This avoids generating the overwhelming majority of would-be births that are blocked late. Separate first-origin importance samples and progressively reweighted histories supply estimates where direct draws give very few matches. An upper estimate at a larger q can show that a weight is negligible even when a point estimate is unavailable. [High-rate preparation](original/hanson_production/sia_mu10/prepare_new.py) · [Weight and bound calculation](original/hanson_production/sia_mu10/analyze_tables.py)

At μ = 10 and q = 10%, [the Hanson weight estimate](replication_results/hanson_point_weights.csv) uses the same stratified histories as the occupancy calculation. Pooling two runs of one million draws per potential launch count gives a relative weight of 0.0036521956. Its estimated standard error is 5.94 × 10⁻⁷, compared with 6.60 × 10⁻⁶ for the earlier first-origin estimate. Both estimates remain in the [original numerical export](reference/hanson_tables.json) under `quiet_probabilities` and `point_weights`, respectively.

The radiation-inclusive low-abundance occupancy calculation uses independent fixed-count strata. The sampler checks the birth lookup before drawing histories. The commands below replace the saved histograms only after both sampler runs succeed. In `original/hanson_tables/`, run

```sh
(
  set -e
  python recompute.py prepare
  python recompute.py one-launch 256
  python recompute.py one-launch 512
  g++ -O3 -std=c++17 -fopenmp stratify_radiation.cpp -o stratify_radiation
  stage=$(mktemp -d ./strata.XXXXXX)
  for seed in 2026111701 2026111702; do
    ./stratify_radiation birth_lookup.txt 1000000 "$seed" 42 > "$stage/strata_run_$seed.json"
  done
  mv "$stage"/strata_run_*.json .
  rmdir "$stage"
  python recompute.py combine
  python check_probabilities.py
  python recompute.py structural
  python compare_q_intrinsic.py
)
```

The Olson and Cook grid drivers require zero-based IDs in row order and consistent μ and log₁₀ μ columns. Both [batch runners](original/grid_batches.py) save a JSON record alongside each new binary batch. Reuse requires matching arguments, input files, executable and output digest. A missing record causes a new simulation on the next run. The separate replay from archived histograms or histories does not require these records.

**Olson.** In `original/olson_grid/`, run

```sh
python prepare.py
g++ -O3 -std=c++17 simulate.cpp -o simulate
python run_all.py
python summarize.py
```

`python summarize.py --from-histograms` replays the retained count data. The output includes 530 grid entries. The Olson rate and light-cone conversion are defined in `rates.py`.

**Cook.** In `original/cook_grid/`, run

```sh
python prepare.py
g++ -O3 -std=c++17 simulate.cpp -o simulate
g++ -O3 -std=c++17 shell.cpp -o simulate_shell
g++ -O3 -std=c++17 first_origin.cpp -o first_origin
python run.py
./simulate_shell 2381964711 0 runs/shell_0.csv
./simulate_shell 928612259 1 runs/shell_1.csv
python run_first.py
python geometry.py
python analyze.py
python surface.py
```

The [Cook analyzer](original/cook_grid/analyze.py) stores the conditional q-bin integrals for each potential count N = 0,…,208 in the `by_count` array of [posterior_kernels.npz](original/cook_grid/results/posterior_kernels.npz). Its last two columns integrate over all q and over q ≤ 0.9. The [replay](analysis/archived.py) rebuilds the array from the original histories and checks every entry with relative tolerance 10⁻¹² and no absolute allowance. Both posterior calculations [mix the rows with Poisson probabilities](CALCULATIONS.md#fixed-speed-integration) through μ = 100.

The batch runner creates `runs/` on a fresh checkout and checks the records above before reusing a batch. To regenerate all of them, start with the separate checkout above before extracting any archived histories.

If you want to replay the original Cook grids directly, use `python -m zipfile -e histories.zip .` followed by `python analyze.py` and `python surface.py` in that directory. The repository-level replay verifies the Cook grid and speed history ZIPs against [SHA256SUMS](SHA256SUMS) before using them. It unpacks the verified bytes in a temporary directory.

For a new grid realization, work in a separate checkout. Replace `original/cook_grid/histories.zip` with a ZIP containing your new `runs/` directory and retain its matching posterior kernels. Update the SHA-256 entries for the files you deliberately regenerated in that checkout. To obtain the new hashes from the repository root, run `sha256sum original/cook_grid/histories.zip original/cook_grid/results/posterior_kernels.npz` on Linux or use `shasum -a 256` on macOS. For an unexpected mismatch, restore the original inputs and manifest from the same commit.

### Cook point-weight uncertainty

The first-origin estimator at q = 0.9 checks each of the four files per grid point before pooling. Each file must contain 200 histories in each of the 72 time and radius bins, with the probability masses prescribed by [the sampler](original/cook_grid/first_origin.cpp).

In [cook_point_weights.csv](replication_results/cook_point_weights.csv), `relative_MC_SE` is the Monte Carlo standard error divided by the estimated weight. Multiply by 100 for a percentage. Exact endpoints have zero sampling error. Rows that report only bounds leave both the estimate and its error blank.

For μ ≤ 100, [analyze.py](original/cook_grid/analyze.py) treats the zero- and one-launch probabilities as known. For each potential count N and reach indicator J, it calculates the sample variance of qᴷ among histories with K ≥ 2 and divides by the number of such histories. It multiplies this variance of the mean by the square of the stratum’s probability, including the Poisson probability of N. The independent contributions add in variance. The overall weight normalization cancels in the relative error.

The reporting threshold takes precedence in `weight_status`. Among the 131 fixed-count point estimates, only μ ≈ 56.23, q = 0.5 has a relative standard error above 10% (16.44%). Its relative weight of about 8.23 × 10⁻⁸ is already labeled `estimated below reporting threshold`. Treat that estimate as low precision. For weights at or above 10⁻⁴, relative errors above 10% receive the low-precision label.

## Original speed calculations

In `original/cook_speed/`, the sequence is

```sh
python prepare_lookup.py
python setup.py
g++ -O3 -std=c++17 direct.cpp -o direct
g++ -O3 -std=c++17 small_counts.cpp -o small_counts
python run_jobs.py --fresh
python run_fixed.py
python posterior.py
```

In `original/hanson_speed/`, run the following in a fresh working copy. Renaming the cached q-interval nodes tells the joint calculation to rebuild them from the new launch histories.

```sh
python prepare_speed.py
g++ -O3 -std=c++17 -fopenmp simulate_fast.cpp -o simulate_fast
g++ -O3 -std=c++17 -fopenmp simulate_outside.cpp -o simulate_outside
python run_speed.py
python run_outside.py
python analyze_speed.py
mv q_interval_nodes.json q_interval_nodes.original.json
python qv_calculate.py
python marginal_speed.py
```

The two speed runners stage each history in a temporary directory. They check its header and row count before publishing or reusing it. The [Hanson analysis](original/hanson_speed/analyze_speed.py) checks the histories for all 688 main jobs and 80 supplementary jobs before replacing the saved results. If a history is missing or incomplete, the script exits with an error and identifies the file. Move any incomplete file aside before rerunning its simulation, since the simulation scripts reuse existing files. The quick replay uses the included `node_results.json` directly.

In fresh runs some jobs truncate the candidate birth CDF at a fraction $c$ very close to one. For a history with a positive launch count and an unreached observer, the retained candidate count $N$ has a positive Poisson distribution with underlying mean $x=c\mu(1-v^3)$. The analysis centers the control $1/(N+1)$ on $1/x-1/(e^x-1)$. The historical nodes used $c=1$ for centering. Recomputing this term alone changes the tested probabilities by less than 10⁻¹² percentage points. The small truncation of the simulated launch process remains an approximation.

The Olson 0.1c and 0.9c columns come from the independent spatial sampler. The 0.5c column comes from the dedicated [fixed-speed integration](replication_results/fixed_headlines.csv) and the uniform-speed column from the [full integration](replication_results/full_headlines.csv). The [estimator comparison](replication_results/speed_estimators.csv) identifies the source of each cell and flags which estimates use separate draws.

The Cook shell sampler stages each output before replacement. The standalone and combined analyses validate both shell halves separately, including the batch identifiers, distinct count pairs and the scheduled number of histories at every potential count from 2 through 208.

The Olson fixed-count mixture uses analytic terms for N = 0 and 1 and simulations for every N from 2 through 207. Both the standalone histogram reader and the fixed-speed analysis require [the scheduled history count](original/grid_batches.py) in each stratum before combining weights.

## Published 3D figures

The 19 PNGs in [figures/essay/](figures/essay/) include ten [full posterior charts](#full-sia-posterior-figures) and nine 3D figures. The replay draws six joint posteriors for [Hanson](#hanson-joint-posteriors) and one each for [Olson and Cook](#olson-and-cook-joint-posteriors). A separate [surface renderer](#weight-surfaces) draws the comparison across all three shapes. All nine use fixed views. The scripts typeset the labels, so lettering and label positions can differ by a few pixels from the published copies.

To compare the layouts with the published images, run these commands from the repository root with the pinned dependencies and a C++17 compiler.

```sh
python reproduce.py --verify-only --figures
python original/surfaces/plot.py --essay --output reproduced/published/weights-by-shape.png
python tests/check_figures.py reproduced/published/figures --surface reproduced/published/weights-by-shape.png
```

The [layout check](tests/check_figures.py) compares image dimensions, overall color differences and local changes in brightness. It allows for small changes in lettering and the flat tiles described below. The [Hanson bar test](tests/test_standalone.py) separately checks which cells the code draws and the height of every bar.

## Hanson joint posteriors

The [published log-uniform](figures/essay/hanson_q_mu_log_uniform.png) and [soft-cutoff](figures/essay/hanson_q_mu_soft_cutoff.png) *q*–μ figures retain flat tiles for eight cells per panel that the current tables flag as unresolved. Each [earlier estimate](https://github.com/magnusvinding/sia-quiet-expansion/blob/19950c87def0b9beb90dd4790013a5aa78c40491/replication_results/fixed_q_mu_joint.csv) was below 0.0000004%. These values describe the plotted heights. They do not bound the true probabilities.

The current renderer leaves all 24 unresolved cells per panel blank. They include the first positive *q* bin from μ = 10 onward and three further tails affected by numerical resolution. The [reporting thresholds](CALCULATIONS.md#fixed-speed-integration) govern which estimates appear. The [aggregate calculations](CALCULATIONS.md#rare-launch-bounds) still include their numerical weights.

Run `python reproduce.py --verify-only --figures` from the repository root to verify the existing results and render the figures. The [plotting code](analysis/hanson_figures.py) reads `posterior_percent` from the three tables below. The PNGs go in `reproduced/published/figures/`. To verify your own run, use `--out DIRECTORY` to select the input tables. With `--verify-only`, use `--report-dir DIRECTORY` to choose where to save reports and the `figures/` subdirectory.

| PNG | Prior over q | Abundance prior | Result table |
| --- | --- | --- | --- |
| `hanson_q_mu_log_uniform.png` | A, B, C | Log-uniform | [fixed_q_mu_joint.csv](replication_results/fixed_q_mu_joint.csv) |
| `hanson_q_mu_soft_cutoff.png` | A, B, C | Soft cutoff | [fixed_q_mu_joint.csv](replication_results/fixed_q_mu_joint.csv) |
| `hanson_q_intrinsic_log_uniform.png` | A, B, C | Log-uniform | [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv) |
| `hanson_q_intrinsic_soft_cutoff.png` | A, B, C | Soft cutoff | [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv) |
| `hanson_q_intrinsic_uniform_q.png` | Uniform | Both | [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv) |
| `hanson_q_speed.png` | Uniform, B | Both | [hanson_q_speed_joint.csv](replication_results/hanson_q_speed_joint.csv) |

The first two figures fix p = 1, so μ = μ₀. The next three plot q against the intrinsic probability of non-expansion, 1 − p. These five figures use v = 0.5. The last figure plots q against v under a uniform speed prior.

Each bar gives the posterior probability of one pair of bins. The μ labels give upper bounds. The q, 1 − p and v labels give lower bounds. Under priors A, B and C, `0 (atom)` denotes the point mass at q = 0 and `0+` starts the first positive interval. With a uniform prior over q, the zero-mass column is omitted and the first interval starts at `0%`.

The [speed figure calculation](original/hanson_speed/qv_calculate.py) integrates an interpolated curve for each q bin. The [speed table calculation](original/hanson_speed/analyze_speed.py) uses Simpson’s rule on the combined weights. For the four panels shown, the two estimates of P(q ≥ 90%) differ by less than 0.000065 percentage points. The [original comparison](original/hanson_speed/qv_posterior_results.json) records the differences under `checks_against_speed_table`.

## Olson and Cook joint posteriors

Run `python analysis/olson_cook_figures.py` from the repository root to draw just the two four-panel figures of q and 1 − p. To verify all results and render the full set of plots, run `python reproduce.py --verify-only --figures`.

The [plotting code](analysis/olson_cook_figures.py) reads `posterior_percent` from [fixed_q_intrinsic_joint.csv](replication_results/fixed_q_intrinsic_joint.csv) and saves the PNGs to `reproduced/published/figures/` by default. If you supply a separate results directory, the PNGs go in its `figures/` subdirectory. Use `--out` to choose another destination.

| Shape | Archived probabilities | Generated PNG |
| --- | --- | --- |
| Olson | [440 bins](reference/olson_fixed_joint.csv) | `olson_q_intrinsic_log_uniform.png` |
| Cook | [440 bins](reference/cook_fixed_joint.csv) | `cook_q_intrinsic_log_uniform.png` |

Both figures use v = 0.5, uniform p and log-uniform μ₀. The panels run from uniform q to priors A, B and C in reading order. Both horizontal axes show interval lower bounds. Each panel keeps a separate column for the atom at q = 0, even under uniform q, where that column has zero probability. The [bin checks](analysis/joint_bins.py) match both interval edges and the atom flag, and require each panel to sum to 100%.

The Olson layout follows the original plotting code. The Cook layout was reconstructed from the essay figure, so the rendering of grid lines and bar edges differs slightly. Both figures use the same color scale. The Cook vertical axis extends to 26% to fit the tallest bar under prior C. [Verification](analysis/verify.py) compares every bar against the archived probabilities.

## Full SIA posterior figures

Run `python analysis/essay_figures.py` from the repository root to draw these ten figures in `reproduced/published/figures/`. To use a different results directory and save the PNGs elsewhere, run `python analysis/essay_figures.py reproduced --out figs`. The [script](analysis/essay_figures.py) draws all ten charts with Matplotlib and the bundled fonts. It uses the same layout for both sets of percentage columns, with 72-point color keys separated by 21 points.

To reproduce these ten [published PNGs](figures/essay/) with the original rasterizer, install ReportLab (`python -m pip install reportlab==4.4.10`) and put Poppler’s `pdftocairo` on your PATH. Run `python analysis/essay_figures.py --publication`. The reference images were rendered at 288 dpi with Poppler 25.03.0. Other versions can differ slightly in antialiasing. Both renderers use the same underlying values and rounding rules.

In the first three rows, replace `<shape>` with `hanson`, `olson` or `cook`.

| PNG | What it shows | Input |
| --- | --- | --- |
| `<shape>_explanations.png` | Four explanations for empty skies | [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv), figure 1 |
| `<shape>_expansion_outcomes.png` | Four outcomes for our civilization | [benchmark_outcomes.csv](replication_results/benchmark_outcomes.csv), figure 2 |
| `<shape>_conditional_medians.png` | Medians and 5th–95th percentile ranges inside quiet territory | [Hanson](replication_results/hanson_conditional_full.csv), [Olson](replication_results/olson_conditional_full.csv) or [Cook](replication_results/cook_conditional_full.csv) |
| `eight_shape_territory_medians.png` | Medians inside quiet territory across eight emergence shapes | [eight_shape_territories.csv](replication_results/eight_shape_territories.csv) |

Both bar charts use uniform priors over p and v. Each segment uses its full unrounded share. The percentages round independently, so printed values can sum to slightly more or less than 100%. The two inside outcomes in the second chart partition the inside event in the first chart.

Both Olson partitions, the Olson row of the [eight-shape table](replication_results/eight_shape_occupancy.csv) and the [simulation example](replication_results/simulation_allocation.csv) use the same [64 scrambles of 131,072 draws](data/eight_shapes/olson.npz). The [sampler](analysis/eight_shapes.py) also records moments weighted by the probability of expansion. The [four-way formulas](original/full_posterior/summarize.py) use them to split the inside and outside probabilities. With a log-uniform prior over μ₀ and prior B over q, the two inside shares are 50.0739% and 42.8694%, giving 92.9433% before rounding to one decimal. The [32-scramble run](replication_results/olson_full_outcomes.csv) provides a separate check.

To regenerate just these Olson estimates from the repository root, run the following commands. The second prints all 64 entries from the new sample.

```sh
python analysis/eight_shapes.py --simulate --shapes olson --cache fresh/olson
python -c "from pathlib import Path; from analysis.eight_shapes import olson_outcomes; print(olson_outcomes(Path('fresh/olson')).to_csv(index=False))"
```

The medians condition on being inside quiet territory. All four priors over q yield the same conditional distributions because the point mass at q = 0 contributes no weight inside quiet territory. The three individual figures and the eight-shape comparison use separate simulation estimates, so their medians can differ slightly.

## Weight surfaces

To reproduce the essay’s [two-row comparison](figures/essay/weights-by-shape.png), run this command from the repository root. Hanson and Olson appear above Cook. All three panels use the same scale.

```sh
python original/surfaces/plot.py --essay --output weights-by-shape.png
```

The layout and lettering changed after v1.0. The calculation and source grids are unchanged. The `--essay` layout fixes the camera at 0° rotation and 26° elevation. The command rejects `--rotation` or `--elevation` together with `--essay`.

To reproduce the earlier single row at the same viewing angle, use this command.

```sh
python original/surfaces/plot.py --rotation 0 --elevation 26 --output weights-by-shape-row.png
```

This renderer compiles a small C++ rasterizer and uses Matplotlib. It reads the packaged grids in [original/surfaces/sources/](original/surfaces/sources/). Without `--essay`, omitting the two angle options gives the renderer’s default view.

The number of actual launches $K$ cannot exceed the Poisson number of potential launches $N$. Thus $S=E[q^K]\ge E[q^N]=\exp[-\mu(1-q)]$. The [Olson grid](original/olson_surface/continuous_work/continuous_weights.npz) and [Cook grid](original/cook_grid/results/relative_weight_surface.npz) use this floor where the raw estimate falls below it. Their Boolean `unresolved` arrays flag 248 Olson cells and 38 Cook cells whose log weights violate the floor by more than 10⁻¹⁰. These entries are lower bounds for plotting. The source ZIPs retain the raw values. The renderer applies the bound before interpolation and again on the display grid. None of these plotting values enters the posterior integrations.

To render the Hanson surface on both linear and rescaled axes and compare it with intrinsic non-expansion, run this command from the same directory.

```sh
python original/surfaces/code/continuous_work/plot_figures.py --dpi 240 --mesh
```

The [Hanson renderer](original/surfaces/code/continuous_work/plot_figures.py) reads [continuous_weights.npz](original/hanson_surface/continuous_weights.npz) and writes three PNGs to `original/surfaces/code/outputs/`. The linear view is `sia_quiet_full_continuous.png`. Both `sia_quiet_zoom_continuous.png` and `sia_intrinsic_vs_quiet_continuous.png` use the essay’s [rescaled axis](original/surfaces/code/sia_surfaces.py). It spans 0% to 100% and gives more space to values close to 100%. The `--mesh` option adds the essay’s grid lines using the same C++17 renderer as the three-shape figure. Omit it to render both views with Matplotlib alone.

To regenerate and plot the Hanson and Olson grids from the included count data, run

```sh
python original/hanson_surface/build_data.py
python original/surfaces/code/continuous_work/plot_figures.py --grid original/hanson_surface/outputs/continuous_weights.npz
python original/olson_surface/build_grid.py
python original/olson_surface/continuous_work/plot_figures.py --grid original/olson_surface/outputs/continuous_weights.npz
```

Each builder writes to its own `outputs/` directory unless you supply `--out DIR`. Without `--grid`, both renderers read the bundled grids. The Hanson high-q refinement includes supplementary half-decade histories. For Cook, use the `surface.py` step above.

## Precision and provenance

The [Hanson auxiliary estimates](replication_results/hanson_weight_bounds.csv) add five sampling standard errors to the estimated relative weight. For a fixed abundance, the true weight increases with q, so an estimate at an equal or higher q helps assess whether a cell is below the display threshold. At μ = 10⁸ and q = 0.999 the two q values coincide. The five-error margin carries no guaranteed coverage.

Quantities per territory in the conditional panels describe the model-wide mean per territory in each scenario. They do not sample the size of the particular territory containing the observer. Larger territories have more locations from which to observe them.

The number of civilizations per quiet territory counts only civilizations that reached our stage after their location had been claimed by quiet expansionists.

The original simulation seeds and input assumptions are in the source code. The quick replay uses sufficient statistics wherever possible. The full-posterior estimator was adapted to the Hanson and Olson shapes. The exhibit index identifies the results estimated by this pipeline and those obtained from the original simulations. Each row of [verification.csv](replication_results/verification.csv) identifies its comparison, number of values, error scale and maximum difference. A numerical standard error describes sampling under the specified model. Uncertainty in the physical or anthropic assumptions is a separate question.

The directory names under [original](original/) preserve the structure expected by the historical scripts. For Hanson, three successive production stages read one another’s data at relative paths. The mixed-prior sampler has a separate version of the shared geometry and C++ driver. Its sampling proposal extends through log₁₀ μ = 12, while the eight-shape version ends at 10. The driver uses the corresponding proposal Jacobian and the geometry uses a matching lookup range. Both final abundance priors in this essay stop at log₁₀ μ₀ = 10. The seeds and these source variants are retained together. A [regression test](tests/test_data_integrity.py) checks that the two geometry implementations agree on their shared range.

## Empty skies in the fast sampler

The history estimator sums qᴷ over neutral launch histories. The C++ probe instead proposes loud and quiet candidates. At a common expansion speed, a loud candidate is blocked if an earlier quiet candidate can reach it, provided the sky is empty. If that quiet candidate was blocked, an earlier candidate can also reach the same location. The probe examines the relevant past cones. A known Poisson expectation is used as a reference and the simulated correction accounts for overlapping blocking regions. The parameter proposal concentrates samples near very high quiet fractions when many launches are expected. The prior integral includes its Jacobian. This is why the sampler and the qᴷ calculation can estimate the same probability using different draws. [Probe implementation](model/probe.hpp) · [Parameter weights and first arrivals](model/spatial.hpp)

At fixed parameters where empty skies are rare, an entire batch can miss the correction. Every draw then equals the analytic control, and the sample variance is zero even when the estimate is inaccurate. For example, at Olson μ = 30, v = 0.9 and q = 0.5, one such batch of 400,000 draws gave 2.60 × 10⁻⁶. A check with 12 million forward histories estimated (4.03 ± 0.02) × 10⁻⁶, where the uncertainty is one Monte Carlo standard error. The essay’s prior integrals average across parameters. The variability of a rare fixed-parameter estimate cannot be inferred from that of the integrated result.

The same problem can occur even when most expanders are quiet. At Cook μ = 80, v = 0.5 and q = 0.8, a batch of 150,000 draws gave 2.80 × 10⁻⁶ with zero sample variance. Averaging qᴷ over one million chronological forward histories gave (6.13 ± 0.03) × 10⁻⁶. For rare fixed-parameter estimates, check how often the correction is nonzero and compare with forward histories or a stratified calculation. A run with no corrections gives no useful estimate of its sampling error.

For a separate Hanson example, [integer bounds on the joint probability and mean arrival time](ARRIVAL_BOUND.md) show how a batch can also miss rare histories when estimating conditional quantities. The first positive q bin at these abundances is [marked unresolved](CALCULATIONS.md#rare-launch-bounds).

If μ, v or q is zero, no quiet origin can reach the observer. The sampler uses the exact empty-sky probability exp(−μ(1−q)), assigns it all to the outside term and skips the first-arrival draw.

For positive μ, v and q, μv³ is the expected candidate count in the observer’s backward expansion cone. The probability of no candidate there is exp(−μv³). The driver drops that outside contribution at μv³ ≥ 65, where this factor is below 6 × 10⁻²⁹. For same-date SSA, the denominator is $q+(1-q)e^{-z}$ with $z=\mu v^3$. Integrating the omitted outside contribution over uniform q gives an upper bound $z/(e^z-1)$, below 3.84 × 10⁻²⁷ for $z\ge 65$. The atom at q = 0 is handled separately. Recheck this approximation before using a continuous prior concentrated near zero.

Separate rare-event routines are used for the fixed-parameter diagnostics, which can ask about extremely small conditional probabilities. Their stochastic upper estimates and log-space controls are identified in the outputs. The fast command checks reproducibility of its own sampler. The fixed-μ production programs remain independently runnable using the commands above.
