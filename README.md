# SIA favors quiet expansion

Replication code for *SIA favors quiet expansion*. See [CITATION.cff](CITATION.cff) for citation details. For a development checkout, cite the commit hash from `git rev-parse HEAD`. For a tagged release, cite its version.

## SIA and SSA at our cosmic date

Given that we see empty skies, what is the probability that at least 90% of expansionists are quiet (*q* ≥ 90%)? The table compares the Self-Indication Assumption (SIA) and the Self-Sampling Assumption (SSA) for observers at our stage and cosmic date. Each range spans the three emergence shapes from Hanson et al., Olson and Cook.

| Prior on *q* | Prior probability | Posterior under SIA | Posterior under SSA |
| --- | ---: | ---: | ---: |
| Uniform | 10% | 99.0–99.3% | 15.6–15.9% |
| A | 0.1% | 68.4–76.2% | 0.193–0.198% |

Prior A assigns 99% probability to *q* = 0 and spreads the remaining 1% uniformly. Both rows use the soft-cutoff prior over the underlying abundance μ₀ and independent uniform priors over the probability of expansion if unimpeded (*p*) and expansion speed (*v*). See the [six estimates by shape](replication_results/ssa_comparison.csv) and [how the choice of reference class affects SSA](original/ssa/README.md).

With prior A, switching from the soft cutoff to a log-uniform prior over μ₀ raises the [SIA probability of *q* ≥ 90%](replication_results/full_headlines.csv) from 68.4–76.2% to 96.6–99.2% across the three shapes.

## Quick start

Run `python reproduce.py` to recompute the numerical results from the included simulation data. The default run repeats the prior integration and checks selected quantities against archived runs, independent estimates and analytic identities. It uses saved simulation histories and summary statistics. Generating fresh histories is a separate option. For reproducibility, the command sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to 1 in the replay process and its children. Importing the module leaves these settings alone.

Use **Python 3.13 or 3.12** with `venv` and `pip`. Both versions run in CI with the packages pinned in [requirements.txt](requirements.txt). From the folder containing this README, create a virtual environment using your chosen version.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
```

For Python 3.12, substitute `python3.12` in the first command. If the command reports that `ensurepip` is unavailable on Debian or Ubuntu, install the matching `python3.13-venv` or `python3.12-venv` system package first.

On Windows, use `py -3.13 -m venv .venv` (or `py -3.12 -m venv .venv`) and then `.venv\Scripts\activate.bat` in Command Prompt.

With the environment active, install the pinned packages and run the checks.

```sh
python -m pip install -r requirements.txt
python reproduce.py
python analysis/compare_results.py reproduced
```

The default run requires only Python and the listed packages. It writes 51 result tables and two verification reports to `reproduced/` in the current directory. The final command compares the tables with the published copies in [replication_results/](replication_results/). Use `--out DIRECTORY` to choose another destination for the replay and pass that directory to the comparison command.

On a Linux test machine the default replay took about 30 seconds. Regenerating the three benchmark spatial samples took the total to about 40 seconds. Both runs used less than 500 MiB of RAM and 70 MiB of temporary and output space. See [computing requirements](SIMULATIONS.md#computing-requirements) for details and production runs.

To use the package outside the checkout, run `python -m pip install .` from the repository root, or `python -m pip install -e .` for an editable installation. Both allow newer dependencies. For the exact reference environment, install `requirements.txt` first as above, then run `python -m pip install --no-deps .`. The installed `sia-reproduce` command accepts the same options as `python reproduce.py`. You can also import modules such as `sia_quiet_expansion.model.geometry`.

An additional compatibility check on Python 3.13 with NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 and Matplotlib 3.11.2 passed the numerical checks and regression tests. Some CSV values differed slightly due to rounding. Use the reference environment for replication.

## Where to look

| What you want | Where to start |
| --- | --- |
| Run the calculations or see their order | [reproduce.py](reproduce.py) |
| Inspect the emergence shapes, cosmology and C++ simulators | [model/](model/) |
| Trace a reported result to its calculation | [Calculation index](CALCULATIONS.md) and [analysis/](analysis/) |
| Check the SIA doomsday argument, conditional probabilities, odds multipliers and multiverse example | Run `python analysis/essay_examples.py` or add `--csv` for unrounded values · [Worked examples](CALCULATIONS.md#worked-examples) |
| Look up an essay table or figure and see how it was reproduced | [Exhibit index](EXHIBITS.md) and [results CSVs](replication_results/) |
| Reproduce the cosmological constant figure | Run `python analysis/cosmological_constant_figure.py --out reproduced/figures` · [Figure script](analysis/cosmological_constant_figure.py) |
| Watch or render the three videos in the essay | [Video guide and source code](videos/) · [Dependencies](videos/requirements.txt) |
| Reproduce the SSA section and compare it with SIA for all three shapes | [SSA calculation and table](original/ssa/) · [Full-precision comparison](replication_results/ssa_comparison.csv) |
| Inspect the original numerical exports and the checks | [Reference data](reference/README.md), [verification report](replication_results/verification.csv) and [summary](replication_results/verification_summary.csv) |
| Inspect the historical run scripts and archived inputs | [original/](original/) and [simulation guide](SIMULATIONS.md) |

Five ZIPs inside `original/` are numerical inputs. The default run reads two archives of Cook simulation histories. The optional three-shape surface plot reads the other three archives. Keep all five alongside the code.

An ordinary clone includes all binary inputs listed in [SHA256SUMS](SHA256SUMS), so the replay works offline. To check them on Linux, run `sha256sum --check SHA256SUMS` from the repository root. On macOS, use `shasum -a 256 -c SHA256SUMS`. The manifest covers the NumPy files and ZIPs, including those used only by the optional figures and videos.

## Additional runs and figures

To regenerate the fast spatial samples for Hanson et al., Olson and Cook, run

```sh
python reproduce.py --resimulate-spatial --out resampled
```

This option needs a C++17 compiler. The wrapper looks for `g++`, `clang++` or `c++` on your path. Set `CXX` to choose a compiler explicitly. Some historical production simulations also require OpenMP.

The fast run uses 32 scrambles of 32,768 samples at each of four speed choices per benchmark shape. It checks every array before integration and reports whether the arrays match bit for bit or within numerical tolerance. The sampler is compiled with `-ffp-contract=off` to keep multiply and add operations separate across architectures. CPU settings, compilers and math libraries can still affect floating-point rounding even with identical package versions. The [simulation guide](SIMULATIONS.md#eight-shape-estimates-and-independent-speed-calculations) gives the tolerances and commands for independent sampling. After a successful check, the replay integrates the fresh arrays for the three benchmark shapes and the saved arrays for the other five.

### Checking results

The replay treats [replication_results/](replication_results/) as read-only. It rejects that directory and its subdirectories as output destinations before clearing any reports. Choose a separate directory for generated files and simulation caches, outside the source, test, video and input directories. When checking your own tables, use `--report-dir` to leave existing reports untouched.

| Command | Tables checked | Where reports go |
| --- | --- | --- |
| `python reproduce.py` | Fresh replay | `reproduced/` |
| `python reproduce.py --verify-only` | Bundled tables | `reproduced/published/` |
| `python reproduce.py --verify-only --out reproduced` | Your replay | `reproduced/` |
| `python reproduce.py --verify-only --out fresh --report-dir checks` | Tables in `fresh/` | `checks/` |

Verification checks the [columns and data types](analysis/table_columns.json), row counts and unique keys in all [51 scientific CSVs](analysis/scientific_outputs.txt). The numerical checks cover selected quantities, including headline probabilities, the four paths to empty skies, all 96 speed estimates and all 144 conditional percentiles.

In the [fixed-speed joint table](replication_results/fixed_q_mu_joint.csv) and [separate Cook export](replication_results/cook_p1_joint.csv), a blank value with `unresolved=True` marks a bin vulnerable to rare unsampled launch histories or the numerical floor used for interpolation. See [fixed-speed integration](CALCULATIONS.md#fixed-speed-integration) for the reporting thresholds and [rare-launch bounds](CALCULATIONS.md#rare-launch-bounds) for the first positive q bin.

The separate command `python analysis/compare_results.py reproduced` compares every cell in all 51 tables with the published results. It rejects comparisons against the same directory or files linked to the published copies. GitHub Actions runs this comparison on Linux and Windows. It matches rows by key and allows for floating-point roundoff. Even very small nonzero probabilities must remain nonzero. In [speed_estimators.csv](replication_results/speed_estimators.csv), subtracting two nearly equal percentages can amplify relative roundoff. For the difference between separate estimates, the comparison also allows an absolute error of 10⁻¹² percentage points. When both columns use the same estimate, their difference must be exactly zero.

Of the [11,013 numerical comparisons](replication_results/verification_summary.csv), 3,529 check reproducibility against archived values or runs using the original seeds. Of the remainder, 5,744 check individual fixed-speed joint cells, 850 check consistency across tables or integration methods, 634 check analytic bounds, identities or normalization, and 256 compare independent estimators.

The [evidence checks](analysis/evidence_checks.py) recompute absolute planetary frequencies and the intrinsic-only posterior by separate integrals. They also [bound the odds boost for quiet expansion](CALCULATIONS.md#checking-the-odds-boost) from expected launch counts alone. The verifier checks the matched-fraction comparison against the archived quiet weights and a separate integral for intrinsic non-expansion. It tests all 192 conditional territory percentiles against their spatial histograms.

The joint-cell checks reconstruct 2,328 reported q–μ entries and 2,640 q–intrinsic non-expansion entries from their parameter intervals and launch kernels. They also compare all 776 reported Cook entries from the separate 24-point integration with the 32-point calculation. Both integrations share the launch histories. For each shape and positive q bin, the verifier checks the [Jensen lower bound](CALCULATIONS.md#fixed-speed-integration) across all abundance integration points.

In each of 112 outcome panels, the probability of being inside quiet territory must equal the sum of two probabilities. We either live inside and would never have expanded, or live inside and were prevented from expanding. Exchanging two bars can preserve the panel total while violating this identity.

Separately, 15,045 range checks require every reported probability in 46 percentage columns to lie between 0 and 100. A value can pass a range check and still be wrong. The verifier lists tables with only range checks and those with no numerical checks. The [numerical report](replication_results/verification.csv) includes all 58 values from the [worked examples](CALCULATIONS.md#worked-examples).

For a separate [forward simulation](original/ssa/README.md#independent-checks-and-supplementary-runs), run `python original/ssa/validate.py` with a C++17 compiler available. For Hanson, Olson and Cook it generates every potential launch and compares SIA and same-date SSA estimates with the main spatial sampler over μ ≤ 30. At μ = 1,000 and 100,000 it also checks the mean launch count and the empty-sky probability averaged over uniform *q* at speed 0.5*c*.

Verification clears earlier reports only in the selected report directory. A failed check gives a nonzero exit status. If the checks cannot finish, the summary records the interruption. The standalone table writers in `analysis/` clear both verification reports in the output directory before replacing tables. Reports saved elsewhere with `--report-dir` remain snapshots of the earlier run. Rerun verification after changing the tables.

To test the verification and input handling, run `python -m unittest discover -s tests`. The [regression tests](tests/) use temporary directories. The native sampler tests run when the required compilers are available. [GitHub Actions](.github/workflows/replication.yml) runs the tests and reproduces the results on Python 3.12 and 3.13 for pull requests to `main` and pushes to `main`.

The tests cover the point-mass example, all five Appendix B rows and the cosmological-constant interval and figure. CI also renders and checks all 19 figures from `reproduce.py`. The Windows job runs the full replay with Python UTF-8 mode disabled and verifies the bundled results. It also checks native samplers on small inputs, tests replacement of spatial samples and renders a three-shape surface. The [small-q check](OCCUPANCY.md#extended-runs-at-high-abundance) compares two extrapolations with simulations extending to q = 0.0001 at μ = 10,000.

### Figures

Add `--figures` to draw the 19 PNGs in a `figures/` subdirectory alongside the reports. For example, `python reproduce.py --verify-only --figures` reads the bundled tables and saves the plots to `reproduced/published/figures/`. These include the [six Hanson joint posteriors](SIMULATIONS.md#hanson-joint-posteriors), the [Olson and Cook joint posteriors](SIMULATIONS.md#olson-and-cook-joint-posteriors), the [ten full SIA posterior figures](SIMULATIONS.md#full-sia-posterior-figures), and the decision-date curve. The ten full posterior figures include the eight-shape comparison with numerical labels.

To draw just the ten full posterior figures from the included CSVs, run `python analysis/essay_figures.py`. For a fresh calculation and all 19 plots in a separate directory, run `python reproduce.py --figures --out reproduced`. The [weight surfaces](SIMULATIONS.md#weight-surfaces) have separate rendering commands.

## How a history becomes a probability

For each shape, the model specifies when civilizations at our stage could appear. Of these, a fraction `p` would expand if unimpeded. The expected number of such potential launches in our past light cone is `μ = p μ₀`. A potential launch succeeds only if an earlier expansion has yet to reach its origin. Quiet expansion permits observers at our stage within its territory and prevents further launches there.

Imagine drawing a history before assigning quiet or grabby labels. If it contains `K` successful launches in our past light cone and each is independently quiet with probability `q`, the chance of seeing empty skies is `qᴷ`. If a front has reached our location, set `J = 1`; otherwise set `J = 0`. At a fixed shape and date, the numbers of matching observers, and of matching observers inside quiet territory, are proportional to `μ₀ E[qᴷ]` and `μ₀ E[qᴷ J]`. The prior-integrated probability of being inside is the ratio of the integrated weights. When `q = 0`, matching requires no launches and the empty-sky probability is exactly `exp(−p μ₀)`.

At large μ, a brute-force run can spend its entire budget generating blocked launches or miss rare empty-sky histories. The fixed-μ implementations reuse launch-count histograms across quiet fractions, integrate powers of q over prior bins, and use separate conditional or rare-event estimators where ordinary counts are insufficient. Some cells provide only an upper estimate. The spatial sampler uses a second formulation of the same empty-sky event: each would-be loud origin must be blocked. It samples relevant regions of the past light cone, uses analytic void probabilities, and samples important parameter ranges more often. Weighting each draw by the change in sampling density preserves its contribution to the prior integral. Its random scrambles provide an estimate of sampling variability. These methods make μ up to 10¹⁰ tractable. The recorded truncations, approximations and numerical bounds are described in the simulation guide and source. [Methods and commands](SIMULATIONS.md) · [Quiet occupation at fixed μ and q](OCCUPANCY.md)

The [conditional launch percentiles](SIMULATIONS.md#realized-launch-counts-and-dates) use a monotone fit to the simulated cumulative probabilities. The [diagnostics](reference/realized_quantiles.csv) show sensitivity to the fitting window, independent samples and estimated sampling errors. For the shifted Hanson curve, [a geometric argument](OCCUPANCY_PROOF.md) also bounds the probability of being outside quiet territory without simulation.

## Assumptions and provenance

Cosmic time is in Gyr, distance is comoving, and the speed of light is one. The calculation uses flat ΛCDM with H₀ = 67.4 km/s/Mpc, Ωₘ = 0.315 and Ωᵣ = 0.000092. The resulting present age is 13.79069 Gyr. The stellar-density conversion is approximately 172,931 Milky Way equivalents per comoving Gly³. Planet frequencies assume 100 billion planets per Milky Way equivalent.

The log-uniform and soft-cutoff abundance priors both have support −1 ≤ log₁₀ μ₀ ≤ 10. Their densities in log₁₀ μ₀ are constant and proportional to Φ(7 − log₁₀ μ₀), respectively. Priors A, B and C place 99%, 99.9% and 99.99% at q = 0 and distribute the remainder uniformly. The alternative prior puts 50% at zero, 49% uniformly below 0.999 and 1% uniformly above it.

The simulation code was developed with GPT-6.2 Astra, GPT-6.2 Sol, GPT-6.3 Astra, and Claude Fable 5.2. Gemini Neon was also used to review the code.

The [first public upload](https://github.com/magnusvinding/sia-quiet-expansion/tree/19950c87def0b9beb90dd4790013a5aa78c40491) preserves the code as of 30 November 2026. The historical drivers in [original/](original/) include subsequent corrections. The [analysis scripts](analysis/) reuse some of those drivers to generate and check the current results.

The main Hanson curve shifts the clock by 5 Gyr. For $t>5$ Gyr its normalized rate is $h(t)=((t-5)/(t_0-5))^5$, with zero rate at earlier dates. At $p=1$ the conversion is $\mu\approx74.5448000 A$. The historical Hanson launch table uses 74.5447738, a difference of about 0.35 parts per million.

### Maintaining the code

The [simulation guide](SIMULATIONS.md#source-layout) explains how the replay uses the historical run directories. To repeat the [CI](.github/workflows/replication.yml) checks on the maintained code, run the following in a fresh virtual environment.

```sh
python -m pip install --only-binary=:all: --require-hashes -r requirements-ci.txt -c requirements.txt -c requirements-dev.txt
mypy
ruff check .
ruff format --check analysis model tests scripts reproduce.py
clang-format --dry-run --Werror model/*.cpp model/*.hpp tests/grid_contract.cpp
```

For dependency updates, review the runtime pins in [requirements.in](requirements.in) and the development pins in [requirements-dev.txt](requirements-dev.txt). With `uv` installed, run [`python scripts/refresh_dependencies.py`](scripts/refresh_dependencies.py) to synchronize the package lower bounds in [pyproject.toml](pyproject.toml), the runtime lockfile [requirements.txt](requirements.txt) and the combined hashes in [requirements-ci.txt](requirements-ci.txt). The script keeps compatible existing pins and stages both compilations before replacing any files. Review the diff and run the checks above before merging.

On x86-64 and ARM64 Linux, CI builds the source archive, checks the packaged files, binary checksums and citation metadata, then installs a wheel built from that archive. It runs `CXX=clang++ sia-reproduce --resimulate-spatial` outside the checkout and compares all 51 tables with the bundled results. The historical Python drivers also receive basic lint checks. Their original formatting is preserved.

CI builds and checks the binary input archive with `bash scripts/package_data.sh` on Linux. When a maintainer publishes a GitHub Release, the [release workflow](.github/workflows/release-data.yml) attaches `replication-data.zip`, its SHA-256 checksum and the per-file manifest. The archive retains the paths in the tagged commit. A retry checks the tag against the original release commit and replaces the three assets of the same name.

On Linux with GNU C++, OpenMP and the sanitizer runtimes available, `bash tests/check_native.sh` checks compiler warnings and runs four small simulations with AddressSanitizer and UndefinedBehaviorSanitizer. CI also runs the independent SIA and SSA checks and compares all 224 newly sampled SSA rows with the archived estimates under Python optimization.

[Dependabot](.github/dependabot.yml) checks GitHub Actions and the separate video dependencies monthly. Routine upgrades to the replication environment use the refresh script above because its runtime and development packages must resolve together. The limit on routine pull requests leaves Dependabot security updates available. Check any proposed security fix against both lockfiles and the package lower bounds before merging.

### Preparing a release

Keep the development version in both metadata files until publication. For a release, set the same final version in [pyproject.toml](pyproject.toml) and [CITATION.cff](CITATION.cff), and add the actual publication date as `date-released` in YYYY-MM-DD format. Run the distribution checks on that commit before tagging it. To obtain a permanent citation, archive the tagged code and data together on Zenodo and record the assigned DOI in the release notes.

## License

Magnus Vinding releases the project code under the [BSD Zero Clause License (0BSD)](LICENSE) and dedicates the project’s data and documentation to the public domain under [CC0 1.0 Universal](LICENSE-DATA-AND-DOCUMENTATION). These terms apply by content type, including inside the archived inputs.
