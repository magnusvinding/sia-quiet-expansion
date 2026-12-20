# SIA favors quiet expansion

Replication code and data for *[SIA favors quiet expansion](https://magnusvinding.com/2026/12/19/sia-favors-quiet-expansion/)* by Magnus Vinding ([EA Forum discussion](https://forum.effectivealtruism.org/posts/qQZ4suFxJrCqhwNoF/sia-favors-quiet-expansion)). See [CITATION.cff](CITATION.cff) for citation details. For a development checkout, cite the commit hash from `git rev-parse HEAD`. For a tagged release, cite its version.

Version 1.0 is archived on Zenodo under DOI [10.5281/zenodo.25409678](https://doi.org/10.5281/zenodo.25409678).

## SIA and SSA at our cosmic date

Given that we see empty skies, what is the probability that at least 90% of expansionists are quiet (*q* ≥ 90%)? The table compares the Self-Indication Assumption (SIA) and the Self-Sampling Assumption (SSA) for observers at our stage and cosmic date. Each range spans the three emergence shapes from Hanson et al., Olson and Cook.

| Prior on *q* | Prior probability | Posterior under SIA | Posterior under SSA |
| --- | ---: | ---: | ---: |
| Uniform | 10% | 99.0–99.3% | 15.6–15.9% |
| A | 0.1% | 68.4–76.2% | 0.193–0.198% |

Prior A assigns 99% probability to *q* = 0 and spreads the remaining 1% uniformly. Both rows use the soft-cutoff prior over the underlying abundance μ₀ and independent uniform priors over the probability of expansion if unimpeded (*p*) and expansion speed (*v*). See the [six estimates by shape](replication_results/ssa_comparison.csv) and [how the choice of reference class affects SSA](original/ssa/README.md).

With prior A, switching from the soft cutoff to a log-uniform prior over μ₀ raises the [SIA probability of *q* ≥ 90%](replication_results/full_headlines.csv) from 68.4–76.2% to 96.6–99.2% across the three shapes.

## Quick start

Run `python reproduce.py` to recompute the numerical results from the included simulation data. The default run repeats the prior integration and checks selected quantities against archived runs, independent estimates and analytic identities. It uses saved simulation histories and summary statistics. Generating fresh histories is a separate option.

Editing an emergence shape can change some results while leaving others, including the [full-posterior headline probabilities](SIMULATIONS.md#full-posterior-headline-probabilities), unchanged. Evaluating a modified model requires regenerating the relevant simulation data.

For reproducibility, the command sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to 1 in the replay process and its children. Importing the module leaves these settings alone.

Use **Python 3.13 or 3.12** with `venv` and `pip`. Both versions run in CI with the packages pinned in [requirements.txt](requirements.txt). On Python 3.14 and newer, pip may try to compile the pinned pandas release from source and installation can fail. From the folder containing this README, create a virtual environment using your chosen version.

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

The default run requires only Python and the listed packages. It writes 53 result tables and two verification reports to `reproduced/` in the current directory. The final command compares the tables with the published copies in [replication_results/](replication_results/). Use `--out DIRECTORY` to choose another destination for the replay and pass that directory to the comparison command.

In an earlier Linux benchmark, the default replay took about 30 seconds. Regenerating the three benchmark spatial samples took the total to about 40 seconds. See [computing requirements](SIMULATIONS.md#computing-requirements) for details and production runs.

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
| Compare the uniform and declining priors over *q* | [Figure](replication_results/figures/quiet_fraction_priors.png) · [SIA posteriors and sampling errors](replication_results/declining_q_prior.csv) · [How to rerun](SIMULATIONS.md#declining-prior-over-q) |
| Watch or render the three videos in the essay | [Video guide and source code](videos/) · [Dependencies](videos/requirements.txt) |
| Reproduce the SSA section and compare it with SIA for all three shapes | [SSA calculation and table](original/ssa/) · [Full-precision comparison](replication_results/ssa_comparison.csv) |
| Inspect the original numerical exports and the checks | [Reference data](reference/README.md), [verification report](replication_results/verification.csv) and [summary](replication_results/verification_summary.csv) |
| Inspect the historical run scripts and archived inputs | [original/](original/) and [simulation guide](SIMULATIONS.md) |

Five ZIPs inside `original/` are numerical inputs. The default run checks both Cook history archives against [SHA256SUMS](SHA256SUMS) before reading or extracting them. The optional three-shape surface plot reads the other three archives. Keep all five alongside the code.

An ordinary clone includes all binary inputs, so the replay works offline. To check them on Linux, run `sha256sum --check SHA256SUMS` from the repository root. On macOS, use `shasum -a 256 -c SHA256SUMS`. The manifest covers the NumPy files and ZIPs, including those used only by the optional figures and videos.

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

Verification checks the [structure](analysis/table_columns.json) of all [53 result tables](analysis/scientific_outputs.txt) and tests selected numerical results, including the headline probabilities. See [what the verifier checks](reference/README.md#what-the-verifier-checks) for coverage, tolerances and how to interpret blank cells.

In the [supplementary speed and quiet-fraction table](replication_results/speed_q_joint.csv), treat cells marked `exceeds_evidence_bound=True` as unresolved. The [simulation guide](SIMULATIONS.md#reading-the-joint-speed-and-quiet-fraction-estimates) explains the sampling errors and why the table retains the raw estimates.

To compare **every cell** with the published results, run `python analysis/compare_results.py reproduced`. This separate check matches rows by key and allows for floating-point roundoff. It rejects comparisons against the published directory itself or files linked to it.

Verification clears earlier reports only in the selected report directory. A failed check gives a nonzero exit status. If the checks cannot finish, the summary records the interruption. The standalone table writers in `analysis/` clear both verification reports in the output directory before replacing tables. Reports saved elsewhere with `--report-dir` remain snapshots of the earlier run. Rerun verification after changing the tables.

Run `python -m unittest discover -s tests` for the [regression tests](tests/). They use temporary directories. Local runs can skip tests when compilers, OpenMP or symlinks are unavailable. [GitHub Actions](.github/workflows/replication.yml) requires those prerequisites for the corresponding tests. It checks Python 3.12 and 3.13 on Linux, runs the replay on Windows, and compares all 53 tables with the published results on both platforms.

### Figures

Add `--figures` to draw 27 figures in a `figures/` subdirectory alongside the reports. For example, `python reproduce.py --verify-only --figures` reads the bundled tables and saves the plots to `reproduced/published/figures/`.

Four figures come in both PNG and SVG format.

| Figure | PNG | SVG | Plotting code |
| --- | --- | --- | --- |
| Emergence rates relative to today (Cook, Olson and Hanson et al.) | [PNG](replication_results/figures/emergence_shapes.png) | [SVG](replication_results/figures/emergence_shapes.svg) | [Emergence figures](analysis/emergence_figures.py) |
| Three skeptical priors over *q* | [PNG](replication_results/figures/skeptical_q_priors.png) | [SVG](replication_results/figures/skeptical_q_priors.svg) | [Skeptical priors](analysis/skeptical_q_priors.py) |
| Soft-cutoff prior over μ | [PNG](replication_results/figures/soft_cutoff_prior.png) | [SVG](replication_results/figures/soft_cutoff_prior.svg) | [Emergence figures](analysis/emergence_figures.py) |
| Uniform and declining priors over *q* | [PNG](replication_results/figures/quiet_fraction_priors.png) | [SVG](replication_results/figures/quiet_fraction_priors.svg) | [Quiet-fraction priors](analysis/quiet_fraction_priors.py) |

To draw just the three skeptical priors, run `python analysis/skeptical_q_priors.py` from the repository root. This saves both formats in `reproduced/figures/`.

You can also draw the following four figures directly from the repository root without rerunning the calculations.

| Figure | Command |
| --- | --- |
| [Hanson et al.’s shape](replication_results/figures/hanson_shape.png) and [Olson’s shape alongside it](replication_results/figures/olson_and_hanson_shapes.png) | `python analysis/hanson_olson_shape_figures.py` |
| [SIA weights at matched fractions](replication_results/figures/matched_fraction_weights.png) | `python analysis/matched_weight_figure.py` |
| [Emergence priors and implied frequencies per planet](replication_results/figures/emergence_priors.png) | `python analysis/emergence_prior_figure.py` |

The [Hanson emergence curve](replication_results/figures/hanson_shape.png) uses Matplotlib 3.11.2 for a pixel match. The pinned 3.10.8 draws the same curve with slightly different text placement.

The remaining PNGs show the [six Hanson joint posteriors](SIMULATIONS.md#hanson-joint-posteriors), the [Olson and Cook joint posteriors](SIMULATIONS.md#olson-and-cook-joint-posteriors), the [ten full SIA posterior figures](SIMULATIONS.md#full-sia-posterior-figures), and the [decision-date figure](SIMULATIONS.md#decision-dates-at-199-cosmic-ages) with [199 estimates per curve](replication_results/decision_dates_dense.csv).

The [essay folder](figures/essay/) holds 19 published PNGs. Ten are full SIA posterior charts, including the eight-shape comparison. The other nine are [3D figures](SIMULATIONS.md#published-3d-figures) showing the eight joint posteriors and the three-shape weight comparison. Lettering can shift slightly when redrawn. In the two [Hanson *q*–μ figures](SIMULATIONS.md#hanson-joint-posteriors), the current code leaves some cells blank where the published images show flat tiles.

To draw just the ten full posterior figures from the included CSVs, run `python analysis/essay_figures.py`. The [figure guide](SIMULATIONS.md#full-sia-posterior-figures) covers the optional `--publication` renderer and the sources of the plotted estimates. For a fresh calculation and all 27 plots in a separate directory, run `python reproduce.py --figures --out reproduced`. The [weight surfaces](SIMULATIONS.md#weight-surfaces) have separate rendering commands.

## How a history becomes a probability

For each shape, the model specifies when civilizations at our stage could appear. Of these, a fraction `p` would expand if unimpeded. The expected number of such potential launches in our past light cone is `μ = p μ₀`. A potential launch succeeds only if an earlier expansion has yet to reach its origin. Quiet expansion permits observers at our stage within its territory and prevents further launches there.

Imagine drawing a history before assigning quiet or grabby labels. If it contains `K` successful launches in our past light cone and each is independently quiet with probability `q`, the chance of seeing empty skies is `qᴷ`. If a front has reached our location, set `J = 1`; otherwise set `J = 0`. At a fixed shape and date, the numbers of matching observers, and of matching observers inside quiet territory, are proportional to `μ₀ E[qᴷ]` and `μ₀ E[qᴷ J]`. The prior-integrated probability of being inside is the ratio of the integrated weights. When `q = 0`, matching requires no launches and the empty-sky probability is exactly `exp(−p μ₀)`.

At large μ, a brute-force run can spend its entire budget generating blocked launches or miss rare empty-sky histories. The fixed-μ implementations reuse launch-count histograms across quiet fractions, integrate powers of q over prior bins, and use separate conditional or rare-event estimators where ordinary counts are insufficient. Some cells provide only an upper estimate. The spatial sampler uses a second formulation of the same empty-sky event: each would-be loud origin must be blocked. It samples relevant regions of the past light cone, uses analytic void probabilities, and samples important parameter ranges more often. Weighting each draw by the change in sampling density preserves its contribution to the prior integral. Its random scrambles provide an estimate of sampling variability. These methods make μ up to 10¹⁰ tractable. The recorded truncations, approximations and numerical bounds are described in the simulation guide and source. [Methods and commands](SIMULATIONS.md) · [Quiet occupation at fixed μ and q](OCCUPANCY.md)

The [conditional launch percentiles](SIMULATIONS.md#realized-launch-counts-and-dates) use a monotone fit to the simulated cumulative probabilities. The [diagnostics](reference/realized_quantiles.csv) show sensitivity to the fitting window, independent samples and estimated sampling errors. For the shifted Hanson curve, [a geometric argument](OCCUPANCY_PROOF.md) also bounds the probability of being outside quiet territory without simulation.

## Assumptions and provenance

Cosmic time is in Gyr, distance is comoving, and the speed of light is one. The calculation uses flat ΛCDM with H₀ = 67.4 km/s/Mpc, Ωₘ = 0.315 and Ωᵣ = 0.000092. The resulting present age is 13.79069 Gyr. The stellar-density conversion is approximately 172,931 Milky Way equivalents per comoving Gly³. Planet frequencies assume 100 billion planets per Milky Way equivalent.

The log-uniform and soft-cutoff abundance priors both have support −1 ≤ log₁₀ μ₀ ≤ 10. Their densities in log₁₀ μ₀ are constant and proportional to Φ(7 − log₁₀ μ₀), respectively. Priors A, B and C place 99%, 99.9% and 99.99% at q = 0 and distribute the remainder uniformly. One alternative puts 50% at zero, 49% uniformly below 0.999 and 1% uniformly above it. The [declining prior](CALCULATIONS.md#declining-prior-over-q) has density 2(1 − q) on [0, 1] with no point mass at zero. It gives 1% to q ≥ 90% and 0.01% to q ≥ 99%.

The simulation code was developed with GPT-6.2 Astra, GPT-6.2 Sol, GPT-6.3 Astra, and Claude Fable 5.2. Gemini Neon was also used to review the code.

The [first public upload](https://github.com/magnusvinding/sia-quiet-expansion/tree/19950c87def0b9beb90dd4790013a5aa78c40491) preserves the code as of 30 November 2026. The historical drivers in [original/](original/) include subsequent corrections. The [analysis scripts](analysis/) reuse some of those drivers to generate and check the current results.

The main Hanson curve shifts the clock by 5 Gyr. For $t>5$ Gyr its normalized rate is $h(t)=((t-5)/(t_0-5))^5$, with zero rate at earlier dates. At $p=1$ the conversion is $\mu\approx74.5448000 A$. The historical Hanson launch table uses 74.5447738, a difference of about 0.35 parts per million.

<details>
<summary><strong>For maintainers</strong></summary>

### Maintaining the code

The [simulation guide](SIMULATIONS.md#source-layout) explains how the replay uses the historical run directories. To repeat the [CI](.github/workflows/replication.yml) checks on the maintained code, run the following in a fresh virtual environment.

```sh
python -m pip install --only-binary=:all: --require-hashes -r requirements-ci.txt -c requirements.txt -c requirements-dev.txt
mypy
ruff check .
ruff format --check analysis model tests scripts videos original/mixed_prior/output_paths.py original/surfaces/plot.py reproduce.py
clang-format --dry-run --Werror model/*.cpp model/*.hpp tests/grid_contract.cpp
```

For dependency updates, review the runtime pins in [requirements.in](requirements.in) and the development pins in [requirements-dev.txt](requirements-dev.txt). With `uv` installed, run [`python scripts/refresh_dependencies.py`](scripts/refresh_dependencies.py) to synchronize the package lower bounds in [pyproject.toml](pyproject.toml), the runtime lockfile [requirements.txt](requirements.txt) and the combined hashes in [requirements-ci.txt](requirements-ci.txt). The script keeps compatible existing pins and stages both compilations before replacing any files. Review the diff and run the checks above before merging.

Source archives and wheels build in a temporary directory from the files listed in [MANIFEST.in](MANIFEST.in). Add new source and data files to that list when they should ship. On x86-64 and ARM64 Linux, CI checks the packaged files against Git, verifies binary checksums and citation metadata, then installs a wheel built from the source archive. The x86-64 job also builds a wheel directly from a checkout containing local results and a stale build directory. CI runs `CXX=clang++ sia-reproduce --resimulate-spatial` outside the checkout and compares all 53 tables with the bundled results. The historical Python drivers receive basic lint checks. CI also checks formatting for the shared output guard and the surface plotting script, and types for the shared output guard.

CI builds and checks the binary input archive with `bash scripts/package_data.sh` on Linux. When a maintainer publishes a GitHub Release, the [release workflow](.github/workflows/release-data.yml) attaches `replication-data.zip`, its SHA-256 checksum and the per-file manifest. The archive retains the paths in the tagged commit. A retry checks the tag against the original release commit and replaces the three assets of the same name.

On Linux with GNU C++, OpenMP and the sanitizer runtimes available, `bash tests/check_native.sh` checks compiler warnings and runs four small simulations with AddressSanitizer and UndefinedBehaviorSanitizer. CI also runs the independent SIA and SSA checks and compares all 224 newly sampled SSA rows with the archived estimates under Python optimization.

[Dependabot](.github/dependabot.yml) checks GitHub Actions monthly. The two Python environments accept Dependabot security updates. For routine replication upgrades, use the refresh script above and check both lockfiles and the package lower bounds. For video dependency changes, install [the video pins](videos/requirements.txt) and run [the three preview commands](videos/README.md#render-the-videos) before merging.

### Preparing a release

For a release, set the same final version in [pyproject.toml](pyproject.toml) and [CITATION.cff](CITATION.cff), and add the actual publication date as `date-released` in YYYY-MM-DD format. Run the distribution checks on that commit before tagging it. To obtain a permanent citation, archive the tagged code and data together on Zenodo and record the assigned DOI in the release notes.

</details>

## License

Magnus Vinding releases the project code under the [BSD Zero Clause License (0BSD)](LICENSE) and dedicates the project’s data and documentation to the public domain under [CC0 1.0 Universal](LICENSE-DATA-AND-DOCUMENTATION). These terms apply by content type, including inside the archived inputs.

The bundled fonts use the SIL Open Font License 1.1. See [Fira Sans](analysis/fonts/OFL-FiraSans.txt), [Liberation Sans](analysis/fonts/OFL-LiberationSans.txt), and [Inter](analysis/fonts/OFL-Inter.txt). Summary Chart Medium is an Inter derivative with interpolated glyphs for the median headings.
