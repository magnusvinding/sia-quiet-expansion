# SIA favors quiet expansion

Replication code for *SIA favors quiet expansion*. See [CITATION.cff](CITATION.cff) for citation details. Include the commit or release you used.

## Quick start

Run `python reproduce.py` to recompute the numerical results from the included simulation data. The default run repeats the prior integration and checks selected quantities against archived runs, independent estimates and analytic identities. It uses saved simulation histories and summary statistics. Generating fresh histories is a separate option.

Use Python 3.12 or 3.13 with the package versions pinned in [requirements.txt](requirements.txt). Run these commands from the folder containing this README.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
python analysis/compare_results.py reproduced
```

On Windows, use `.venv\Scripts\activate` to activate the environment from a command prompt. The default run requires only Python and the listed packages. It writes 51 result tables and two verification reports to `reproduced/` in the current directory. The final command compares the tables with the published copies in [replication_results/](replication_results/). Use `--out DIRECTORY` to choose another destination for the replay and pass that directory to the comparison command.

To run the replay from outside the checkout, install the project with `python -m pip install -e .` from the repository root in an activated environment. This also installs the pinned dependencies. You can then use `sia-reproduce` with the same options as `python reproduce.py` and import modules such as `sia_quiet_expansion.model.geometry`.

The numerical checks and regression tests also passed on Python 3.13 with NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 and Matplotlib 3.11.2. Some CSV values differed slightly due to rounding.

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

## Additional runs and figures

To regenerate the fast spatial samples for Hanson et al., Olson and Cook, run

```sh
python reproduce.py --resimulate-spatial --out resampled
```

This option needs a C++17 compiler. The wrapper looks for `g++`, `clang++` or `c++` on your path. Set `CXX` to choose a compiler explicitly. Some historical production simulations also require OpenMP.

The fast run uses 32 scrambles of 32,768 samples at each of four speed choices per benchmark shape. It checks every array before integration and reports whether the arrays match bit for bit or within numerical tolerance. CPU settings, compilers and math libraries can affect floating-point rounding even with identical package versions. The [simulation guide](SIMULATIONS.md#eight-shape-estimates-and-independent-speed-calculations) gives the tolerances and commands for independent sampling. After a successful check, the replay integrates the fresh arrays for the three benchmark shapes and the saved arrays for the other five.

Use `python reproduce.py --verify-only` to check the published results or `python reproduce.py --verify-only --out reproduced` to check your own run. Verification checks the [columns and data types](analysis/table_columns.json), row counts and unique keys in all [51 scientific CSVs](analysis/scientific_outputs.txt). The numerical checks cover selected quantities, including headline probabilities, the four paths to empty skies, all 96 speed estimates and all 144 conditional percentiles.

The separate command `python analysis/compare_results.py reproduced` compares every cell in all 51 tables with the published results. It rejects comparisons against the same directory or files linked to the published copies. GitHub Actions runs this comparison on Linux and Windows. It matches rows by key and allows for floating-point roundoff. Even very small nonzero probabilities must remain nonzero.

Of the [4,415 numerical comparisons](replication_results/verification_summary.csv), 3,291 check reproducibility against archived values or runs using the original seeds. Another 564 check consistency across tables or integration methods, 304 check analytic identities or normalization, and 256 compare independent estimators. The [numerical report](replication_results/verification.csv) includes all 58 values from the [worked examples](CALCULATIONS.md#worked-examples).

Verification clears earlier reports before checking the tables. A failed check gives a nonzero exit status. If the checks cannot finish, the summary records the interruption.

To test the verification and input handling, run `python -m unittest discover -s tests`. The [regression tests](tests/) use temporary directories. The native sampler tests run when the required compilers are available. [GitHub Actions](.github/workflows/replication.yml) runs the tests and reproduces the results on Python 3.12 and 3.13 for pull requests to `main` and pushes to `main`.

The tests cover the point-mass example, all five Appendix B rows and the cosmological-constant interval and figure. CI also renders and checks all 19 figures from `reproduce.py`. The Windows job runs the full replay with Python UTF-8 mode disabled and verifies the bundled results. It also checks native samplers on small inputs, tests replacement of spatial samples and renders a three-shape surface. The [small-q check](OCCUPANCY.md#extended-runs-at-high-abundance) compares two extrapolations with simulations extending to q = 0.0001 at μ = 10,000.

Run `python reproduce.py --verify-only --figures` to verify the existing results and write 19 PNGs to `replication_results/figures/`. These include the [six Hanson joint posteriors](SIMULATIONS.md#hanson-joint-posteriors), the [Olson and Cook joint posteriors](SIMULATIONS.md#olson-and-cook-joint-posteriors), the [ten full SIA posterior figures](SIMULATIONS.md#full-sia-posterior-figures), and the decision-date curve. The ten full posterior figures include the eight-shape comparison with numerical labels.

To draw just the ten full posterior figures from the included CSVs, run `python analysis/essay_figures.py`. For a fresh calculation and all 19 plots in a separate directory, run `python reproduce.py --figures --out reproduced`. The [weight surfaces](SIMULATIONS.md#weight-surfaces) have separate rendering commands.

## How a history becomes a probability

For each shape, the model specifies when civilizations at our stage could appear. Of these, a fraction `p` would expand if unimpeded. The expected number of such potential launches in our past light cone is `μ = p μ₀`. A potential launch succeeds only if an earlier expansion has yet to reach its origin. Quiet expansion permits observers at our stage within its territory and prevents further launches there.

Imagine drawing a history before assigning quiet or grabby labels. If it contains `K` successful launches in our past light cone and each is independently quiet with probability `q`, the chance of seeing empty skies is `qᴷ`. If a front has reached our location, set `J = 1`; otherwise set `J = 0`. At a fixed shape and date, the numbers of matching observers, and of matching observers inside quiet territory, are proportional to `μ₀ E[qᴷ]` and `μ₀ E[qᴷ J]`. The prior-integrated probability of being inside is the ratio of the integrated weights. When `q = 0`, matching requires no launches and the empty-sky probability is exactly `exp(−p μ₀)`.

At large μ, a brute-force run can spend its entire budget generating blocked launches or miss rare empty-sky histories. The fixed-μ implementations reuse launch-count histograms across quiet fractions, integrate powers of q over prior bins, and use separate conditional or rare-event estimators where ordinary counts are insufficient. Some cells provide only an upper estimate. The spatial sampler uses a second formulation of the same empty-sky event: each would-be loud origin must be blocked. It samples relevant regions of the past light cone, uses analytic void probabilities, and samples important parameter ranges more often. Weighting each draw by the change in sampling density preserves its contribution to the prior integral. Its random scrambles provide an estimate of sampling variability. These methods make μ up to 10¹⁰ tractable. The recorded truncations, approximations and numerical bounds are described in the simulation guide and source. [Methods and commands](SIMULATIONS.md) · [Quiet occupation at fixed μ and q](OCCUPANCY.md)

## Assumptions and provenance

Cosmic time is in Gyr, distance is comoving, and the speed of light is one. The calculation uses flat ΛCDM with H₀ = 67.4 km/s/Mpc, Ωₘ = 0.315 and Ωᵣ = 0.000092. The resulting present age is 13.79069 Gyr. The stellar-density conversion is approximately 172,931 Milky Way equivalents per comoving Gly³. Planet frequencies assume 100 billion planets per Milky Way equivalent.

The log-uniform and soft-cutoff abundance priors both have support −1 ≤ log₁₀ μ₀ ≤ 10. Their densities in log₁₀ μ₀ are constant and proportional to Φ(7 − log₁₀ μ₀), respectively. Priors A, B and C place 99%, 99.9% and 99.99% at q = 0 and distribute the remainder uniformly. The alternative prior puts 50% at zero, 49% uniformly below 0.999 and 1% uniformly above it.

The simulation code was developed with GPT-6.2 Astra, GPT-6.2 Sol, GPT-6.3 Astra, and Claude Fable 5.2. Gemini Neon was also used to review the code. The historical simulations and their analysis scripts are in [original/](original/). The [analysis directory](analysis/) contains the entry points that generate and check the repository’s numerical results.

### Maintaining the code

The [simulation guide](SIMULATIONS.md#source-layout) explains how the replay uses the historical run directories. Run the following in a checkout to repeat the [CI](.github/workflows/replication.yml) style checks. The formatting checks cover the maintained code. Replication itself needs neither formatter.

```sh
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check analysis model tests reproduce.py
clang-format --dry-run --Werror model/*.cpp model/*.hpp
```

On Linux with GNU C++, OpenMP and the sanitizer runtimes available, `bash tests/check_native.sh` checks compiler warnings and runs four small simulations with AddressSanitizer and UndefinedBehaviorSanitizer. CI also runs the independent SSA validation and compares all 224 newly sampled rows with the archived estimates under Python optimization. [Dependabot](.github/dependabot.yml) checks monthly for Python dependency and GitHub Actions updates.

## License

Magnus Vinding releases the project code under the [BSD Zero Clause License (0BSD)](LICENSE) and dedicates the project’s data and documentation to the public domain under [CC0 1.0 Universal](LICENSE-DATA-AND-DOCUMENTATION). These terms apply by content type, including inside the archived inputs.
