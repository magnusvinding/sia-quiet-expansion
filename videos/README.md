# Videos for *[SIA favors quiet expansion](https://magnusvinding.com/2026/12/19/sia-favors-quiet-expansion/)*

The videos appear in the essay in the order below. The [exhibit index](../EXHIBITS.md) places each video alongside the related figures and tables.

| Video on YouTube | Essay section | Duration | Source | Command from the repository root |
| --- | --- | --- | --- | --- |
| [Turning up the emergence rate](https://www.youtube.com/watch?v=Gg_oTp_cQf4) | Varying μ and q | 42.2 s | [Script](emergence_rate.py) | `./videos/make_videos.sh emergence-rate` |
| [Two ways to be non-grabby](https://www.youtube.com/watch?v=6j2r7CJqd_g) | Varying p and comparing the separate influences of q and p | 35.2 s | [Script](same_universe.py) | `./videos/make_videos.sh same-universe` |
| [Two rules for going loud](https://www.youtube.com/watch?v=TaluS_YtV4w) | Appendix B: How long might a quiet phase last? | 32.8 s | [Script](signal_waits.py) | `./videos/make_videos.sh signal-waits` |

## Render the videos

Rendering is optional and independent of [reproduce.py](../reproduce.py). The commands below use Linux, Bash, Python 3.12, a C99 compiler and FFmpeg with the `libx264` encoder. The scripts compile the C code automatically with `cc`. Set `CC` to select another compiler, for example `export CC=clang`.

Install the [Inter](https://rsms.me/inter/) fonts. The scripts look for `Inter-Regular.otf`, `Inter-Medium.otf`, `Inter-SemiBold.otf` and `Inter-Bold.otf` in `/usr/share/fonts/opentype/inter/`. If the files are elsewhere, run `export INTER_FONT_DIR="/path/to/the/otf/folder"` in the same shell.

From the repository root, create a Python environment and run the [rendering script](make_videos.sh).

```sh
python3.12 -m venv videos/.venv
source videos/.venv/bin/activate
python3 -m pip install -r videos/requirements.txt
./videos/make_videos.sh
```

The script saves each video under its title in `videos/out/` as an H.264 MP4 at 1920 × 1080 and 30 frames per second. Temporary scenes and test frames go to `videos/scenes/`. A repeat run replaces the corresponding outputs. Font and encoder versions can affect the exact files.

For a quick check, run the following commands with the video dependencies and fonts installed. These generate eight preview frames in `videos/scenes/`, including one in `signal_waits/`. They do not encode MP4s.

```sh
python3 videos/emergence_rate.py test
python3 videos/same_universe.py test
python3 videos/signal_waits.py --test
```

## Turning up the emergence rate

The map shows a slice through the 3D model today, 24 billion light-years (Gly) across. As μ rises from 0.1 to 10¹⁰, the same potential launch sites get earlier launch dates. Blue territories originate from launches in our past light cone and pale territories from launches outside it. [sim3d.c](lib/sim3d.c) simulates expansion and draws the slice.

The charts show averages across possible histories. The upper chart compares the expected number of would-be launches μ with the expected number of actual launches E[K]. The lower chart gives the relative SIA weight e μ E[qᴷ], normalized to the all-grabby peak at μ = 1.

For q > 0 and μ ≤ 10⁶, the animation combines the calculated mean of K with the spread in the [original Monte Carlo samples](coneK_3d_v05.npz). Above that rate it uses a normal approximation with variance 2.7 E[K]. For q = 0 it uses the exact empty-sky probability exp(−μ). See the essay’s [point estimates](../replication_results/hanson_point_weights.csv) and [launch statistics](../replication_results/hanson_launch_statistics.csv) for the numerical results.

Run `python3 videos/emergence_rate.py test` to draw four test frames and check the values. At μ = 10¹⁰, the expected number of actual launches is about 302,389. With q = 99.999%, about 4.86% of potential observers see empty skies. At μ = 10,000 and q = 99.9%, the animated curve gives a relative weight of about 8,157 and the essay’s estimate rounds to 8,158.

To generate fresh samples, run `python3 videos/make_coneK.py`. The [sampling script](make_coneK.py) uses [conemc.c](lib/conemc.c) and different random seeds from the original run. It writes `videos/out/coneK_3d_v05.npz`, leaving the input used by the animation intact.

## Two ways to be non-grabby

Both panels use the same potential civilizations at μ₀ = 10,000 in a 2D model. In each panel, 0.1% have a grabby disposition. The remaining 99.9% never expand on the left and expand quietly if unimpeded on the right. [box2d.c](lib/box2d.c) simulates a 52 Gly box around the 13 Gly window. Light from grabby launches outside the window can therefore enter the picture.

Each non-grabby civilization that arises without launching appears as a small blue dot. The dot fades within 120 million years of simulated time and disappears sooner if grabby territory reaches it.

The [seed search](scan_seeds.py) selected a run with the first potential civilization in the window between 5.90 and 6.15 Gyr, no grabby launch in the right window and empty skies over 76.2–77.8% of that window today. Run `python3 videos/scan_seeds.py 3174 3175 60` to check the selected seed. Run `python3 videos/same_universe.py test` to check the counts, test for dots inside grabby territory and draw three frames.

The closing comparison uses averages across histories. On the left the empty-sky probability is exp(−10) ≈ 0.0045%. On the right, 4,000 simulated past light cones give about 77%. The resulting factor of **17,000** applies to this 2D model at this emergence rate. The [3D estimate](../replication_results/hanson_point_weights.csv) at the same rate gives about 30% on the right and a factor of **6,600**.

## Two rules for going loud

The [launch and rasterization code](lib/qsim.c) computes the accepted launch sites and the first two arrival times at each pixel.

The [Appendix B animation](signal_waits.py) includes its own C simulation of quiet expansion in 2D. In both panels, every location begins broadcasting at a cosmic age of 5.8 Gyr. The left panel waits to hear from everyone who could still reach the center. The right panel waits for replies from everyone who could still reach the center at the transition. The circles could be centered [anywhere in any territory](../CALCULATIONS.md#why-the-single-point-calculation-applies-to-whole-territories) and the two transition dates would be the same.

The transition dates are **16.8 Gyr** and **23.8 Gyr** after the Big Bang. Run `python3 original/appendix_b/timing.py` to compare them with the first and last rows of the [independent timing calculation](../original/appendix_b/timing.py). The table uses the present age minus 8 Gyr for its example, while the animation uses exactly 5.8 Gyr. The dates agree to the displayed precision.

## Shared assumptions

All three use flat ΛCDM with H₀ = 67.4 km/s/Mpc, Ωₘ = 0.315 and Ωᵣ = 9.2 × 10⁻⁵. Distances are comoving. The emergence rate follows Hanson et al.’s shape with a start time of 5 Gyr. Expansion proceeds at 0.5c and the first expansionist to arrive claims a location. The [shared helpers](simcore.py) handle cosmology, launch statistics, drawing and encoding for *Turning up the emergence rate* and *Two ways to be non-grabby*. The Appendix B script computes its own cosmological horizon distances.
