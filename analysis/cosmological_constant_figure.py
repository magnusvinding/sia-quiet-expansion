"""Figure: the anthropic prediction of the cosmological constant.

Draws a figure in four parts:

  * a bar spanning positive values of the cosmological constant, from far below
    the observed value up to quantum field theory's naive estimate (taken here
    as the Planck density), on a logarithmic axis;
  * a zoom showing how galactic matter (matter that ends up in galaxies) is
    spread across values of the constant, computed with the method of
    Martel, Shapiro & Weinberg (1998), "Likely values of the cosmological
    constant", ApJ 492, 29 (arXiv:astro-ph/9701099), using today's
    cosmological parameters (Planck 2018) in place of their 1997 inputs;
  * under the zoom, a row of boxes giving the relative number of regions in
    each order of magnitude of the constant under the flat prior;
  * at the bottom, the share of a single region's matter that forms galaxies
    at each value of the constant. That share only falls as the constant
    grows. The curve in the zoom still rises at first because, with every
    value equally likely beforehand, each order of magnitude holds ten times
    as many regions as the one before;
  * below everything, a note stating the two assumptions behind the zoom's
    (blue) curve: the roughly uniform prior, and observers in proportion to
    galactic matter.

Model (Martel, Shapiro & Weinberg 1998)
---------------------------------------
1. Regions share our early universe and differ only in the cosmological
   constant. The prior is flat in the vacuum energy density rho_V: Martel et
   al. argue that it is roughly uniform over the narrow range in which
   galaxies can form, and treat it as exactly uniform there.
2. A spherical fluctuation collapses only if the linear overdensity delta of
   its core, at an early time when the mean matter density is rho_bar, obeys
       delta >= delta_min = (729 rho_V / (500 rho_bar))^(1/3)   (Weinberg 1987).
   rho_bar * delta^3 does not change during matter domination, so delta can be
   taken as the linear overdensity extrapolated to today as if there were no
   cosmological constant, with rho_bar today's mean matter density.
3. Each fluctuation is a core surrounded by a compensating shell, with
   s = (core volume) / (shell volume). Matter from the shell falls in as well,
   and the share of the fluctuation's matter that collapses is
       F = s delta / (delta_min + s delta).
   (Martel et al. drop a term of relative size delta_min from the numerator,
   which is tiny at the early time where delta is defined.) As they do for
   our universe, we take s = 1.
4. The core overdensities follow a half-Gaussian on delta > 0,
       N(delta) = (2/pi)^(1/2) / sigma * exp(-delta^2 / (2 sigma^2)),
   normalised to one over positive delta (their eqs. 9 and 21), with sigma the
   rms linear fluctuation smoothed with a Gaussian filter of radius
   R_G = 1 Mpc (their main case). The share of a region's matter that forms
   galaxies is
       nu(rho_V) = integral from delta_min to infinity of F N(delta) d delta,
   which tends to 1 as the constant goes to zero. nu is the curve in the
   lower panel.
5. The curve in the zoom is the flat prior times nu. Martel et al. take the
   number of observers to be proportional to galactic matter; this script
   makes no separate estimate of observers.

check_against_paper() recomputes the constants that Martel et al. publish for
s = 1 (the mean of rho_V, and its median, 5th and 95th percentiles), and the
script prints them beside the paper's values.

Inputs: Planck 2018 parameters, the Eisenstein & Hu (1998) no-wiggle transfer
function, and R_G = 1 Mpc (FILTER_RADIUS below; the results depend on it).
Radiation after recombination is neglected, as in Martel et al. They
normalised the power spectrum to COBE with 1997 parameters, so the numbers here
differ from theirs; the method is the same.

Requires NumPy and Matplotlib. From the repository root, run
`python analysis/cosmological_constant_figure.py`.
Use --out DIRECTORY to choose the figure directory.
"""

import argparse
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure

import numpy as np

DEFAULT_OUT = Path("reproduced") / "figures"
FILTER_RADIUS = 1.0  # Mpc (comoving), Gaussian filter: Martel et al.'s main case
SHAPE_S = 1.0  # core volume / shell volume: Martel et al.'s choice
BAND = (0.025, 0.975)  # central 95% of all galactic matter

# ---------------------------------------------------------------- cosmology
# Planck 2018, flat LCDM, radiation neglected
h, Om, Ob, ns, sigma8, Tcmb = 0.674, 0.315, 0.0493, 0.965, 0.811, 2.7255
OL = 1 - Om
om, ob, fb = Om * h * h, Ob * h * h, Ob / Om

# Eisenstein & Hu (1998) no-wiggle transfer function, k in 1/Mpc
s_h = 44.5 * np.log(9.83 / om) / np.sqrt(1 + 10 * ob**0.75)
aG = 1 - 0.328 * np.log(431 * om) * fb + 0.38 * np.log(22.3 * om) * fb**2


def transfer(k: np.ndarray) -> np.ndarray:
    """Evaluate the smooth matter transfer function for wavenumbers in inverse Mpc."""
    gamma_eff = Om * h * (aG + (1 - aG) / (1 + (0.43 * k * s_h) ** 4))
    q = (k / h) * (Tcmb / 2.7) ** 2 / gamma_eff
    L0 = np.log(2 * np.e + 1.8 * q)
    C0 = 14.2 + 731 / (1 + 62.5 * q)
    return L0 / (L0 + C0 * q * q)


def tophat(x: np.ndarray) -> np.ndarray:
    """Fourier transform of a unit spherical top-hat for positive arguments."""
    return 3 * (np.sin(x) - x * np.cos(x)) / x**3


def gaussian(x: np.ndarray) -> np.ndarray:
    """Gaussian smoothing window as a function of wavenumber times radius."""
    return np.exp(-x * x / 2)


@cache
def fluctuation_scales() -> tuple[float, float, float]:
    """Calculate the spectrum and growth factor only when requested."""
    lnk = np.linspace(np.log(1e-5), np.log(1e3), 40001)
    k = np.exp(lnk)
    Pk = k**ns * transfer(k) ** 2

    def sigma_unnormalised(R: float, window: Callable[[np.ndarray], np.ndarray]) -> float:
        """rms linear fluctuation smoothed with the given window of radius R (Mpc)."""
        return np.sqrt(np.trapezoid(k**3 * Pk * window(k * R) ** 2 / (2 * np.pi**2), lnk))

    # normalised to sigma8 (top-hat, 8 Mpc/h); smoothed with Martel et al.'s Gaussian filter
    sigma_today = sigma8 / sigma_unnormalised(8 / h, tophat) * sigma_unnormalised(FILTER_RADIUS, gaussian)

    # Growth of fluctuations to today, relative to a universe with no cosmological
    # constant (normalised so that growth equals the scale factor at early times).
    a = np.linspace(1e-6, 1, 400001)
    E = np.sqrt(Om * a**-3 + OL)
    growth = 2.5 * Om * E[-1] * np.trapezoid(1 / (a * E) ** 3, a)
    sigma_E = sigma_today / growth  # extrapolated as if there were no constant
    return sigma_today, growth, sigma_E


@cache
def _collapse_quadrature() -> tuple[np.ndarray, np.ndarray]:
    """Resolve the sharp transition near the threshold when delta_min << sigma."""
    # With v = (delta - delta_min)/sigma = 12 x^6, the omitted half-normal
    # tail is below 4e-33. The open quadrature nodes avoid the 0/0 endpoint.
    nodes, weights = np.polynomial.legendre.leggauss(120)
    x = (nodes + 1) / 2
    v = 12 * x**6
    weights = weights * (36 * x**5 * np.sqrt(2 / np.pi))
    v.setflags(write=False)
    weights.setflags(write=False)
    return v, weights


def collapsed_share(delta_min: float | np.ndarray, sigma: float, s: float = SHAPE_S) -> np.ndarray:
    """Martel et al.'s share of matter that collapses: the mean of
    F = s*delta / (delta_min + s*delta) over Gaussian delta >= delta_min."""
    v, weights = _collapse_quadrature()
    threshold = np.atleast_1d(np.asarray(delta_min, dtype=float)) / sigma
    tm = threshold[..., None]
    t = tm + v
    result = (np.exp(-0.5 * t**2) * (s * t / (tm + s * t))) @ weights
    return np.where(threshold == 0, 1.0, result)


def galaxy_share(y: float | np.ndarray) -> np.ndarray:
    """Share of a region's matter that ever forms galaxies, when the
    cosmological constant is y times ours. It only falls as y grows."""
    y = np.asarray(y, dtype=float)
    delta_min = (729 / 500 * y * OL / Om) ** (1 / 3)
    _, _, sigma_E = fluctuation_scales()
    return collapsed_share(delta_min.ravel(), sigma_E).reshape(y.shape)


def check_against_paper() -> tuple[float, dict[float, float]]:
    """With sigma = 1, recompute the constants Martel et al. publish for s = 1:
    the mean of rho_V in units of sigma^3 rho_bar, and the median, 5th and
    95th percentiles in units of that mean."""
    lg = np.linspace(-9, 4, 13001)
    d_min = 10.0**lg  # delta_min, with sigma = 1
    rho = 500 / 729 * d_min**3  # rho_V / rho_bar
    w = collapsed_share(d_min, 1.0) * rho * 3 * np.log(10)  # per unit log10(delta_min)
    c = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(lg))])
    mean = np.trapezoid(w * rho, lg) / c[-1]
    c /= c[-1]
    pct = {p: float(np.interp(p, c, rho)) / mean for p in (0.5, 0.05, 0.95)}
    return mean, pct


@cache
def distribution() -> tuple[float, float, float, float, float, float]:
    """Integrate the flat-prior distribution of galactic matter on a logarithmic grid."""
    log_y = np.linspace(-9, 6, 15001)
    y_grid = 10.0**log_y
    dP = galaxy_share(y_grid) * y_grid * np.log(10)  # per unit log10(y)
    cdf = np.concatenate([[0], np.cumsum(0.5 * (dP[1:] + dP[:-1]) * np.diff(log_y))])
    total = cdf[-1]
    cdf /= total
    q_lo, q_med, q_hi = (float(np.interp(p, cdf, y_grid)) for p in (BAND[0], 0.5, BAND[1]))
    share_below_ours = float(np.interp(0.0, log_y, cdf))
    mean_y = float(np.trapezoid(dP * y_grid, log_y) / total)
    return q_lo, q_med, q_hi, total, share_below_ours, mean_y


# Quantum field theory's naive estimate: the Planck density, relative to ours
c, hbar, G, Mpc = 2.99792458e8, 1.054571817e-34, 6.67430e-11, 3.0856775814913673e22
rho_lambda = OL * 3 * (h * 100e3 / Mpc) ** 2 / (8 * np.pi * G)  # kg / m^3
naive_ratio = (c**5 / (hbar * G**2)) / rho_lambda

# layout, in inches
ZOOM_H, LOWER_H = 2.443, 0.585  # heights of the zoom and the lower panel
ZOOM_Y_PER_IN = 0.935 / 2.47  # zoom's y-axis units per inch
LOWER_Y_PER_IN = 1.15 / 0.54  # lower panel's y-axis units per inch
ZOOM_HEADING_PAD = 0.111  # from the top of the zoom's axes to its heading
LOWER_HEADING_PAD = 0.038  # from the top of the lower panel's axes to its heading

RISE_NOTE = (
    "Calculated from Martel et al.'s (1998) model using Planck 2018 parameters. The blue graph rises\n"
    "because Martel et al. assume a roughly uniform prior, and hence 10× to 100× holds ten times as\n"
    "many regions as 1× to 10×. They also assume that observers are proportional to galactic matter,\n"
    "even when a much smaller share of matter forms galaxies. Both assumptions are debatable."
)


def make_figure() -> "Figure":
    """Draw the observer-weighted distribution and its close-up on a single canvas."""
    import matplotlib.pyplot as plt

    with plt.rc_context(
        {
            "font.family": ["sans-serif"],
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.6,
            "patch.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.size": 3,
            "xtick.major.width": 0.6,
            "ytick.major.size": 3,
            "ytick.major.width": 0.6,
        }
    ):
        return _draw_figure()


def _draw_figure() -> "Figure":
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch, Rectangle

    q_lo, _, q_hi, total, _, _ = distribution()
    PALE, BLUE, LINE, ORANGE, GREY, EMPTY, DARK = (
        "#DCE8F3",
        "#9CC0E2",
        "#2F6FA7",
        "#C8500A",
        "#555555",
        "#EFEFEF",
        "#222222",
    )
    small = plt.rcParams["legend.fontsize"]

    log_x = np.linspace(-2, 4, 1201)
    x = 10**log_x
    region_share = galaxy_share(x)  # share of a region's matter in galaxies
    region_share_ours = float(galaxy_share(1.0))
    density = np.log(10) * x * region_share / total  # share of all galactic matter per order of magnitude
    peak = density.max()
    density_ours = float(np.interp(0.0, log_x, density))

    # Heights in inches for the bar, zoom, boxes, lower panel, note and intervening gaps.
    heights = [0.47, 0.425, ZOOM_H, 0.16, 0.21, 0.125, LOWER_H, 0.56, 0.61]
    top_in, bottom_in = 0.62, 0.02
    H = sum(heights) + top_in + bottom_in
    fig = plt.figure(figsize=(7.2, H))
    gs = fig.add_gridspec(
        len(heights),
        1,
        height_ratios=heights,
        hspace=0,
        left=0.125,
        right=0.9,
        top=1 - top_in / H,
        bottom=bottom_in / H,
    )
    bar = fig.add_subplot(gs[0])
    zoom = fig.add_subplot(gs[2])
    boxes = fig.add_subplot(gs[4])
    lower = fig.add_subplot(gs[6])
    foot = fig.add_subplot(gs[8])

    # top bar: 1e-6 to 1e126 times our value
    bar.set_xscale("log")
    bar.set_xlim(1e-6, 1e126)
    bar.set_ylim(0, 1)
    bar.axvspan(1e-6, q_lo, color=PALE, lw=0)
    bar.axvspan(q_lo, q_hi, color=BLUE, lw=0)
    bar.axvspan(q_hi, 1e3, color=PALE, lw=0)
    bar.axvspan(1e3, 1e126, color=EMPTY, lw=0)
    bar.plot([1, 1], [0, 1], color=ORANGE, lw=1.3, solid_capstyle="butt", zorder=5)
    bar.text(1e8, 0.5, "Too large for galaxies to form", ha="left", va="center", color=GREY, fontsize=small)
    bar.plot([naive_ratio, naive_ratio], [0, 1], color=DARK, lw=1.8, solid_capstyle="butt")
    bar.plot([naive_ratio], [-0.22], marker="^", ms=6, color=DARK, clip_on=False, zorder=7)
    bar.text(
        naive_ratio / 10**2.6,
        -0.24,
        "Naive estimate",
        ha="right",
        va="center",
        color=DARK,
        fontsize=small,
        clip_on=False,
    )
    bar.set_yticks([])
    bar.spines["left"].set_visible(False)
    bar.xaxis.set_ticks_position("top")
    bar.spines["top"].set_visible(True)
    bar.spines["bottom"].set_visible(False)
    bar.set_xticks([1e20, 1e40, 1e60, 1e80, 1e100, 1e120])
    bar.set_xticklabels([rf"$10^{{{n}}}$×" for n in (20, 40, 60, 80, 100, 120)])
    bar.minorticks_off()
    bar.tick_params(axis="x", which="minor", top=False, bottom=False)
    bar.set_title(
        r"Quantum field theory's naive estimate is over $10^{120}$ times the observed value",
        loc="center",
        pad=10,
    )
    bar.add_patch(
        Rectangle((1e-2, 0), 1e4 - 1e-2, 1, fill=False, ec="#777777", lw=0.7, clip_on=False, zorder=6)
    )

    # zoom, boxes and lower panel share one axis: 0.01 to 10,000 times our value
    for panel in (zoom, boxes, lower):
        panel.set_xscale("log")
        panel.set_xlim(1e-2, 1e4)
        panel.minorticks_off()
        panel.tick_params(axis="x", which="minor", bottom=False)
    for panel in (zoom, lower):
        panel.set_xticks([1e-2, 1e-1, 1, 10, 100, 1e3, 1e4])
        panel.set_xticklabels(["0.01×", "0.1×", "1×", "10×", "100×", "1000×", "10000×"])

    # zoom: how all galactic matter is spread across values of the constant
    Y_TOP = ZOOM_H * ZOOM_Y_PER_IN
    zoom.fill_between(x, density, color=PALE, lw=0)
    inside = (x >= q_lo) & (x <= q_hi)
    zoom.fill_between(x[inside], density[inside], color=BLUE, lw=0)
    zoom.plot(x, density, color=LINE, lw=1.2)
    zoom.set_ylim(0, Y_TOP)
    zoom.tick_params(axis="x", labelbottom=False)
    zoom.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    zoom.set_yticklabels(["0%", "20%", "40%", "60%", "80%"])
    zoom.spines["left"].set_bounds(0, 0.8)
    zoom.set_ylabel("Share of all galactic matter\nper order of magnitude", y=0.8 / Y_TOP / 2)
    zoom.text(
        0.5,
        1 - ZOOM_HEADING_PAD / ZOOM_H,
        "Anthropic reasoning predicted a narrow range, with our value inside it",
        transform=zoom.transAxes,
        ha="center",
        va="top",
        fontsize=plt.rcParams["axes.titlesize"],
    )
    zoom.plot([1, 1], [0, density_ours], color=ORANGE, lw=1.4)
    zoom.plot([1], [density_ours], "o", color=ORANGE, ms=5, zorder=5)
    zoom.annotate(
        "Our universe",
        xy=(1, density_ours),
        xytext=(1, peak * 0.60),
        ha="center",
        va="bottom",
        color=ORANGE,
        arrowprops=dict(arrowstyle="-", lw=0.7, color=ORANGE, shrinkA=1, shrinkB=3),
    )
    zoom.text(
        12,
        peak * 0.24,
        f"{100 * (BAND[1] - BAND[0]):.0f}% of all\ngalactic matter",
        ha="center",
        va="center",
        color="#16324A",
        fontsize=small,
    )
    zoom.text(
        1374,
        peak * 0.40,
        "Almost no\ngalaxies form",
        ha="center",
        va="center",
        multialignment="center",
        color=GREY,
        fontsize=small,
    )

    # row of region counts, one box per order of magnitude (relative to the first box)
    boxes.set_ylim(0, 1)
    shades = np.linspace(0.955, 0.80, 6)
    for i, e in enumerate(range(-2, 4)):
        boxes.axvspan(10.0**e, 10.0 ** (e + 1), color=str(shades[i]), lw=0)
        if i:
            boxes.axvline(10.0**e, color="white", lw=1.0)
        boxes.text(
            10.0 ** (e + 0.5), 0.47, f"{10**i:,}", ha="center", va="center", color=DARK, fontsize=small
        )
    boxes.set_xticks([])
    boxes.set_yticks([])
    for spine in boxes.spines.values():
        spine.set_visible(False)
    boxes.text(
        -0.012,
        0.47,
        "Regions",
        transform=boxes.transAxes,
        ha="right",
        va="center",
        color=GREY,
        fontsize=small,
    )

    # lower panel: the share of one region's matter that forms galaxies only falls
    lower.plot(x, region_share, color=GREY, lw=1.2)
    lower.set_ylim(0, LOWER_H * LOWER_Y_PER_IN)
    lower.set_yticks([0, 0.5, 1])
    lower.set_yticklabels(["0%", "50%", "100%"])
    lower.spines["left"].set_bounds(0, 1)
    lower.set_xlabel("Cosmological constant relative to ours")
    lower.plot([1, 1], [0, region_share_ours], color=ORANGE, lw=1.4)
    lower.plot([1], [region_share_ours], "o", color=ORANGE, ms=5, zorder=5)
    lower.text(
        0.5,
        1 - LOWER_HEADING_PAD / LOWER_H,
        "Share of a region's matter that forms galaxies",
        transform=lower.transAxes,
        ha="center",
        va="top",
        fontsize=plt.rcParams["axes.titlesize"],
    )

    # lines linking the boxed part of the bar to the zoom
    for x_bar, x_zoom in ((1e-2, 0), (1e4, 1)):
        fig.add_artist(
            ConnectionPatch(
                xyA=(x_bar, 0),
                coordsA=bar.transData,
                xyB=(x_zoom, 1),
                coordsB=zoom.transAxes,
                color="#777777",
                lw=0.7,
            )
        )

    # note at the bottom: the two assumptions behind the blue graph. Its left
    # edge is level with the left edge of the lower panel's tick labels.
    foot.axis("off")
    fig.canvas.draw()
    x_left = min(t.get_window_extent().x0 for t in lower.get_yticklabels() if t.get_text())
    x_note = foot.transAxes.inverted().transform((x_left, 0))[0]
    foot.text(x_note, 1, RISE_NOTE, transform=foot.transAxes, ha="left", va="top", color=GREY, fontsize=small)
    return fig


def main(argv: list[str] | None = None) -> None:
    """Print the model checks and save the cosmological constant figure."""
    from .paths import output_directory

    parser = argparse.ArgumentParser(description="Plot galactic matter versus the cosmological constant.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="PNG output directory")
    args = parser.parse_args(argv)
    try:
        args.out = output_directory(args.out, "*.png")
        args.out.mkdir(parents=True, exist_ok=True)
        output = args.out / "cosmological_constant_observers.png"
    except (OSError, ValueError) as error:
        parser.error(str(error))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sigma_today, growth, sigma_E = fluctuation_scales()
    q_lo, q_med, q_hi, _, share_below_ours, mean_y = distribution()
    mean, pct = check_against_paper()
    print("check against Martel et al. (s = 1):")
    print(f"  mean rho_V / (sigma^3 rho_bar): {mean:.4f}   (paper 3.0103)")
    print(f"  median / mean: {pct[0.5]:.5f}   (paper 0.49335)")
    print(f"  5th / 95th percentile / mean: {pct[0.05]:.5f} / {pct[0.95]:.4f}   (paper 0.01959 / 3.6914)")
    print(
        f"sigma (Gaussian filter, R_G = {FILTER_RADIUS:g} Mpc): today {sigma_today:.3f}, "
        f"extrapolated without the constant {sigma_E:.3f}; growth factor {growth:.4f}"
    )
    print(f"mean over all galactic matter: {mean_y:.1f}x our value")
    print(
        f"central {100 * (BAND[1] - BAND[0]):.0f}%: {q_lo:.2f}x to {q_hi:.0f}x our value; median {q_med:.1f}x"
    )
    print(f"share at or below our value: {100 * share_below_ours:.1f}%")
    print(f"naive estimate: 10^{np.log10(naive_ratio):.1f} times our value")
    print(
        "share of a region's matter that forms galaxies: "
        + ", ".join(f"{100 * float(galaxy_share(v)):.1f}% at {v:g}x" for v in (0.01, 0.1, 1, 10, 100, 1000))
    )
    fig = make_figure()
    try:
        fig.savefig(output, dpi=400, bbox_inches="tight")
    finally:
        plt.close(fig)
    print(f"saved {output}")


if __name__ == "__main__":
    if not TYPE_CHECKING and __spec__ is None:
        from _checkout import source_spec

        __spec__ = source_spec(__file__)
    main()
