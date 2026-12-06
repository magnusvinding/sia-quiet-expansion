"""Figure: the anthropic prediction of the cosmological constant.

Draws a figure in four parts:

  * a bar spanning positive values of the cosmological constant, from far below
    the observed value up to quantum field theory's naive estimate (taken here
    as the Planck density), on a logarithmic axis;
  * a zoom showing how galactic matter (matter that ends up in galaxies) is
    spread across values of the constant, in a simplified version of the
    calculation in Martel, Shapiro & Weinberg (1998), "Likely values of the
    cosmological constant", ApJ 492, 29;
  * a row of numbers under the zoom: the relative number of regions in each
    order of magnitude (tenfold range) of the constant. Every value is taken
    to be equally likely beforehand, and each order of magnitude spans ten
    times as many values as the one before (10 to 100 spans 90, 1 to 10 spans
    9), so it holds ten times as many regions. This is why the curve in the
    zoom rises at first;
  * a lower panel with the share of a single region's matter that forms
    galaxies at each value of the constant. That share only falls as the
    constant grows, which is why the curve in the zoom falls again.

This is a simplified reconstruction, not a reproduction of their calculation.

Model
-----
1. Regions share our early universe and differ only in the cosmological
   constant. Every positive value is equally likely beforehand (flat prior).
   Martel et al. assume only that the prior is smooth with nothing special at
   zero, which makes it roughly uniform over this narrow range; like this
   script, they then take it as constant in the calculation.
2. A density fluctuation eventually collapses only if the vacuum energy
   density satisfies  rho_V <= (500/729) * rho_bar * delta^3  (Weinberg 1987),
   where delta is its linear overdensity at an early time when the mean matter
   density is rho_bar. The product rho_bar * delta^3 does not change during
   matter domination, so it can be written with the linear overdensity
   extrapolated to today as if there were no cosmological constant.
3. The expected share of a region's matter that ends up in galaxy-sized halos
   is the Press-Schechter fraction  erfc(delta_min / (sqrt(2) * sigma)),  with
   sigma the rms linear fluctuation on the chosen galaxy mass scale. This is
   the curve in the lower panel.
4. The curve in the zoom is the flat prior times that share. Martel et al. take
   the number of observers to be proportional to galactic matter; this script
   makes no separate estimate of observers.

Inputs: Planck 2018 parameters, the Eisenstein & Hu (1998) no-wiggle transfer
function, and a galaxy mass of 1e12 solar masses (GALAXY_MASS below; the
results depend on it).

Requires NumPy and Matplotlib. From the repository root, run
    python analysis/cosmological_constant_figure.py
The figure is saved in replication_results/figures/.
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, Rectangle

trapz = getattr(np, "trapezoid", None) or np.trapz

OUTPUT = Path("replication_results/figures/cosmological_constant_observers.png")
GALAXY_MASS = 1e12          # solar masses
BAND = (0.025, 0.975)       # central 95% of all galactic matter

# ---------------------------------------------------------------- cosmology
# Planck 2018, flat LCDM, radiation neglected
h, Om, Ob, ns, sigma8, Tcmb = 0.674, 0.315, 0.0493, 0.965, 0.811, 2.7255
OL = 1 - Om
om, ob, fb = Om * h * h, Ob * h * h, Ob / Om

# Eisenstein & Hu (1998) no-wiggle transfer function, k in 1/Mpc
s_h = 44.5 * np.log(9.83 / om) / np.sqrt(1 + 10 * ob**0.75)
aG = 1 - 0.328 * np.log(431 * om) * fb + 0.38 * np.log(22.3 * om) * fb**2


def transfer(k):
    gamma_eff = Om * h * (aG + (1 - aG) / (1 + (0.43 * k * s_h) ** 4))
    q = (k / h) * (Tcmb / 2.7) ** 2 / gamma_eff
    L0 = np.log(2 * np.e + 1.8 * q)
    C0 = 14.2 + 731 / (1 + 62.5 * q)
    return L0 / (L0 + C0 * q * q)


def tophat(x):
    return 3 * (np.sin(x) - x * np.cos(x)) / x**3


lnk = np.linspace(np.log(1e-5), np.log(1e3), 40001)
k = np.exp(lnk)
Pk = k**ns * transfer(k) ** 2


def sigma_unnormalised(R):
    """rms linear fluctuation in a top-hat sphere of radius R (Mpc)."""
    return np.sqrt(trapz(k**3 * Pk * tophat(k * R) ** 2 / (2 * np.pi**2), lnk))


rho_m0 = Om * 2.775e11 * h * h                                  # Msun / Mpc^3
R_gal = (3 * GALAXY_MASS / (4 * np.pi * rho_m0)) ** (1 / 3)     # Mpc
sigma_today = sigma8 / sigma_unnormalised(8 / h) * sigma_unnormalised(R_gal)

# Growth of fluctuations to today, relative to a universe with no cosmological
# constant (normalised so that growth equals the scale factor at early times).
a = np.linspace(1e-6, 1, 400001)
E = np.sqrt(Om * a**-3 + OL)
growth = 2.5 * Om * E[-1] * trapz(1 / (a * E) ** 3, a)
sigma_E = sigma_today / growth      # extrapolated as if there were no constant

_erfc = np.vectorize(math.erfc)


def galaxy_share(y):
    """Expected share of a region's matter that ever forms galaxies, when the
    cosmological constant is y times ours. It only falls as y grows."""
    delta_min = (729 / 500 * y * OL / Om) ** (1 / 3)
    return _erfc(delta_min / (np.sqrt(2) * sigma_E))


# Distribution of all galactic matter over y, with a flat prior in y.
# Integrate on a grid in u = y^(1/3) so that small y is well resolved.
u = np.linspace(0, 40, 400001)
y_grid = u**3
weight = galaxy_share(y_grid) * 3 * u * u
cdf = np.concatenate([[0], np.cumsum(0.5 * (weight[1:] + weight[:-1]) * np.diff(u))])
total = cdf[-1]
cdf /= total
q_lo, q_med, q_hi = (float(np.interp(p, cdf, y_grid)) for p in (BAND[0], 0.5, BAND[1]))
share_below_ours = float(np.interp(1.0, y_grid, cdf))

# Quantum field theory's naive estimate: the Planck density, relative to ours
c, hbar, G, Mpc = 2.99792458e8, 1.054571817e-34, 6.67430e-11, 3.0856775814913673e22
rho_lambda = OL * 3 * (h * 100e3 / Mpc) ** 2 / (8 * np.pi * G)      # kg / m^3
naive_ratio = (c**5 / (hbar * G**2)) / rho_lambda

print(f"sigma on the galaxy scale today: {sigma_today:.3f}; growth factor: {growth:.4f}")
print(f"central {100 * (BAND[1] - BAND[0]):.0f}%: {q_lo:.2f}x to {q_hi:.0f}x our value; median {q_med:.1f}x")
print(f"share at or below our value: {100 * share_below_ours:.1f}%")
print(f"naive estimate: 10^{np.log10(naive_ratio):.1f} times our value")
print("share of a region's matter that forms galaxies: "
      + ", ".join(f"{100 * float(galaxy_share(v)):.1f}% at {v:g}x" for v in (0.01, 0.1, 1, 10, 100, 1000)))

# ------------------------------------------------------------------- figure
plt.rcParams.update({
    "font.family": ["sans-serif"],
    "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.6, "patch.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.size": 3, "xtick.major.width": 0.6,
    "ytick.major.size": 3, "ytick.major.width": 0.6,
    "savefig.dpi": 400, "savefig.bbox": "tight",
})
PALE, BLUE, LINE, ORANGE, GREY, EMPTY, DARK = (
    "#DCE8F3", "#9CC0E2", "#2F6FA7", "#C8500A", "#555555", "#EFEFEF", "#222222")
small = plt.rcParams["legend.fontsize"]

log_x = np.linspace(-2, 4, 1201)
x = 10**log_x
# share of a region's matter that forms galaxies at each value of the constant
region_share = galaxy_share(x)
region_share_ours = float(galaxy_share(1.0))
# share of all galactic matter per order of magnitude (tenfold range) of the constant
density = np.log(10) * x * region_share / total
peak = density.max()
density_ours = float(np.interp(0.0, log_x, density))

RISE_NOTE = ("The graph rises because Martel et al. assume a roughly uniform prior, and hence\n"
             "10× to 100× holds ten times as many regions as 1× to 10×")

# heights, in units of the zoom's height: the zoom, a gap that holds the note on
# the rise, the row of region counts, a gap, and the lower panel
ROWS = [1.0, 0.195, 0.085, 0.05, 0.22]
block = sum(ROWS)
fig = plt.figure(figsize=(7.2, 6.22))
outer = fig.add_gridspec(2, 1, height_ratios=[0.19, block], hspace=2 * 0.196 / (0.19 + block))
inner = outer[1].subgridspec(5, 1, height_ratios=ROWS, hspace=0)
bar = fig.add_subplot(outer[0])
zoom = fig.add_subplot(inner[0])
regions = fig.add_subplot(inner[2])
lower = fig.add_subplot(inner[4])

# top bar: 1e-6 to 1e126 times our value
bar.set_xscale("log")
bar.set_xlim(1e-6, 1e126)
bar.set_ylim(0, 1)
bar.axvspan(1e-6, q_lo, color=PALE, lw=0)
bar.axvspan(q_lo, q_hi, color=BLUE, lw=0)
bar.axvspan(q_hi, 1e3, color=PALE, lw=0)
bar.axvspan(1e3, 1e126, color=EMPTY, lw=0)
bar.plot([1, 1], [0, 1], color=ORANGE, lw=1.3, solid_capstyle="butt", zorder=5)
bar.text(1e8, 0.5, "Too large for galaxies to form", ha="left", va="center",
         color=GREY, fontsize=small)
bar.plot([naive_ratio, naive_ratio], [0, 1], color=DARK, lw=1.8, solid_capstyle="butt")
bar.plot([naive_ratio], [-0.22], marker="^", ms=6, color=DARK, clip_on=False, zorder=7)
bar.text(naive_ratio / 10**2.6, -0.24, "Naive estimate", ha="right", va="center",
         color=DARK, fontsize=small, clip_on=False)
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
    loc="center", pad=10)
bar.add_patch(Rectangle((1e-2, 0), 1e4 - 1e-2, 1, fill=False, ec="#777777", lw=0.7,
                        clip_on=False, zorder=6))

# zoom and lower panel share one axis: 0.01 to 10,000 times our value
X_TICKS = [1e-2, 1e-1, 1, 10, 100, 1e3, 1e4]
X_TICK_LABELS = ["0.01×", "0.1×", "1×", "10×", "100×", "1000×", "10000×"]
for panel in (zoom, lower):
    panel.set_xscale("log")
    panel.set_xlim(1e-2, 1e4)
    panel.set_xticks(X_TICKS)
    panel.set_xticklabels(X_TICK_LABELS)
    panel.minorticks_off()
    panel.tick_params(axis="x", which="minor", bottom=False)

# zoom: how all galactic matter is spread across values of the constant
Y_TOP = 0.935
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
zoom.text(0.5, 0.955, "Anthropic reasoning predicted a narrow range, with our value inside it",
          transform=zoom.transAxes, ha="center", va="top",
          fontsize=plt.rcParams["axes.titlesize"])
zoom.plot([1, 1], [0, density_ours], color=ORANGE, lw=1.4)
zoom.plot([1], [density_ours], "o", color=ORANGE, ms=5, zorder=5)
zoom.annotate("Our universe", xy=(1, density_ours), xytext=(1, peak * 0.60),
              ha="center", va="bottom", color=ORANGE,
              arrowprops=dict(arrowstyle="-", lw=0.7, color=ORANGE, shrinkA=1, shrinkB=3))
zoom.text(17, peak * 0.24, f"{100 * (BAND[1] - BAND[0]):.0f}% of all\ngalactic matter",
          ha="center", va="center", color="#16324A", fontsize=small)
zoom.text(480, peak * 0.40, "Almost no\ngalaxies form", ha="left", va="center",
          color=GREY, fontsize=small)

# row of region counts, one box per order of magnitude: with a flat prior, each
# spans ten times as many values as the one before, so it holds ten times as
# many regions (numbers relative to the first box)
regions.set_xscale("log")
regions.set_xlim(1e-2, 1e4)
regions.set_ylim(0, 1)
shades = np.linspace(0.955, 0.80, 6)
for i, exponent in enumerate(range(-2, 4)):
    regions.axvspan(10.0**exponent, 10.0 ** (exponent + 1), color=str(shades[i]), lw=0)
    if i:
        regions.axvline(10.0**exponent, color="white", lw=1.0)
    regions.text(10.0 ** (exponent + 0.5), 0.47, f"{10**i:,}", ha="center", va="center",
                 color=DARK, fontsize=small)
regions.set_xticks([])
regions.set_yticks([])
regions.minorticks_off()
for spine in regions.spines.values():
    spine.set_visible(False)
regions.text(0, 1.22, RISE_NOTE, transform=regions.transAxes, ha="left", va="bottom",
             color=GREY, fontsize=small)
regions.text(-0.012, 0.47, "Regions", transform=regions.transAxes, ha="right", va="center",
             color=GREY, fontsize=small)

# lower panel: the share of one region's matter that forms galaxies only falls
lower.plot(x, region_share, color=GREY, lw=1.2)
lower.set_ylim(0, 1.15)
lower.set_yticks([0, 0.5, 1])
lower.set_yticklabels(["0%", "50%", "100%"])
lower.spines["left"].set_bounds(0, 1)
lower.set_xlabel("Cosmological constant relative to ours")
lower.plot([1, 1], [0, region_share_ours], color=ORANGE, lw=1.4)
lower.plot([1], [region_share_ours], "o", color=ORANGE, ms=5, zorder=5)
lower.text(0.995, 0.93, "Share of a region's matter that forms galaxies",
           transform=lower.transAxes, ha="right", va="top", color=GREY,
           fontsize=plt.rcParams["axes.labelsize"])

# lines linking the boxed part of the bar to the zoom
for x_bar, x_zoom in ((1e-2, 0), (1e4, 1)):
    fig.add_artist(ConnectionPatch(xyA=(x_bar, 0), coordsA=bar.transData,
                                   xyB=(x_zoom, 1), coordsB=zoom.transAxes,
                                   color="#777777", lw=0.7))

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT)
plt.close(fig)
print(f"saved {OUTPUT}")
