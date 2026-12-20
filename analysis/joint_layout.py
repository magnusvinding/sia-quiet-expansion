"""Common typography for the eight orthographic joint posterior charts.

Artwork coordinates are relative to the centre of one column and the top of
its row, in a 2048-unit-wide figure. Use the same type sizes at article width
even when the source plots span different numbers of pixels or inches.
"""

from dataclasses import dataclass
from math import atan, degrees, radians, sin
from typing import Literal

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D, proj3d

from .joint_bins import INTERVAL_LABELS, Q_LABELS, Y_EDGES

SLOPE = sin(radians(26))
ANGLE = degrees(atan(SLOPE))
HEADING = 26 * 190 / 4279 * 2048 / 72
TICKS = "#4d6374"


@dataclass(frozen=True)
class Layout:
    width: int
    height: int
    dpi: int
    row_step: int
    # Pixel extent of the original Matplotlib viewport.
    viewport: float
    # Projected front corner, then the x coordinates at the two ends of the floor.
    front: tuple[float, float]
    ends: tuple[float, float]
    z_height: float
    left_caption: tuple[float, float]
    right_caption: tuple[float, float]

    def figure(self) -> Figure:
        return plt.figure(
            figsize=(self.width / self.dpi, self.height / self.dpi), dpi=self.dpi, facecolor="white"
        )

    def panel(self, fig: Figure, index: int, count: int) -> "Panel":
        centre = 1024 if count == 3 and index == 2 else 512 + 1024 * (index % 2)
        top = (index // 2) * self.row_step * 2048 / self.width
        return Panel(fig, self, centre, top)


@dataclass(frozen=True)
class Panel:
    fig: Figure
    layout: Layout
    centre: float
    top: float

    def position(self, x: float, y: float) -> tuple[float, float]:
        return (self.centre + x) / 2048, 1 - (self.top + y) / 2048 * self.layout.width / self.layout.height

    def align(self, ax: Axes3D) -> None:
        """Place the projected floor with its front corner at the label layout's origin."""
        layout = self.layout
        w, h = layout.viewport / layout.width, layout.viewport / layout.height
        ax.set_position((0, 0, w, h))
        ax.apply_aspect()
        x, y, _ = proj3d.proj_transform(ax.get_xlim()[0], ax.get_ylim()[0], 0, ax.get_proj())
        u, v = self.fig.transFigure.inverted().transform(ax.transData.transform((x, y)))
        tx, ty = self.position(*layout.front)
        ax.set_position((tx - u, ty - v, w, h))

    def text(
        self,
        x: float,
        y: float,
        label: str,
        size: float = 17.4,
        color: str = TICKS,
        rotation: float = 0,
        align: Literal["left", "center", "right"] = "center",
    ) -> None:
        self.fig.text(
            *self.position(x, y),
            label,
            fontsize=size * self.fig.get_figwidth() * 72 / 2048,
            color=color,
            rotation=rotation,
            ha=align,
            va="center",
            linespacing=0.96,
        )

    def percentages(self, labels: list[str], right: bool, pad: float) -> None:
        """Keep long percentage labels horizontal with enough vertical separation."""
        x, y = self.layout.front
        span = abs(self.layout.ends[int(right)] - x)
        intervals = len(labels) - 1
        step = span / (intervals + 2 * pad)
        # Work inwards from the far tick so that long strings never touch.
        last = y - (span - pad * step) * SLOPE + 13
        rise = max(17.9, step * SLOPE + (14 / intervals if right else 0))
        for i, label in enumerate(labels):
            ty = last + (intervals - i) * rise
            if right:
                tx = x + 13 + (span - 23) * i / intervals
                if label == "0+":
                    # Align the short label with its own bin, close to the atom.
                    tx, ty = tx + 5, ty - 2
                elif label == "0 (atom)":
                    ty += 1.3
                self.text(tx, ty, label, align="left")
            else:
                tx = x - 8 - (span - 15) * i / intervals
                self.text(tx, ty - (5 if i == 0 else 0), label, align="right")

    def labels(self, title: str, variable: str, z_max: int, *, atom: bool, hanson: bool) -> None:
        """Use the same angle and spacing conventions across priors and shapes."""
        color = "#203746" if hanson else "#233d4b"
        pad = 0.55 if hanson else 0.52
        left = self.layout.ends[0]
        x, y = self.layout.front
        z_bottom = y - (x - left) * SLOPE
        self.text(0, 35, title, HEADING, color)
        self.text(left - 89, z_bottom - self.layout.z_height / 2, "Posterior probability", 25, color, 90)
        z_ticks = range(0, 61, 10) if variable == "log10_mu" else range(5, z_max + 1, 5)
        for z in z_ticks:
            self.text(left - 13, z_bottom - self.layout.z_height * z / z_max, f"{z}%", align="right")

        self.percentages(Q_LABELS if atom else INTERVAL_LABELS, True, pad)
        q = "q" if hanson else "$q$"
        self.text(*self.layout.right_caption, f"Quiet fraction, {q} (interval lower bound)", 25, color, ANGLE)
        if variable == "intrinsic":
            self.percentages(INTERVAL_LABELS, False, pad)
            p = "p" if hanson else "$p$"
            caption = f"Non-expansion probability, 1 − {p}\n(interval lower bound)"
        else:
            mu = variable == "log10_mu"
            if mu:
                ticks = ["1", "10", *[rf"$10^{{{k}}}$" for k in range(2, 11)]]
                caption = r"$\mu$ (interval upper bound)"
            else:
                ticks = [f"{value:g}" for value in Y_EDGES["v"][:-1]]
                caption = "Expansion speed, v\n(interval lower bound)"
            for i, tick in enumerate(ticks):
                distance = (x - left) * (i + pad) / (len(ticks) - 1 + 2 * pad)
                dx, dy = (11.4, 24) if mu else (9, 19)
                self.text(x - distance - dx, y - SLOPE * distance + dy, tick)
        self.text(*self.layout.left_caption, caption, 25, color, -ANGLE)
