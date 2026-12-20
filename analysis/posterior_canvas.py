"""Drawing in typographic points from the top left of each posterior figure.

Matplotlib works with the normal replication environment. The optional publication
renderer uses the same geometry with ReportLab and Poppler for the original PNGs.
"""

import shutil
import subprocess
from functools import cache
from io import BytesIO
from pathlib import Path
from typing import Literal

from matplotlib import get_data_path
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, get_font
from matplotlib.ft2font import LoadFlags
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import Affine2D

INK = "#15283c"
DPI = 288
FONTS = Path(__file__).with_name("fonts")
FACES = {
    "regular": FONTS / "Inter-Regular.ttf",
    "medium": FONTS / "SummaryChart-Medium.ttf",
    "bold": FONTS / "Inter-Bold.ttf",
    "scale": Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf",
}


@cache
def advance(char: str, face: str) -> float:
    """Unkerned glyph width in ems, before rasterization."""
    font = get_font(str(FACES[face]))
    glyph = font.load_char(ord(char), flags=LoadFlags.NO_SCALE)
    return glyph.horiAdvance / font.units_per_EM


def width(text: str, face: str, size: float) -> float:
    return sum(advance(c, face) for c in text) * size


class Canvas:
    """A fixed-size page with text aligned by baseline and an optional letter spacing."""

    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.figure = Figure(figsize=(w / 72, h / 72), dpi=DPI, facecolor="white")
        FigureCanvasAgg(self.figure)
        self.transform = Affine2D().scale(1 / w, -1 / h).translate(0, 1) + self.figure.transFigure

    def text_width(self, text: str, face: str, size: float) -> float:
        return width(text, face, size)

    def label(
        self,
        x: float,
        y: float,
        text: str,
        face: str = "regular",
        size: float = 13.2,
        color: str = INK,
        align: Literal["left", "center", "right"] = "left",
        spacing: float = 0,
    ) -> None:
        length = self.text_width(text, face, size) + spacing * (len(text) - 1)
        if align == "center":
            x -= length / 2
        if align == "right":
            x -= length
        if x < 0 or x + length > self.w or y < 0 or y > self.h:
            raise ValueError(f"Outside the {self.w} × {self.h} figure: {text!r} at ({x}, {y})")
        self.text(x, y, text, face, size, color, spacing)

    def text(self, x: float, y: float, text: str, face: str, size: float, color: str, spacing: float) -> None:
        prop = FontProperties(fname=str(FACES[face]), size=size)
        for part in list(text) if spacing else [text]:
            self.figure.text(x, y, part, fontproperties=prop, color=color, transform=self.transform, zorder=5)
            x += width(part, face, size) + spacing

    def rect(self, x: float, y: float, w: float, h: float, color: str) -> None:
        self.figure.add_artist(
            Rectangle(
                (x, y),
                w,
                h,
                facecolor=color,
                edgecolor="none",
                transform=self.transform,
                zorder=1 if h >= 26 else 3,
                snap=False,
            )
        )

    def line(
        self, x: float, y: float, end: float, bottom: float, lw: float, color: str, rounded: bool = False
    ) -> None:
        self.figure.add_artist(
            Line2D(
                [x, end],
                [y, bottom],
                color=color,
                linewidth=lw,
                solid_capstyle="round" if rounded else "butt",
                transform=self.transform,
                zorder=2,
                snap=False,
            )
        )

    def dot(self, x: float, y: float, radius: float, color: str) -> None:
        self.figure.add_artist(
            Circle((x, y), radius, color=color, linewidth=0, transform=self.transform, zorder=4)
        )

    def save(self, path: Path) -> None:
        self.figure.savefig(path, dpi=DPI, facecolor="white")


class PublicationCanvas(Canvas):
    """Use the essay's PDF-to-PNG pipeline without requiring it for ordinary replay."""

    def __init__(self, w: int, h: int):
        from reportlab.lib.colors import HexColor
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.pdfgen.canvas import Canvas as PDF

        converter = shutil.which("pdftocairo")
        if converter is None:
            raise RuntimeError("The publication renderer requires pdftocairo (Poppler) on PATH.")
        self.converter = converter
        self.w, self.h = w, h
        self.buffer = BytesIO()
        self.pdf = PDF(self.buffer, pagesize=(w, h))
        # Match the original page origin to keep subpixel PDF coordinates identical.
        self.pdf.translate(-34, 0)
        self.color = HexColor
        for face, filename in FACES.items():
            name = "SIA-" + face
            if name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name, str(filename)))

    def text_width(self, text: str, face: str, size: float) -> float:
        return self.pdf.stringWidth(text, "SIA-" + face, size)

    def text(self, x: float, y: float, text: str, face: str, size: float, color: str, spacing: float) -> None:
        self.pdf.setFont("SIA-" + face, size)
        self.pdf.setFillColor(self.color(color))
        self.pdf.drawString(x + 34, self.h - y, text, charSpace=spacing)

    def rect(self, x: float, y: float, w: float, h: float, color: str) -> None:
        self.pdf.setFillColor(self.color(color))
        self.pdf.rect(x + 34, self.h - y - h, w, h, fill=1, stroke=0)

    def line(
        self, x: float, y: float, end: float, bottom: float, lw: float, color: str, rounded: bool = False
    ) -> None:
        self.pdf.setStrokeColor(self.color(color))
        self.pdf.setLineWidth(lw)
        self.pdf.setLineCap(int(rounded))
        self.pdf.line(x + 34, self.h - y, end + 34, self.h - bottom)

    def dot(self, x: float, y: float, radius: float, color: str) -> None:
        self.pdf.setFillColor(self.color(color))
        self.pdf.circle(x + 34, self.h - y, radius, fill=1, stroke=0)

    def save(self, path: Path) -> None:
        self.pdf.showPage()
        self.pdf.save()
        png = subprocess.run(
            [self.converter, "-singlefile", "-png", "-r", str(DPI), "-", "-"],
            input=self.buffer.getvalue(),
            stdout=subprocess.PIPE,
            check=True,
        )
        path.write_bytes(png.stdout)
