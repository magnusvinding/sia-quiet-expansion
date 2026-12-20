"""Check the replay outputs and compare 3D layouts with the published PNGs."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

ESSAY = Path(__file__).resolve().parents[1] / "figures" / "essay"
VECTOR = {"emergence_shapes", "quiet_fraction_priors", "skeptical_q_priors", "soft_cutoff_prior"}
JOINT = {
    "cook_q_intrinsic_log_uniform",
    "hanson_q_intrinsic_log_uniform",
    "hanson_q_intrinsic_soft_cutoff",
    "hanson_q_intrinsic_uniform_q",
    "hanson_q_mu_log_uniform",
    "hanson_q_mu_soft_cutoff",
    "hanson_q_speed",
    "olson_q_intrinsic_log_uniform",
}
EXPECTED = {
    "decision_dates",
    "eight_shape_territory_medians",
    "emergence_priors",
    "hanson_shape",
    "matched_fraction_weights",
    "olson_and_hanson_shapes",
    *JOINT,
    *VECTOR,
} | {
    f"{shape}_{kind}"
    for shape in ("cook", "hanson", "olson")
    for kind in ("conditional_medians", "expansion_outcomes", "explanations")
}


def check_layout(path: Path, name: str) -> None:
    """Detect a changed view or displaced labels while allowing small differences in lettering."""
    with Image.open(ESSAY / f"{name}.png") as published, Image.open(path) as rendered:
        if rendered.format != "PNG" or rendered.size != published.size:
            raise ValueError(f"{path} must be a {published.size} PNG, got {rendered.format} {rendered.size}")
        if rendered.has_transparency_data and rendered.convert("RGBA").getchannel("A").getextrema()[0] < 255:
            raise ValueError(f"Unexpected transparency in {path}")
        # Average 8 × 8 pixels so a few pixels of font or edge drift have little effect.
        reference, actual = (
            np.asarray(image.reduce(8).convert("RGB"), dtype=np.float32) for image in (published, rendered)
        )

    delta = actual - reference
    mean_error = np.abs(delta).mean()
    # The published Hanson q–μ panels retain flat purple tiles on the now exposed
    # grid. Count them in the overall error, but allow this change in the local test.
    if name.startswith("hanson_q_mu_"):
        red, green, blue = reference.transpose(2, 0, 1)
        purple = (red > green) & (blue > red)
        exposed_grid = purple & (actual.min(axis=2) > 200)
        # The largest affected area in the two published references is 0.255%.
        if exposed_grid.mean() > 0.003:
            raise ValueError(f"More than 0.3% of {path} changed from purple tiles to exposed grid")
        delta[exposed_grid] = 0

    # A missing heading can be almost invisible in the whole-image mean. Check
    # the change in mean brightness in sliding 64 × 64 pixel windows as well.
    local = np.abs(uniform_filter(delta.mean(axis=2), size=8))
    # On a pinned replay the largest errors are 1.62 and 15.2 on the 0–255 scale.
    if mean_error > 2 or local.max() > 20:
        y, x = np.unravel_index(local.argmax(), local.shape)
        raise ValueError(
            f"{path} differs from the published layout. Mean RGB error {mean_error:.2f} (limit 2), "
            f"peak brightness change {local.max():.2f} (limit 20) near pixel ({8 * x}, {8 * y})"
        )


def check(directory: Path, surface: Path | None = None) -> None:
    found = {png.stem for png in directory.glob("*.png")}
    if found != EXPECTED:
        raise ValueError(
            f"Missing figures {sorted(EXPECTED - found)}, extra figures {sorted(found - EXPECTED)}"
        )
    for name in sorted(found):
        with Image.open(directory / f"{name}.png") as image:
            if image.format != "PNG":
                raise ValueError(f"Expected a PNG for {name}")
            image.verify()
    for name in sorted(VECTOR):
        svg = ET.parse(directory / f"{name}.svg")
        if svg.getroot().tag != "{http://www.w3.org/2000/svg}svg":
            raise ValueError(f"Expected an SVG for {name}")
    for name in sorted(JOINT):
        check_layout(directory / f"{name}.png", name)
    if surface is not None:
        check_layout(surface, "weights-by-shape")
    print(f"Verified all {len(found)} generated PNGs and {len(VECTOR)} SVGs.")
    print(f"Compared {len(JOINT) + int(surface is not None)} 3D layouts with the published figures.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--surface", type=Path, help="PNG drawn separately by original/surfaces/plot.py --essay"
    )
    args = parser.parse_args()
    check(args.directory, args.surface)
