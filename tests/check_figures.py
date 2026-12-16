"""Check the exact set of PNGs in a fresh --figures run."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

EXPECTED = {
    "decision_dates",
    "eight_shape_territory_medians",
    "hanson_q_intrinsic_soft_cutoff",
    "hanson_q_intrinsic_uniform_q",
    "hanson_q_mu_log_uniform",
    "hanson_q_mu_soft_cutoff",
    "hanson_q_speed",
    "quiet_fraction_priors",
} | {
    f"{shape}_{kind}"
    for shape in ("cook", "hanson", "olson")
    for kind in ("conditional_medians", "expansion_outcomes", "explanations", "q_intrinsic_log_uniform")
}


def check(directory):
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
    svg = ET.parse(directory / "quiet_fraction_priors.svg")
    if svg.getroot().tag != "{http://www.w3.org/2000/svg}svg":
        raise ValueError("Expected an SVG for the quiet-fraction priors")
    print(f"Verified all {len(found)} generated PNGs and the quiet-fraction SVG.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
