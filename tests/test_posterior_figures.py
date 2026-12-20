"""Numerical and layout checks for the ten posterior charts."""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analysis.paths import PUBLISHED

# Matplotlib 3.10 opens its own font cache without an explicit encoding.
with warnings.catch_warnings():
    warnings.filterwarnings("default", category=EncodingWarning, module=r"^matplotlib\.font_manager$")
    from analysis import essay_figures as charts


class PosteriorFigures(unittest.TestCase):
    def test_olson_evidence_and_custom_results(self):
        raw = pd.read_csv(PUBLISHED / "benchmark_outcomes.csv")
        original = raw.copy()
        selected = (
            (raw["shape"] == "olson")
            & (raw.figure == 1)
            & (raw.mu0_prior == "Log-uniform")
            & (raw.q_prior == "B")
        )
        revised = charts.figure_outcomes(raw.iloc[::-1]).sort_index()
        pd.testing.assert_frame_equal(raw, original)
        pd.testing.assert_frame_equal(revised.loc[~selected], original.loc[~selected])
        row = revised.loc[selected].sort_values("category").posterior_percent
        occupancy = pd.read_csv(PUBLISHED / "eight_shape_occupancy.csv")
        other = occupancy.loc[
            (occupancy["shape"] == "olson")
            & (occupancy.mu0_prior == "Log-uniform")
            & (occupancy.q_prior == "B"),
            "inside_percent",
        ].item()
        self.assertAlmostEqual(row.iloc[0], other, places=10)
        self.assertAlmostEqual(row.sum(), 100, places=10)
        self.assertEqual(list(row.map(charts.percent_label)), ["92.9%", "0.014%", "6.8%", "0.27%"])
        raw.loc[selected, "posterior_percent"] = [70.0, 5.0, 20.0, 5.0]
        pd.testing.assert_frame_equal(charts.figure_outcomes(raw), raw)

    def test_percentage_precision(self):
        cases = [
            (99.9998, "99.9998%"),
            (99.98, "99.98%"),
            (93, "93.0%"),
            (0.01444, "0.014%"),
            (0.00028, "0.0003%"),
            (0.00001, "<0.0001%"),
        ]
        for x, label in cases:
            self.assertEqual(charts.percent_label(x), label)

    def test_ten_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            labels = charts.render(PUBLISHED, directory)
            self.assertEqual(len(labels), 10)
            count = 0
            for name, entries in labels.items():
                with self.subTest(name=name), Image.open(directory / name) as image:
                    if isinstance(entries, dict):
                        size = (3312, 2608) if name.startswith("eight") else (2880, 2528)
                        self.assertEqual(image.size, size)
                        count += len(entries)
                        continue
                    self.assertEqual(len(entries), 8)
                    self.assertTrue(all(len(row) == 4 for row in entries))
                    count += 32
                    expansion = name.endswith("_outcomes.png")
                    self.assertEqual(image.size, (2880, 1416 if expansion else 1500))
                    colors = charts.OUTCOME_COLORS if expansion else charts.EXPLANATION_COLORS
                    for y in (304, 915) if expansion else (388, 999):
                        pixels = np.asarray(image.crop((1400, y, image.width, y + 1)).convert("RGB"))[0]
                        # Every color key is 288 pixels wide with 84 pixels of white between keys.
                        for j, color in enumerate(colors):
                            x = 28 + j * 372
                            rgb = tuple(bytes.fromhex(color[1:]))
                            self.assertTrue((pixels[x : x + 288] == rgb).all())
                            if j:
                                self.assertTrue((pixels[x - 84 : x] == 255).all())
            self.assertEqual(count, 304)
