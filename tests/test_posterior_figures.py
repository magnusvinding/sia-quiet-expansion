"""Numerical and layout checks for the ten posterior charts."""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analysis.eight_shapes import olson_moments, olson_outcomes
from analysis.paths import PUBLISHED, ROOT

# Matplotlib 3.10 opens its own font cache without an explicit encoding.
with warnings.catch_warnings():
    warnings.filterwarnings("default", category=EncodingWarning, module=r"^matplotlib\.font_manager$")
    from analysis import essay_figures as charts


class PosteriorFigures(unittest.TestCase):
    def test_olson_shared_evidence(self):
        cache = ROOT / "data/eight_shapes"
        raw = pd.read_csv(PUBLISHED / "benchmark_outcomes.csv")
        actual = raw.query("shape == 'olson'").reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, olson_outcomes(cache), rtol=1e-12, atol=1e-14)
        keys = ["mu0_prior", "q_prior"]
        cells = actual.pivot(index=keys, columns=["figure", "category"], values="posterior_percent")
        self.assertEqual(len(cells), 8)
        np.testing.assert_allclose(cells[1, 1], cells[2, 1] + cells[2, 2], rtol=0, atol=1e-12)
        for filename in ("eight_shape_occupancy", "eight_shape_occupancy_independent"):
            occ = pd.read_csv(PUBLISHED / f"{filename}.csv").query("shape == 'olson'")
            np.testing.assert_allclose(
                cells[1, 1], occ.set_index(keys).inside_percent.reindex(cells.index), rtol=0, atol=1e-12
            )
        self.assertAlmostEqual(cells.loc[("Log-uniform", "B"), (1, 1)], 92.94326730099756, places=10)

    def test_olson_rejects_mismatched_moments(self):
        with np.load(ROOT / "data/eight_shapes/olson.npz") as data:
            sample = {name: data[name] for name in ("sample_identity", "moments", "posterior_moments")}
        self.assertEqual(sample["posterior_moments"].shape, (64, 2, 8))
        sample["moments"][0, 0, 0] += 1
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(Path(tmp) / "olson.npz", **sample)
            with self.assertRaisesRegex(ValueError, "inconsistent Olson"):
                olson_moments(Path(tmp))

    def test_olson_charts_use_supplied_table(self):
        raw = pd.read_csv(PUBLISHED / "benchmark_outcomes.csv")
        selected = (raw["shape"] == "olson") & (raw.mu0_prior == "Log-uniform") & (raw.q_prior == "B")
        raw.loc[selected & (raw.figure == 1), "posterior_percent"] = [70.0, 5.0, 20.0, 5.0]
        raw.loc[selected & (raw.figure == 2), "posterior_percent"] = [40.0, 30.0, 25.0, 5.0]
        original = raw.copy()
        with tempfile.TemporaryDirectory() as tmp:
            first = charts.explanations(raw.iloc[::-1], "olson", Path(tmp) / "first.png")
            second = charts.own_outcomes(raw.iloc[::-1], "olson", Path(tmp) / "second.png")
        self.assertEqual(first[2], ["70.0%", "5.0%", "20.0%", "5.0%"])
        self.assertEqual(second[2], ["40.0%", "30.0%", "25.0%", "5.0%"])
        pd.testing.assert_frame_equal(raw, original)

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
            self.assertEqual(labels["olson_explanations.png"][2], ["92.9%", "0.014%", "6.8%", "0.27%"])
            outcomes = labels["olson_expansion_outcomes.png"]
            self.assertEqual(outcomes[1][2], "0.74%")
            self.assertEqual(outcomes[3], ["30.6%", "26.2%", "41.4%", "1.7%"])
            self.assertEqual(outcomes[5][1], "34.6%")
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
