"""Test the essay calculations, their archived inputs and both output formats."""

import ast
import csv
import io
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.constants import light_year, parsec

from analysis.essay_examples import (
    DotCounts,
    calculate,
    expansion_outcomes,
    fnc_example,
    h1_posteriors,
    hanson_examples,
)
from analysis.result_tables import read_table
from model.geometry import RHO, stellar_density

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "replication_results"
SCRIPT = ROOT / "analysis/essay_examples.py"


class EssayExamplesTests(unittest.TestCase):
    def test_stellar_mass_conventions(self):
        independent = 0.006 * (1000 * light_year / parsec) ** 3
        self.assertAlmostEqual(stellar_density(), independent, places=7)
        self.assertAlmostEqual(RHO, independent, places=7)
        # Inspect the archived assignments without running their simulations or loading data.
        copies = [
            ("hanson_tables/recompute.py", "mw_density", RHO),
            ("full_posterior/summarize.py", "STELLAR_DENSITY", RHO),
            ("mixed_prior/model/geometry.py", "RHO", RHO),
            ("cook_grid/analyze.py", "mw", round(RHO, -3)),
        ]
        for path, name, expected in copies:
            with self.subTest(path=path):
                tree = ast.parse((ROOT / "original" / path).read_text(encoding="utf-8"))
                values = [
                    ast.literal_eval(node.value)
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
                ]
                self.assertEqual(values, [expected])
        cook = read_table(RESULTS / "cook_launch_statistics.csv")
        density = (
            cook.stellar_mass_per_territory_Milky_Way_equivalents
            * cook.surviving_origin_density_per_Gly3
            / cook.space_claimed_fraction
        )
        np.testing.assert_allclose(density, round(RHO, -3), rtol=1e-12)

    def test_hanson_weights(self):
        h = hanson_examples(RESULTS)
        self.assertAlmostEqual(h.empty_probability, 0.04861290978654, places=12)
        self.assertAlmostEqual(h.weight_ratio, 6610.22356894, places=7)
        # Cross-checked by integrating the original total on a 1/32-decade grid.
        self.assertAlmostEqual(h.odds_multipliers["Log-uniform"], 3478.53731724, places=7)
        self.assertAlmostEqual(h.odds_multipliers["Soft cutoff"], 192.28722929, places=7)

    def test_expansion_and_conditional_occupation(self):
        rows = {(prior, q, shape): values for prior, q, shape, *values in expansion_outcomes(RESULTS)}
        self.assertEqual(len(rows), 8)
        # Would expand if unimpeded, actually expand, inside quiet territory,
        # and inside conditional on having the disposition to expand (all in percent).
        expected = {
            ("Log-uniform", "q = 0", "all"): (4.0485, 4.0485, 0.0, 0.0),
            ("Log-uniform", "A", "hanson"): (38.0069, 0.0903, 97.7799, 99.7623),
            ("Log-uniform", "A", "olson"): (45.8017, 0.0312, 99.2331, 99.9319),
            ("Log-uniform", "A", "cook"): (33.2878, 0.1389, 96.5860, 99.5827),
            ("Soft cutoff", "q = 0", "all"): (5.7338, 5.7338, 0.0, 0.0),
            ("Soft cutoff", "A", "hanson"): (27.9707, 1.7264, 70.0765, 93.8277),
            ("Soft cutoff", "A", "olson"): (36.0215, 1.3788, 76.1018, 96.1723),
            ("Soft cutoff", "A", "cook"): (25.6295, 1.8329, 68.2305, 92.8483),
        }
        for key, values in expected.items():
            with self.subTest(key=key):
                np.testing.assert_allclose(rows[key], values, rtol=0, atol=0.00005)

    def test_rival_hypotheses_and_shared_regions(self):
        np.testing.assert_allclose(h1_posteriors(1), [0.5, 1 / 3, 0.75])
        np.testing.assert_allclose(h1_posteriors(2, equal_shares=True), [0.75, 0.75, 0.75])
        # Enumerating H1/H1, H1/H2, H2/H1 and H2/H2 gives a different answer.
        np.testing.assert_allclose(h1_posteriors(2), [5 / 8, 19 / 37, 0.75])
        narrow, broad, sia = h1_posteriors(1000)
        self.assertTrue(0.749 < broad < narrow < 0.75)
        self.assertAlmostEqual(sia, 0.75)

    def test_region_counts(self):
        for n in (0, -1, 1.5, True):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "positive integer"):
                h1_posteriors(n)
        with self.assertRaisesRegex(ValueError, "even region count"):
            h1_posteriors(3, equal_shares=True)

    def test_fnc_common_factor_cancels(self):
        for epsilon in (1.0, 1e-8, 1e-50):
            with self.subTest(epsilon=epsilon):
                np.testing.assert_allclose(fnc_example(epsilon), [3.0, 0.75, 0.25], rtol=1e-14)
                other = fnc_example(epsilon, a=DotCounts(5, 1), b=DotCounts(10, 7))
                np.testing.assert_allclose(other, [0.5, 0.2, 0.7], rtol=1e-14)
        with self.assertRaises(ValueError):
            fnc_example(a=DotCounts(2, 3))
        for epsilon in (0.0, -1.0, 2.0):
            with self.assertRaises(ValueError):
                fnc_example(epsilon)

    def test_printed_examples(self):
        text = subprocess.check_output([sys.executable, SCRIPT], encoding="utf-8")
        # Match complete rows, ignoring alignment. A substring check for
        # "4.8613%" also accepts "14.8613%" or a value on the wrong row.
        lines = [" ".join(line.split()) for line in text.splitlines()]
        self.assertIn("Milky Way stellar masses per comoving Gly^3 = 172,931.3074", lines)
        self.assertIn("Hanson, v = 0.5", lines)
        self.assertIn("At mu = 10^10 and q = 99.999%, 4.8613% of potential observers see empty skies.", lines)
        self.assertIn(
            "At mu0 = 10,000 and 99.9% non-grabby, the 3D quiet/intrinsic weight ratio is 6,610.22.", lines
        )
        self.assertIn("SIA odds multiplier for uniform q versus q = 0, with uniform p", lines)
        self.assertIn("Log-uniform 3,478.537", lines)
        self.assertIn("Soft cutoff 192.287", lines)
        self.assertIn("SIA and approximate FNC. Odds multiplier for A over B = 3", lines)
        self.assertIn("Inside quiet territory in A = 75%, in B = 25%", lines)
        examples = calculate(RESULTS)
        self.assertIn("SIA doomsday comparison with uniform p and v", lines)
        self.assertIn(
            "mu0 prior q prior Shape P(would expand) P(expand) P(inside) P(inside | would expand)", lines
        )
        for prior, q, shape, *values in examples.expansion:
            row = " ".join(f"{value:.4f}%" for value in values)
            self.assertIn(f"{prior} {q} {shape} {row}", lines)
        self.assertIn("Probability of H1 SSA (matches) SSA (all) SIA", lines)
        for case, values in examples.regions:
            row = " ".join(f"{value:.4%}" for value in values)
            self.assertIn(f"{case} {row}", lines)

    def test_csv_examples(self):
        report = subprocess.check_output([sys.executable, SCRIPT, RESULTS, "--csv"], encoding="utf-8")
        rows = list(csv.DictReader(io.StringIO(report)))
        values = {(r["example"], r["case"], r["quantity"], r["unit"]): float(r["value"]) for r in rows}
        self.assertEqual(len(rows), 58)
        self.assertEqual(len(values), len(rows))
        self.assertTrue(all(math.isfinite(x) for x in values.values()))

        # The numerical verifier checks the calculations independently. Check
        # that every CSV label, unit and unrounded result survives export.
        examples = calculate(RESULTS)
        expected = {
            ("stellar_density", "common", "stellar_mass_density", "MW_per_Gly3"): examples.density,
            ("Hanson", "mu=1e10, q=0.99999", "empty_skies", "percent"): 100
            * examples.hanson.empty_probability,
            (
                "Hanson",
                "mu0=10000, 99.9% non-grabby",
                "quiet_over_intrinsic",
                "ratio",
            ): examples.hanson.weight_ratio,
            ("SIA_FNC", "A over B", "odds_multiplier", "ratio"): 3.0,
            ("SIA_FNC", "A", "inside", "percent"): 75.0,
            ("SIA_FNC", "B", "inside", "percent"): 25.0,
        }
        for prior, odds in examples.hanson.odds_multipliers.items():
            expected["Hanson", prior, "uniform_q_over_q_zero", "ratio"] = odds
        for prior, q, shape, *outcomes in examples.expansion:
            quantities = ("would_expand", "expand", "inside", "inside_given_would_expand")
            for name, value in zip(quantities, outcomes, strict=True):
                expected["expansion", f"{shape}, {prior}, {q}", name, "percent"] = value
        for case, posteriors in examples.regions:
            for name, value in zip(("SSA_matches", "SSA_all", "SIA"), posteriors, strict=True):
                expected["H1", case, name, "percent"] = 100 * value
        self.assertEqual(values.keys(), expected.keys())
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertTrue(math.isclose(values[key], value, rel_tol=1e-12), (values[key], value))

    def test_missing_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            for path in (Path(tmp) / "missing", Path(tmp), SCRIPT):
                self.check_cli_error(path, str(path))

    def check_cli_error(self, path, message):
        run = subprocess.run([sys.executable, SCRIPT, path, "--csv"], capture_output=True, encoding="utf-8")
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertEqual(run.stdout, "")
        self.assertNotIn("Traceback", run.stderr)
        self.assertIn(message, run.stderr)

    def test_invalid_example_inputs(self):
        cases = [
            ("hanson_point_weights", "mu == 1e10 and q == 0.99999", "relative_weight", np.nan),
            ("intrinsic_surface", "mu0 == 10000 and intrinsic_nonexpansion == 0.999", "relative_weight", 0.0),
            ("path_weights", "available_paths == 'p_only'", "relative_weight", 0.0),
            ("benchmark_outcomes", "figure == 2 and category in [2, 4]", "posterior_percent", 0.0),
        ]
        for name, condition, column, value in cases:
            with self.subTest(table=name), tempfile.TemporaryDirectory() as tmp:
                for table, *_ in cases:
                    shutil.copy(RESULTS / f"{table}.csv", tmp)
                path = Path(tmp) / f"{name}.csv"
                data = read_table(path)
                data.loc[data.query(condition).index, column] = value
                data.to_csv(path, index=False)
                message = (
                    "finite positive relative weight" if column == "relative_weight" else "Invalid expansion"
                )
                self.check_cli_error(tmp, message)


if __name__ == "__main__":
    unittest.main()
