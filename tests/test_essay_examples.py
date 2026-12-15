"""Check the essay's worked examples independently of the 51-table verification."""
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from essay_examples import expansion_outcomes, h1_posteriors, stellar_density


class EssayExamplesTests(unittest.TestCase):
    def test_expansion_and_conditional_occupation(self):
        rows = {(prior, q, shape): values for prior, q, shape, *values
                in expansion_outcomes(ROOT / "replication_results")}
        self.assertEqual(len(rows), 8)
        # Would expand if unimpeded, actually expand, inside quiet territory,
        # and inside conditional on having the disposition to expand (all in percent).
        expected = {
            ("Log-uniform", "q = 0", "all"): (4.0485, 4.0485, 0., 0.),
            ("Log-uniform", "A", "hanson"): (38.0069, .0903, 97.7799, 99.7623),
            ("Log-uniform", "A", "olson"): (45.7991, .0312, 99.2342, 99.9320),
            ("Log-uniform", "A", "cook"): (33.2878, .1389, 96.5860, 99.5827),
            ("Soft cutoff", "A", "hanson"): (27.9707, 1.7264, 70.0765, 93.8277),
        }
        for key, values in expected.items():
            with self.subTest(key=key):
                np.testing.assert_allclose(rows[key], values, rtol=0, atol=.00005)

    def test_rival_hypotheses_and_shared_regions(self):
        np.testing.assert_allclose(h1_posteriors(1), [.5, 1/3, .75])
        np.testing.assert_allclose(h1_posteriors(2, equal_shares=True), [.75, .75, .75])
        # Enumerating H1/H1, H1/H2, H2/H1 and H2/H2 gives a different answer.
        np.testing.assert_allclose(h1_posteriors(2), [5/8, 19/37, .75])
        narrow, broad, sia = h1_posteriors(1000)
        self.assertTrue(.749 < broad < narrow < .75)
        self.assertAlmostEqual(sia, .75)

    def test_conversion_and_printed_examples(self):
        self.assertAlmostEqual(stellar_density(), 172931.3073611864)
        report = subprocess.check_output([sys.executable, ROOT / "analysis/essay_examples.py"], text=True)
        for value in ("4.8613%", "6,610.22", "3,478.535", "192.285", "A over B = 3", "A = 75%, in B = 25%"):
            self.assertIn(value, report)


if __name__ == "__main__":
    unittest.main()
