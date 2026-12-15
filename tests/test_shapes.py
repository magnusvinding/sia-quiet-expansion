"""Cross-check benchmark rates against the source formulas in CALCULATIONS.md."""

import unittest
from math import exp, log, log10, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.stats import expon

from model import shapes


class ShapeTests(unittest.TestCase):
    def test_cached_quadrature_is_read_only(self):
        for values in shapes.legendre_unit(6):
            with self.assertRaises(ValueError):
                values[0] = 0.0
        nodes, weights = shapes.legendre_unit(6)
        self.assertAlmostEqual(float(nodes @ weights), 0.5)

    def test_hanson_rate_from_six_steps(self):
        dates = np.array([4.0, 5.0, 6.0, 7.0, 13.0])
        np.testing.assert_array_equal(
            shapes.raw(dates, shapes.BY_KEY["hanson"]), [0.0, 0.0, 1.0, 32.0, 8.0**5]
        )

    def test_olson_planet_formation_integral(self):
        def sfr(t):
            return t / 3 * 10 ** (t - 3) if t < 3 else 10 ** ((3 - t) / (13.75 - 3))

        def planets(t):
            return sfr(t) * quad(sfr, 0, t, points=[3])[0]

        dates = [4.5, 5.0, 7.5, 8.0, 10.0, 13.79, 18.0]
        expected = [quad(planets, max(0, t - 6), t - 4.5, points=[3])[0] for t in dates]
        np.testing.assert_allclose(shapes.raw(dates, shapes.BY_KEY["olson"]), expected, rtol=1e-12)

    def test_cook_priors_and_delayed_appearance_rate(self):
        # Condition the notebook's exponential draw on the habitable lifetime cap.
        prior = expon(scale=0.71)
        lifetime = 5 * 10 ** prior.ppf(0.5 * prior.cdf(log10(20_000 / 5)))
        self.assertAlmostEqual(shapes.MAX_LIFETIME, lifetime, places=12)
        delay = sqrt(0.1 * 4.5)
        early = sqrt(1e-10 * 0.99)
        hard_wait = sqrt(1e20)
        self.assertEqual(shapes.EXTRA_WAIT, delay)
        self.assertEqual(shapes.EARLY_HABITABILITY_GEOMEAN, early)
        self.assertEqual(shapes.HARD_WAIT, hard_wait)
        self.assertEqual(shapes.COOK_CALIBRATION_AGE_GYR, 13.787)

        def rate(t):
            # Directly integrate over formation date and exponential delay.
            # The constant hard_wait**-2 cancels on normalization.
            def contribution(b):
                elapsed = t - max(5.0, b)
                density = quad(lambda x: x * exp(-x / hard_wait - (elapsed - x) / delay) / delay, 0, elapsed)[
                    0
                ]
                return b**3 * exp(-b / 4) * (1 - sqrt((t - b) / lifetime)) * density

            a = log(1 / 0.99 - 1)
            b = log(0.99 / early - 1)
            midpoint = b * 13.787 / (b - a)
            slope = a / (midpoint - 13.787)
            habitability = min(1.0, (1 / 0.99) / (1 + exp(-slope * (t - midpoint))))
            return habitability * quad(contribution, max(0.0, t - lifetime), t, points=[5.0], epsrel=1e-11)[0]

        dates = [5.0, 5.5, 7.0, 10.0, 13.787, 13.7907, 20.5]
        expected = np.array([rate(t) for t in dates])
        actual = shapes.raw(dates, shapes.BY_KEY["cook"])
        np.testing.assert_allclose(actual / actual[-2], expected / expected[-2], rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
