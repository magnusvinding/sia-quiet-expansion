"""Regression checks for the probability bounds and the numerical inversions."""

import runpy
import sys
import tempfile
import unittest
from contextlib import chdir
from decimal import Decimal, localcontext
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from analysis import occupancy_bound, rare_bin_bound, rebuild_full
from analysis.common import ROOT
from analysis.fixed import INTERVALS, history_bins, likelihood
from model import geometry
from original.full_posterior.quantile_inversion import (
    fit_quantile,
    inverse,
    positive_tail,
    project,
)
from original.ssa.validate import forward_integrals, paired_comparison


class TestForwardSimulation(unittest.TestCase):
    def test_sia_integrates_empty_and_single_launch_histories(self):
        # With mu <= 0.1 all of the abundance prior is available. The two
        # histories have empty-sky likelihoods 1 and q, and only the latter is reached.
        _, sia = forward_integrals(
            np.array([0.05, 0.1]), np.ones(2), np.ones(2), np.array([0, 1]), np.array([0, 1])
        )
        np.testing.assert_allclose(sia, [0.75, (0.1 + 0.095) / 2, 0.25], rtol=1e-14)

    def test_forward_comparison_uses_paired_errors_and_rejects_bias(self):
        # Large common batch fluctuations cancel in the paired differences.
        reference = np.arange(12.0).reshape(4, 3) + 10
        primary = reference + np.array([-0.25, 0.25, 0.25, -0.25])[:, None]
        pairs = np.stack((reference, primary), axis=1)
        report = paired_comparison("Olson SSA", pairs)
        np.testing.assert_allclose(report["difference_SE"], 0.25 / np.sqrt(3))
        pairs[:, 1, 2] += 1
        with self.assertRaisesRegex(ValueError, "Olson SSA joint_inside"):
            paired_comparison("Olson SSA", pairs)
        pairs[0, 1, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid forward"):
            paired_comparison("Olson SSA", pairs)


class TestNumericalMethods(unittest.TestCase):
    def test_low_q_certificate_excludes_old_hanson_cell(self):
        lower, upper, omitted = rare_bin_bound.certify()
        self.assertGreater(lower, 1.5e-38)
        self.assertLess(upper, 0.00024)
        self.assertLess(omitted, 0.033)
        self.assertGreater(lower, 5.286568431465974e-42)
        for shape in ("hanson", "olson", "cook"):
            bins = likelihood(shape)(np.array([0.0, 1.0, 2.0, 3.0]))
            self.assertTrue(np.isfinite(bins[0]).all())
            self.assertTrue(np.isnan(bins[1:, 0]).all())
            self.assertTrue(np.isfinite(bins[:, 1:]).all())

    def test_unresolved_mass_cannot_change_rounded_hanson_high_q_results(self):
        table = pd.read_csv(ROOT / "replication_results/fixed_q_mu_joint.csv")
        expected = {"Log-uniform": (99.8, 98.3, 85.1), "Soft cutoff": (95.3, 67.5, 17.2)}
        for prior, percentages in expected.items():
            for qp, percent, limit in zip("ABC", percentages, (0.033, 0.0033, 0.00033), strict=True):
                panel = table[
                    (table["shape"] == "hanson") & (table.mu0_prior == prior) & (table.q_prior == qp)
                ]
                resolved = panel[~panel.unresolved]
                high = resolved.loc[resolved.q_lower >= 0.9, "posterior_percent"].sum()
                # Hold relative weights elsewhere fixed. None of the omitted mass is high q.
                share = high / resolved.posterior_percent.sum()
                self.assertGreater((100 - limit) * share, percent - 0.05)
                self.assertLess(100 * share, percent + 0.05)

    def test_per_history_q_integrals_across_drivers(self):
        # The archived drivers are staged as independent scripts. Keep their
        # distinct derivative and curvature formulas under a common check.
        def load_kernel(script, name):
            path = ROOT / "original" / script
            with (
                chdir(path.parent),
                patch.object(sys, "path", [str(path.parent), *sys.path]),
                patch.dict(sys.modules),
            ):
                return runpy.run_path(str(path))[name]

        cook = load_kernel("cook_grid/analyze.py", "qkernel")
        speed = load_kernel("hanson_speed/qv_calculate.py", "qfunction")
        counts = np.array([0.0, 1.0, 3.0, 15.2, 100.0, 1000.0, 10000.0, 302389.0, 1e6])
        values, slopes = history_bins(counts)
        for i, (low, high) in enumerate(INTERVALS):
            with localcontext() as context:
                context.prec = 55
                a, b = Decimal(float(low)), Decimal(float(high))
                expected = []
                for k in counts:
                    n = Decimal(float(k)) + 1
                    weight = (b**n - a**n) / n
                    slope = (b**n * b.ln() - (a**n * a.ln() if a else 0) - weight) / n
                    expected.append((float(weight), float(slope)))
            weights, derivatives = np.array(expected).T
            for name, result in (
                ("fixed", (values[:, i], slopes[:, i])),
                ("cook", cook(counts, low, high)),
                ("speed", speed(counts, low, high)),
            ):
                with self.subTest(driver=name, low=low, high=high):
                    np.testing.assert_allclose(result[0], weights, rtol=2e-10, atol=1e-300)
                    # Near q=1 the analytic derivative subtracts nearly equal terms.
                    np.testing.assert_allclose(result[1], derivatives, rtol=2e-10, atol=2e-16)

    def test_exact_occupation_certificate(self):
        self.assertEqual(occupancy_bound.LIMITS, ((400, 5), (1000, 29), (10000, 382)))
        self.assertAlmostEqual(float(occupancy_bound.HUBBLE_TIME) * geometry.H0, 1)
        self.assertEqual((geometry.OR, geometry.OM), (0.000092, 0.315))
        self.assertAlmostEqual(geometry.OL, 0.684908)
        late, f, b = occupancy_bound.certify()
        self.assertEqual(late, 70_767)
        self.assertGreater(f, 2e-9)
        self.assertGreater(b, 0.09)

    def test_first_crossing_with_a_plateau_and_a_jump(self):
        # The raw signed estimate crosses 0.5 twice. The least-squares fit
        # pools the two middle blocks. Every bracket gives the first crossing.
        grid = np.arange(6)
        cdf = project(np.array([-0.1, 0.3, 0.75, 0.25, 0.8, 1.1]), np.ones(6))
        np.testing.assert_allclose(cdf, [0, 0.3, 0.5, 0.5, 0.8, 1])
        for lo, hi in ((0, 6), (1, 5), (1, 4)):
            self.assertEqual(inverse(grid[lo:hi], cdf[lo:hi], 0.5, True), 2)
        self.assertEqual(inverse(np.array([1, 2, 2, 4]), np.array([0, 0.2, 0.7, 1]), 0.5, False), 2)
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            inverse(grid, cdf[::-1], 0.5, True)
        with self.assertRaises(ArithmeticError):
            inverse(grid[:2], cdf[:2], 0.9, True)

    def test_count_continuity_correction_and_zero_weight_draws(self):
        x = np.arange(0.5, 201)
        axis = np.log10(x)
        base = x / 200
        # At x=100, the proxy 100.25 has crossed, while K=102 hasn't.
        # Each replicate has one zero-weight draw, so the drop is 0.006.
        actual = np.array([102, 0, 102, 0])
        predicted = np.array([100.25, 0, 100.25, 0])
        w = np.array([0.012, 0, 0.012, 0])
        rep = np.array([0, 0, 1, 1])
        for order in (np.arange(4), np.array([3, 0, 2, 1])):
            for scale in (0.5, 1, 2):
                result = fit_quantile(
                    100,
                    True,
                    axis,
                    base,
                    0.5,
                    actual[order],
                    predicted[order],
                    w[order],
                    rep[order],
                    scale=scale,
                )
                self.assertEqual(result[:4], (101, 101, 101, 0))

    def test_positive_check_needs_mass_in_each_stratum(self):
        x = np.arange(1, 202)
        points = np.arange(25, 180, 10)
        args = 100, np.log10(x), x / 200, 0.5, points, points
        self.assertEqual(positive_tail(*args, np.ones(len(points))), 95)
        with self.assertRaisesRegex(ArithmeticError, "weight"):
            positive_tail(*args, np.zeros(len(points)))

    def test_published_quantiles_and_sensitivity(self):
        audit = pd.read_csv(ROOT / "reference/realized_quantiles.csv")
        self.assertEqual(len(audit), 36)
        self.assertTrue(audit.window_multiplier.eq(1).all())
        self.assertTrue(audit.combined_SE.gt(0).all())
        np.testing.assert_allclose(audit.combined_SE, np.hypot(audit.histogram_SE, audit.correction_SE))
        for window in (audit.half_window_estimate, audit.double_window_estimate):
            np.testing.assert_allclose(window, audit.estimate, rtol=0, atol=1e-7)
        tail = audit[(audit["shape"] == "olson") & (audit.metric == 1) & (audit.p == 0.95)]
        self.assertEqual(len(tail), 2)
        self.assertTrue(tail.crossing_histories.gt(1000).all())
        self.assertEqual(
            dict(zip(tail.mu0_prior, tail.estimate, strict=True)),
            {"Soft cutoff": 56080, "Log-uniform": 78078},
        )
        for column in ("positive_4", "positive_8", "positive_12"):
            self.assertTrue((abs(tail[column] - tail.estimate) < 2 * tail.combined_SE).all())

    def test_missing_olson_supplement_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "tail_draws.txt").touch()
            with self.assertRaisesRegex(ValueError, "belong together"):
                rebuild_full.check_cache(directory, "olson")

    def test_unresolved_surface_values_match_the_poisson_floor(self):
        original = ROOT / "original"
        cases = [
            (
                "olson_surface/continuous_work/continuous_weights.npz",
                "Olson-Ord-SIA-surface-source.zip",
                "continuous_work/continuous_weights.npz",
                "logS",
                248,
            ),
            (
                "cook_grid/results/relative_weight_surface.npz",
                "Cook-gradual-replication.zip",
                "results/relative_weight_surface.npz",
                "log_relative_SIA_weight",
                38,
            ),
        ]
        for path, archive, member, key, count in cases:
            with self.subTest(path=path), ZipFile(original / "surfaces/sources" / archive) as source:
                with np.load(original / path) as current, np.load(BytesIO(source.read(member))) as raw:
                    mu = raw["mu"][:, None]
                    if key == "logS":
                        residual = raw["residual"]
                        bound = -mu * residual
                        np.testing.assert_allclose(
                            current["logT"][:, :-1],
                            np.log(-current[key][:, :-1] / residual[:-1]),
                        )
                    else:
                        bound = 1 + np.log(mu) - mu * (1 - raw["q"])
                    mask = raw[key] < bound - 1e-10
                    self.assertEqual(mask.sum(), count)
                    np.testing.assert_array_equal(current["unresolved"], mask)
                    np.testing.assert_allclose(
                        current[key], np.maximum(bound, raw[key]), rtol=1e-13, atol=1e-13
                    )
                    self.assertTrue((np.diff(current[key], axis=1) >= -1e-10).all())
