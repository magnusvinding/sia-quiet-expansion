"""Regression checks for the probability bounds and the numerical inversions."""

import runpy
import shutil
import sys
import tempfile
import unittest
from contextlib import chdir
from decimal import Decimal, localcontext
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from analysis import archived, arrival_bound, fixed, occupancy_bound, rare_bin_bound, rebuild_full
from analysis.common import ROOT
from analysis.fixed import INTERVALS, history_bins, likelihood
from analysis.kernel_bounds import bounded_bins
from model import geometry
from original.full_posterior.quantile_inversion import (
    fit_quantile,
    inverse,
    positive_tail,
    project,
)
from original.ssa.validate import compare_high_mu, forward_integrals, paired_comparison


class TestForwardSimulation(unittest.TestCase):
    def test_high_mu_compares_nonlinear_sky_and_combines_independent_errors(self):
        counts = np.tile([900, 1100], 128)
        sky = 1 / (counts + 1)
        grid = sky.mean()
        spatial = grid + np.array([-1, 1, -1, 1]) * 1e-5
        report = compare_high_mu("test", counts, 1000, grid, spatial)
        self.assertAlmostEqual(report["uniform_q_grid"]["forward"], (1 / 901 + 1 / 1101) / 2)
        self.assertAlmostEqual(
            report["uniform_q_spatial"]["difference_SE"],
            np.hypot(sky.std(ddof=1) / 16, spatial.std(ddof=1) / 2),
        )
        for label, mean_k, target, draws in [
            ("mean_K", 1100, grid, spatial),
            ("uniform_q_grid", 1000, 0.9 * grid, spatial),
            ("uniform_q_spatial", 1000, grid, 1.1 * spatial),
            ("uniform_q_spatial", 1000, grid, spatial * np.nan),
        ]:
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, label):
                compare_high_mu("test", counts, mean_k, target, draws)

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
    def test_collapse_near_zero_threshold(self):
        from analysis.cosmological_constant_figure import collapsed_share

        # Independent adaptive integration split at v = delta_min / sigma.
        d = np.array([0, 1e-12, 1e-6, 1e-3, 0.01, 1, 5])
        expected = [
            1,
            0.9999999999776625,
            0.9999886857333159,
            0.9941963286374491,
            0.960247345982123,
            0.18823045543898798,
            2.918138650489988e-7,
        ]
        np.testing.assert_allclose(collapsed_share(2 * d, 2), expected, rtol=2e-12, atol=0)

    def test_jensen_bounds_against_independent_convolution(self):
        from analysis.evidence_checks import jensen_bounds, launch_geometry

        # A separate uniform-conformal-time convolution and Simpson integration
        # give these odds for uniform p. Allow for the different quadratures.
        y, dy = fixed.quadrature()
        for shape, expected in (
            ("hanson", [3477.7506, 191.67033]),
            ("olson", [7940.1215, 198.15868]),
            ("cook", [2508.9190, 188.94898]),
        ):
            with self.subTest(shape=shape):
                _, mean = launch_geometry(shape, 10.0**y)
                bounds = [jensen_bounds(y, dy, mean, prior)[1] for prior in ("Log-uniform", "Soft cutoff")]
                np.testing.assert_allclose(bounds, expected, rtol=1e-6, atol=0)

    def test_rare_arrival_bounds(self):
        single, joint, arrival = arrival_bound.certify()
        unit = arrival_bound.UNIT
        self.assertGreater(single * 10**12, 6 * unit)
        self.assertGreater(joint * 10**12, 28 * unit)
        self.assertLess(10 * arrival, 94 * unit)

    def test_lens_volume_enclosures(self):
        from fractions import Fraction

        # Direct single-lens formula, including tangency, containment and no overlap.
        def volume(a, b, d):
            if b <= 0 or d >= a + b:
                return Fraction(0)
            if d <= abs(a - b):
                return Fraction(min(a, b) ** 3)
            return Fraction((a + b - d) ** 2 * (d * d + 2 * d * (a + b) - 3 * (a - b) ** 2), 16 * d)

        radii, fronts, mass = [30, 55, 43, 9, 16], [11, 55, 73, 0, -8], [2, 3, 5, 7, 11]
        for spacing in (0, 1, 7):
            lo, hi = (
                arrival_bound.weighted_volumes(radii, fronts, mass, spacing, upper) for upper in (False, True)
            )
            for j, (a, b) in enumerate(zip(lo, hi, strict=True)):
                exact = sum(
                    w * volume(x, y, j * spacing) for x, y, w in zip(radii, fronts, mass, strict=True)
                )
                self.assertLessEqual(a, exact)
                self.assertLessEqual(exact, b)
                self.assertLessEqual(b - a, 1)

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
            self.assertTrue(np.isfinite(bins[:3, 1:]).all())
            self.assertTrue(np.isnan(bins[3, 1]))
            self.assertTrue(np.isfinite(bins[3, 2:]).all())

    def test_cook_uses_poisson_weights_between_nodes_and_below_the_grid(self):
        mu = np.array([0.001, 0.05, 0.18, 0.48, 1.3, 3.8, 19.5, 91.54, 100.0])
        with np.load(ROOT / "original/cook_grid/results/posterior_kernels.npz") as data:
            by_count = data["by_count"]
        # Independent recursion for P(N=n) without scipy.stats.poisson.
        weights = np.exp(-mu)
        expected = np.outer(weights, by_count[0, :-2])
        for n in range(1, 209):
            weights = weights * (mu / n)
            expected += np.outer(weights, by_count[n, :-2])
        kernel = fixed.cook_kernel()
        np.testing.assert_allclose(kernel(np.log10(mu)), expected, rtol=2e-12, atol=0)
        # The public calculation must also bypass the old low-mu approximation.
        actual = likelihood("cook", for_integration=True)(np.log10(mu))
        # Empirical moments can hit the upper bounds near q=1. Compare the
        # constrained independent mixture and separately check the row totals.
        mean = fixed.launch_geometry("cook", mu)[1]
        constrained = bounded_bins(expected, mu, mean, fixed.Q_EDGES)
        np.testing.assert_allclose(actual, constrained, rtol=1e-9, atol=0)
        np.testing.assert_allclose(actual.sum(axis=1), expected.sum(axis=1), rtol=2e-12)
        self.assertAlmostEqual(actual[3].sum(), 0.794351560455733, places=12)
        # Evaluate both sides of the switch between the two estimators.
        y = np.array([np.nextafter(2.0, -np.inf), 2.0, np.nextafter(2.0, np.inf)])
        for row in kernel(y):
            np.testing.assert_allclose(row, expected[-1], rtol=1e-9, atol=0)

    def test_cook_rejects_missing_or_misplaced_fixed_counts(self):
        path = Path("original/cook_grid/results/posterior_kernels.npz")
        with np.load(ROOT / path) as data:
            saved = dict(data)
        counts = saved["by_count"]
        swapped = counts.copy()
        swapped[[2, 3]] = counts[[3, 2]]
        with tempfile.TemporaryDirectory() as tmp, patch.object(fixed, "ROOT", Path(tmp)):
            target = Path(tmp) / path
            target.parent.mkdir(parents=True)
            for changed in (counts[:-1], swapped):
                np.savez(target, **{**saved, "by_count": changed})
                with self.assertRaisesRegex(ValueError, "Cook"):
                    fixed.cook_kernel()

    def test_cook_closure_detects_mass_moved_across_the_high_q_threshold(self):
        def move_mass(*args):
            bins = bounded_bins(*args)
            # Move 1% of the high-q weight below 0.9 without changing any row total.
            bins[:, 2] += 0.01 * bins[:, 3:].sum(axis=1)
            bins[:, 3:] *= 0.99
            return bins

        with tempfile.TemporaryDirectory() as tmp:
            folder = archived.stage(Path(tmp), "cook_grid", unpack=True)
            with chdir(folder), patch.object(sys, "path", [str(folder), *sys.path]), patch.dict(sys.modules):
                driver = runpy.run_path(str(folder / "analyze.py"))
                integrate = driver["integrate"]
                inputs = driver["posterior_nodes"]()
                baseline, _ = integrate(*inputs)
                with patch.dict(integrate.__globals__, bounded_bins=move_mass):
                    changed, _ = integrate(*inputs)
        self.assertEqual(len(baseline), 8)
        for before, after in zip(baseline, changed, strict=True):
            with self.subTest(prior=before["mu_prior"], q_prior=before["q_prior"]):
                self.assertLess(abs(before["independent_q_bin_closure"]), 1e-10)
                shift = -0.01 * before["Pr_q_ge_90"]
                self.assertAlmostEqual(after["Pr_q_ge_90"] - before["Pr_q_ge_90"], shift, places=13)
                difference = after["independent_q_bin_closure"] - before["independent_q_bin_closure"]
                self.assertAlmostEqual(difference, shift, places=13)

    def test_bin_adjustment_respects_floors_and_feasible_totals(self):
        # At mean two the Jensen integral of q**2 gives these four floors.
        edges = np.linspace(0, 1, 5)
        raw = np.array(
            [
                [0.030, 0.090, 0.100, 0.182],
                [0.001, 0.002, 0.04, 0.05],
                [0.12, 0.041, 0.105, 0.211],
                [0.25] * 4,
            ]
        )
        result = bounded_bins(raw, np.full(4, 100.0), np.full(4, 2.0), edges)
        floor = np.array([1, 7, 19, 37]) / 192
        upper = np.array([1, 3, 5, 7]) / 32
        np.testing.assert_allclose(result[0, 2:], floor[2:])
        self.assertAlmostEqual(result[0].sum(), raw[0].sum())
        self.assertAlmostEqual(result[0, 0] / raw[0, 0], result[0, 1] / raw[0, 1])
        np.testing.assert_allclose(result[1], floor)
        self.assertAlmostEqual(result[2, 0], upper[0])
        self.assertAlmostEqual(result[2].sum(), raw[2].sum())
        np.testing.assert_allclose(result[3], upper)

    def test_bin_total_is_taken_before_poisson_and_width_clipping(self):
        edges = np.linspace(0, 1, 5)
        raw = np.array([[0, 0.15, 0.18, 0.16], [0.03, 0.04, 0.05, 0.27]])
        mu = np.array([2.0, 100.0])
        bins = bounded_bins(raw, mu, np.array([1.5, 2.0]), edges)
        self.assertGreater(bins[0, 0], 0)
        self.assertLess(bins[1, 3], 0.25)
        np.testing.assert_allclose(bins.sum(axis=1), raw.sum(axis=1), rtol=2e-15)

    def test_pooling_uses_bin_widths_and_preserves_the_integral(self):
        # A reversal between unequal-width bins inside their individual bounds.
        edges = np.array([0.0, 0.2, 0.5, 1.0])
        raw = np.array([[0.08, 0.04, 0.6]]) * np.diff(edges)
        bins = bounded_bins(raw, np.array([100.0]), np.array([4.0]), edges)
        np.testing.assert_allclose(bins[0] / np.diff(edges), [0.056, 0.056, 0.6], rtol=2e-15)
        self.assertAlmostEqual(bins.sum(), raw.sum())

    def test_hanson_off_grid_high_q_and_transition(self):
        # Independent time-domain integration gives E[K]=6.2628849244 at mu=6.5.
        # The linear and quadratic Taylor bounds bracket the mean over this bin.
        y = np.log10([6.5, 10 * (1 - 1e-10), 10 * (1 + 1e-10)])
        bins = likelihood("hanson", for_integration=True)(y)
        mean = bins[0, 5] / fixed.WIDTH[5]
        self.assertGreaterEqual(mean, 0.996555413)
        self.assertLessEqual(mean, 0.996563231)
        self.assertAlmostEqual(mean, 0.996562615, places=8)
        np.testing.assert_allclose(bins[1], bins[2], rtol=1e-8, atol=0)

    def test_jensen_between_simulation_nodes(self):
        # Mean counts from a separate time-domain integration at two former violations.
        for shape, mu, mean, kernel in (
            ("olson", 648.0, 396.09779557286544, fixed.olson_kernel),
            ("cook", 1200.0, 384.6580816117768, fixed.cook_kernel),
        ):
            with self.subTest(shape=shape):
                y = np.log10([mu])
                raw = kernel()(y)
                lower, _ = history_bins(np.array([mean]))
                bins = likelihood(shape, for_integration=True)(y)
                self.assertTrue(np.all(bins >= lower * (1 - 1e-9)))
                np.testing.assert_allclose(bins.sum(), raw.sum(), rtol=1e-13)

    def test_interpolated_fixed_speed_likelihood_obeys_bin_bounds(self):
        y = np.r_[np.linspace(-3, 10, 26001), np.log10([0.18, 0.48, 91000]), fixed.quadrature()[0]]
        mu = 10.0 ** y[:, None]
        width = np.diff(fixed.Q_EDGES)
        poisson = np.exp(-mu * (1 - fixed.Q_EDGES[1:])) * (-np.expm1(-mu * width)) / mu
        for shape in fixed.MAIN:
            with self.subTest(shape=shape):
                bins = likelihood(shape, for_integration=True)(y)
                self.assertTrue(np.all(bins <= width))
                self.assertTrue(np.all(bins >= np.minimum(poisson, width)))
                self.assertTrue(np.all(bins.sum(axis=1) >= -np.expm1(-mu[:, 0]) / mu[:, 0] - 1e-14))
                # Cook's last two averages used to decrease by about 0.00009 near mu=91,000.
                self.assertTrue(np.all(np.diff(bins / width, axis=1) >= -1e-14))

    def test_fixed_table_hides_floor_sensitive_cells(self):
        from analysis.result_tables import read_table

        path = ROOT / "replication_results/fixed_q_mu_joint.csv"
        table = read_table(path)
        cook = table.loc[
            (table["shape"] == "cook") & (table.log10_mu_lower == 9) & table.q_lower.isin([0.1, 0.5, 0.9])
        ]
        self.assertEqual(len(cook), 24)
        self.assertTrue(cook.unresolved.all() and cook.posterior_percent.isna().all())
        self.assertFalse(table.loc[table.q_atom, "unresolved"].any())
        with tempfile.TemporaryDirectory() as tmp:
            for floor in (1e-250, 1e-200):
                with self.subTest(floor=floor), patch.object(fixed, "INTERPOLATION_FLOOR", floor):
                    fixed.summarize(Path(tmp))
                    perturbed = read_table(Path(tmp) / path.name)
                    np.testing.assert_array_equal(perturbed.unresolved, table.unresolved)
                    np.testing.assert_allclose(
                        perturbed.posterior_percent,
                        table.posterior_percent,
                        rtol=1e-8,
                        atol=0,
                        equal_nan=True,
                    )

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
                # Vary only the first positive q bin. The separately masked
                # numerical tails are negligible at the displayed precision.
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
                    # Even the narrowest bins must resolve derivatives near 1e-15.
                    np.testing.assert_allclose(result[1], derivatives, rtol=2e-10, atol=1e-300)

    def test_outside_count_control_uses_retained_candidates(self):
        from scipy.stats import poisson

        from original.hanson_speed import analyze_speed as speed

        for rate in (1e-8, 0.01, 0.1, 2, 80, 1000):
            counts = np.arange(1, 2001)
            weights = poisson.pmf(counts, rate)
            self.assertAlmostEqual(
                speed.positive_count_control(rate), np.average(1 / (counts + 1), weights=weights), delta=2e-14
            )
        # Exaggerate the cut to distinguish truncated from full-count centering.
        job = dict(v=0.5, y=0.0, mu=1.0, ek=0.99, n=3, cut=0.5)
        history = np.array([[1.0, 0.0, 1.0], [2.0, 0.0, 2.0], [1.0, 1.0, 1.0]])
        with patch.object(speed, "JOBS", [job]), patch.object(speed, "read_history", return_value=history):
            value = speed.load_nodes()[0]["values"][2]
        expected = np.exp(-1) + (np.exp(-0.125) - np.exp(-1)) * speed.positive_count_control(
            0.5 * (1 - 0.125)
        )
        self.assertAlmostEqual(value, expected)

    def test_first_origin_excludes_overlapping_shell_geometry(self):
        source = ROOT / "original/hanson_production/sia_highmu/prior/extracted/sia_shifted_run"
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name in ("config.json", "first_origin.py"):
                shutil.copyfile(source / name, directory / name)
            grid = "cosmology_grid.npz"
            shutil.copyfile(
                ROOT / "original/hanson_tables/inputs/retained_cosmology" / grid, directory / grid
            )
            prepare = runpy.run_path(str(directory / "first_origin.py"))["prepare"]
            for v, smin in ((0.5, 0.4**3), (0.5, 1), (-0.5, 0), (1.01, 0)):
                with self.assertRaisesRegex(ValueError, "smin"):
                    prepare(v=v, smin=smin)
            # Supported full and observer-cone jobs still reach the volume integral.
            for smin in (0.0, 0.125):
                with patch.dict(prepare.__globals__, covered=Mock(side_effect=StopIteration)):
                    with self.assertRaises(StopIteration):
                        prepare(v=0.5, smin=smin)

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
