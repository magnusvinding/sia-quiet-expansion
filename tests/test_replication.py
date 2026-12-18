"""Regression tests for the public commands. All changes are made in temporary directories."""

import csv
import json
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

if __spec__ is not None and __spec__.parent:
    from .native_support import compile_driver
else:
    from native_support import compile_driver

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "replication_results"
HANSON_RUN = ROOT / "original/hanson_production/sia_highmu/prior/extracted/sia_shifted_run"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class ReplicationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.out = self.work / "results"

    def run_script(self, script, *args, succeeds=True):
        result = subprocess.run(
            [sys.executable, ROOT / script, *args],
            cwd=self.work,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
        )
        self.assertEqual(result.returncode == 0, succeeds, result.stdout)
        return result.stdout

    def copy_results(self):
        shutil.copytree(RESULTS, self.out, ignore=shutil.ignore_patterns("figures"))

    def change(self, table, column, value, **keys):
        path = self.out / (table + ".csv")
        rows = read_rows(path)
        matches = [r for r in rows if all(r[k] == v for k, v in keys.items())]
        self.assertEqual(len(matches), 1)
        matches[0][column] = value
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def verify(self, succeeds):
        output = self.run_script("reproduce.py", "--verify-only", "--out", self.out, succeeds=succeeds)
        summary = read_rows(self.out / "verification_summary.csv")
        self.assertEqual(all(r["passed"] == r["values_checked"] for r in summary), succeeds, output)
        return output

    def test_compare_published_tables(self):
        self.copy_results()
        # A diagnostic based on subtracting two large numbers can vary
        # slightly between CPUs. Reordering uniquely keyed rows is harmless.
        self.change(
            "hanson_high_abundance_occupancy_bound",
            "absolute_quadrature_change",
            "0.0001833736896514",
            mu="1000000000.0",
        )
        # Observed on ARM64 when subtracting two estimates near 99.95%.
        speed = dict(shape="hanson", mu0_prior="Log-uniform", q_prior="Uniform", speed="uniform")
        self.change("speed_estimators", "difference_percentage_points", "9.654160493255404e-06", **speed)
        path = self.out / "front_distance_example.csv"
        header, *rows = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join([header, *reversed(rows)]) + "\n", encoding="utf-8")
        self.run_script("analysis/compare_results.py", self.out)

        self.change("speed_estimators", "difference_percentage_points", "0.0", **speed)
        error = self.run_script("analysis/compare_results.py", self.out, succeeds=False)
        self.assertIn("speed_estimators.csv: difference_percentage_points", error)
        self.change("speed_estimators", "difference_percentage_points", "9.654160493255404e-06", **speed)
        # A shared estimate has an exactly zero difference, even on another CPU.
        self.change(
            "speed_estimators",
            "difference_percentage_points",
            "1e-14",
            shape="olson",
            mu0_prior="Log-uniform",
            q_prior="Uniform",
            speed="0.1",
        )
        # Check the distance and a tiny nonzero empty-sky probability.
        self.change(
            "front_distance_example", "comoving_radius_Gly", "99.0", age_Gyr="5.0", speed_over_c="0.5"
        )
        self.change("olson_point_weights", "probability_empty", "0.0", mu="562.341325190349", q="0.0")
        # A prescribed q differs even one representable float below its endpoint.
        self.change("cook_point_weights", "q", "0.9999999999999999", mu="10000000000.0", q="1.0")
        self.change("matched_fraction_weights", "fraction", "0.999999995", fraction="1.0")
        self.change("hanson_high_abundance_occupancy_bound", "q_min", "0.0001000000001", mu="50000.0")
        error = self.run_script("analysis/compare_results.py", self.out, succeeds=False)
        self.assertIn("cook_point_weights.csv: q at ", error)
        self.assertIn("matched_fraction_weights.csv: fraction at ", error)
        self.assertIn("hanson_high_abundance_occupancy_bound.csv: q_min at ", error)
        self.assertIn("front_distance_example.csv: comoving_radius_Gly", error)
        self.assertIn("olson_point_weights.csv: probability_empty", error)
        self.assertIn("speed_estimators.csv: difference_percentage_points at shape=olson", error)

    def test_verifier_detects_wrong_front_and_decision_date_values(self):
        self.copy_results()
        for column in ("comoving_radius_Gly", "static_radius_Gly"):
            self.change("front_distance_example", column, "0.5", age_Gyr="5.0", speed_over_c="1.0")
        # A wrong shared posterior should fail even if the weights imply it.
        shared = dict(shape="cook", mu0_prior="Log-uniform", date_Gyr="6.0")
        for column, value in (
            ("posterior_percent", "40.0"),
            ("high_q_weight", "0.04"),
            ("total_weight", "0.1"),
        ):
            self.change("decision_dates_dense", column, value, **shared)
        # A wrong weight between the original dates should also be detected.
        self.change(
            "decision_dates_dense",
            "high_q_weight",
            "0.0",
            shape="hanson",
            mu0_prior="Soft cutoff",
            date_Gyr="5.12",
        )
        self.verify(False)
        report = read_rows(self.out / "verification.csv")
        failures = {
            r["calculation"]: int(r["values_checked"]) - int(r["passed"])
            for r in report
            if r["values_checked"] != r["passed"]
        }
        self.assertEqual(
            failures,
            {
                "front_distance_example.comoving_radius_Gly vs cosmic time": 1,
                "front_distance_example.static_radius_Gly vs cosmic time": 1,
                "Dense decision dates vs five-date calculation": 1,
                "Dense decision dates vs evidence weights": 1,
            },
        )

    def test_decision_date_labels_must_match_the_light_cones(self):
        self.copy_results()
        path = self.out / "decision_dates_dense.csv"
        rows = read_rows(path)
        # A complete row still satisfies the posterior/weight identity after a label swap.
        swap = {"5.4": "6.4", "6.4": "5.4"}
        for prior, message in (
            ("Log-uniform", "disagree between abundance priors"),
            ("Soft cutoff", "increase with age"),
        ):
            for row in rows:
                if row["shape"] == "cook" and row["mu0_prior"] == prior and row["date_Gyr"] in swap:
                    row["date_Gyr"] = swap[row["date_Gyr"]]
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(reversed(rows))
            self.assertIn(message, self.verify(False))

    def test_shifted_q_boundary_fails_both_checks(self):
        self.copy_results()
        # Move both sides together. The bins still meet and sum to the same
        # interval, but the last bin is now 5% narrower.
        panel = dict(shape="hanson", mu0_prior="Log-uniform", q_prior="A", log10_mu_lower="9")
        self.change("fixed_q_mu_joint", "q_upper", "0.999999905", q_lower="0.999999", **panel)
        self.change("fixed_q_mu_joint", "q_lower", "0.999999905", q_upper="1.0", **panel)
        for error in (
            self.verify(False),
            self.run_script("analysis/compare_results.py", self.out, succeeds=False),
        ):
            self.assertIn("fixed_q_mu_joint.csv", error)
            self.assertIn("invalid bin", error)
            self.assertIn("0.999999905", error)

    def test_invalid_quiet_and_intrinsic_endpoints_fail_both_checks(self):
        self.copy_results()
        # Both shifts are smaller than the relative tolerance for computed estimates.
        self.change("hanson_small_q_checks", "q_max", "1.000000005", mu="100", q_min="0.99")
        self.change(
            "intrinsic_surface", "intrinsic_nonexpansion", "0.999999995", mu0="10000000000.0", p="0.0"
        )
        for error in (
            self.verify(False),
            self.run_script("analysis/compare_results.py", self.out, succeeds=False),
        ):
            self.assertIn("hanson_small_q_checks.csv", error)
            self.assertIn("q_max", error)
            self.assertIn("intrinsic_surface.csv", error)
            self.assertIn("intrinsic_nonexpansion", error)

    def test_off_grid_abundances_fail_both_checks(self):
        self.copy_results()
        self.change("hanson_small_q_checks", "mu", "10001", mu="10000", q_min="0.5")
        for abundance in ("10000000000.000002", "-1.0"):
            with self.subTest(abundance=abundance):
                self.change("intrinsic_surface", "mu0", abundance, mu0="10000000000.0", p="0.0")
                for error in (
                    self.verify(False),
                    self.run_script("analysis/compare_results.py", self.out, succeeds=False),
                ):
                    self.assertIn("Invalid mu0 abundance", error)
                    self.assertIn("Invalid mu abundance", error)
                self.change("intrinsic_surface", "mu0", "10000000000.0", mu0=abundance, p="0.0")

    def test_unresolved_posterior_cannot_be_published_as_a_point(self):
        self.copy_results()
        panel = dict(shape="hanson", mu0_prior="Log-uniform", q_prior="A", log10_mu_lower="2", q_upper="0.1")
        self.change("fixed_q_mu_joint", "posterior_percent", "5.286568431465974e-42", **panel)
        self.change("fixed_q_mu_joint", "unresolved", "False", **panel)
        for error in (
            self.verify(False),
            self.run_script("analysis/compare_results.py", self.out, succeeds=False),
        ):
            self.assertIn("Invalid unresolved", error)

    def test_swapping_high_q_bars_preserves_totals_but_fails_verification(self):
        self.copy_results()
        for table, field, value in (
            ("fixed_q_mu_joint", "log10_mu_lower", "9"),
            ("fixed_q_intrinsic_joint", "intrinsic_lower", "0.5"),
        ):
            path = self.out / (table + ".csv")
            rows = read_rows(path)
            a, b = [
                r
                for r in rows
                if r["shape"] == "hanson"
                and r["q_prior"] == "A"
                and r["mu0_prior"] == "Log-uniform"
                and r[field] == value
                and r["q_lower"] in {"0.9999", "0.99999"}
            ]
            if table == "fixed_q_mu_joint":
                self.assertEqual([round(float(r["posterior_percent"]), 2) for r in (a, b)], [8.93, 52.29])
            a["posterior_percent"], b["posterior_percent"] = b["posterior_percent"], a["posterior_percent"]
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(reversed(rows))
        error = self.verify(False)
        for table in ("fixed_q_mu_joint", "fixed_q_intrinsic_joint"):
            self.assertIn(table + " cells / hanson / Log-uniform / A", error)
        self.assertIn("4 checks failed", error)

    def test_swapped_explanations_fail_even_when_panel_totals_are_preserved(self):
        self.copy_results()
        table = "benchmark_outcomes"
        rows = read_rows(self.out / (table + ".csv"))
        for prior, qp, a, b in (("Log-uniform", "B", "1", "2"), ("Soft cutoff", "C", "3", "4")):
            keys = dict(shape="hanson", mu0_prior=prior, q_prior=qp, figure="1")
            values = {
                r["category"]: r["posterior_percent"] for r in rows if all(r[k] == v for k, v in keys.items())
            }
            self.change(table, "posterior_percent", values[b], category=a, **keys)
            self.change(table, "posterior_percent", values[a], category=b, **keys)
        error = self.verify(False)
        self.assertIn("benchmark_outcomes inside vs two civilization outcomes", error)
        self.assertIn("benchmark_outcomes no other civilization given no launches", error)
        self.assertIn("2 checks failed", error)

    def test_standalone_analyzers_invalidate_only_verification_reports(self):
        self.out.mkdir()
        notes = self.out / "verification_notes.csv"
        notes.write_text("keep", encoding="utf-8")
        for script, args in (
            ("spatial", ()),
            ("eight_shapes", ()),
            ("fixed", ()),
            ("rebuild_full", ("hanson",)),
        ):
            with self.subTest(script=script):
                reports = [self.out / name for name in ("verification.csv", "verification_summary.csv")]
                for report in reports:
                    report.write_text("old", encoding="utf-8")
                self.run_script("analysis/" + script + ".py", *args, "--out", self.out)
                for report in reports:
                    self.assertFalse(report.exists())
                self.assertEqual(notes.read_text(encoding="utf-8"), "keep")

    def test_cook_rejects_the_old_interpolated_headline(self):
        self.copy_results()
        prior = dict(mu_prior="Soft cutoff", q_prior="A")
        # A match to the frozen archive alone does not validate the current estimator.
        old = next(
            row
            for row in read_rows(ROOT / "reference/cook_fixed_p1.csv")
            if all(row[k] == v for k, v in prior.items())
        )
        self.change("cook_fixed_p1", "Pr_q_ge_90", old["Pr_q_ge_90"], **prior)
        error = self.verify(False)
        self.assertIn("Cook 24-point vs 32-point Pr_q_ge_90", error)
        self.assertNotIn("Cook fixed-p posterior Pr_q_ge_90", error)

    def test_verifier_rejects_a_large_cook_closure_error(self):
        self.copy_results()
        self.change(
            "cook_fixed_p1",
            "independent_q_bin_closure",
            "-0.01",
            mu_prior="Log-uniform",
            q_prior="Uniform",
        )
        self.assertIn("Cook high-q bins vs unbinned complement", self.verify(False))

    def test_tiny_resolved_cell_cannot_be_zeroed(self):
        self.copy_results()
        self.change(
            "fixed_q_mu_joint",
            "posterior_percent",
            "0",
            shape="hanson",
            q_prior="A",
            mu0_prior="Log-uniform",
            log10_mu_lower="2",
            q_lower="0.1",
        )
        self.assertIn("fixed_q_mu_joint cells / hanson", self.verify(False))

    def test_included_results_pass(self):
        self.copy_results()
        for table in ("sia_example.csv", "decision_dates_dense.csv"):
            path = self.out / table
            header, *rows = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join([header, *reversed(rows)]) + "\n", encoding="utf-8")
        output = self.verify(True)
        self.assertIn("No numerical check:", output)
        self.assertNotIn("front_distance_example", output)
        self.assertIn("analysis/compare_results.py", output)
        report = read_rows(self.out / "verification.csv")
        ranges = [r for r in report if r["comparison"] == "probability range"]
        self.assertEqual(len(ranges), 50)
        self.assertEqual(sum(int(r["passed"]) for r in ranges), 16275)
        cells = [r for r in report if r["comparison"] == "joint cell integration"]
        self.assertEqual(sum(int(r["passed"]) for r in cells), 5744)
        for label, count in (
            ("inside vs two civilization outcomes", 112),
            ("no other civilization given no launches", 112),
            ("binwise Jensen bound", 30),
        ):
            self.assertEqual(sum(int(r["passed"]) for r in report if label in r["calculation"]), count)
        worked = [r for r in report if r["calculation"].startswith("Worked example / ")]
        self.assertEqual(sum(int(r["passed"]) for r in worked), 58)

    def test_speed_joint_normalization_and_quiet_marginal(self):
        from analysis.result_tables import read_table
        from analysis.verify import check_marginals

        def result(name):
            table = read_table(RESULTS / (name + ".csv"))
            if name == "speed_q_joint":
                first = (
                    (table["shape"] == "hanson")
                    & (table.mu0_prior == "Log-uniform")
                    & (table.q_prior == "A")
                    & (table.v_lower == 0)
                )
                table.loc[first & (table.q_lower == 0.9), "posterior_percent"] += 20
            return table

        failures = []

        def check(name, actual, expected, tolerance, *args):
            if (abs(actual - expected) > tolerance).any():
                failures.append(name)

        check_marginals(result, check)
        self.assertEqual(
            failures, ["speed_q_joint sums to 100", "speed_q_joint vs uniform-speed high-q probability"]
        )

    def test_speed_cell_uncertainty_and_flags_are_checked_by_key(self):
        from analysis.result_tables import read_table
        from analysis.verify import check_speed_cells

        table = read_table(RESULTS / "speed_q_joint.csv").iloc[::-1].copy()
        cell = (
            (table["shape"] == "olson")
            & (table.mu0_prior == "Log-uniform")
            & (table.q_prior == "Uniform")
            & (table.v_lower == 0.8)
            & (table.q_lower == 0.9999999)
        )
        self.assertTrue(table.loc[cell, "exceeds_evidence_bound"].item())
        self.assertAlmostEqual(table.loc[cell, "mc_se_percentage_points"].item(), 0.00721738308, places=10)
        table.loc[cell, "exceeds_evidence_bound"] = False
        table.loc[cell, "mc_se_percentage_points"] = 0
        failures = {}

        def check(name, actual, expected, tolerance, *args):
            errors = abs(actual.to_numpy(float) - expected)
            failures[name.split()[0]] = np.count_nonzero(errors > tolerance)

        check_speed_cells(lambda name: table, check)
        self.assertEqual(failures["speed_q_joint.posterior_percent"], 0)
        self.assertEqual(failures["speed_q_joint.mc_se_percentage_points"], 1)
        self.assertEqual(failures["speed_q_joint.exceeds_evidence_bound"], 1)

    def test_verifier_detects_rescaling_even_when_ratios_and_order_survive(self):
        self.copy_results()
        for name in (
            "intrinsic_only_posterior",
            "planet_frequencies",
            "matched_fraction_weights",
            "conditional_territories",
        ):
            path = self.out / (name + ".csv")
            rows = read_rows(path)
            for row in rows:
                if name == "intrinsic_only_posterior":
                    row["p_at_most_0.1_given_q_zero_percent"] = "50"
                elif name == "planet_frequencies":
                    for field in ("civs_per_MW", "civs_per_planet"):
                        row[field] = str(10 * float(row[field]))
                    row["planets_per_civilization"] = str(float(row["planets_per_civilization"]) / 10)
                elif name == "matched_fraction_weights" and row["fraction"] == "0.999":
                    for field in ("quiet_weight", "ratio"):
                        row[field] = str(10 * float(row[field]))
                elif name == "conditional_territories" and row["metric"] == "civs_per_quiet_territory":
                    for field in ("p05", "median", "p95"):
                        row[field] = str(10 * float(row[field]))
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(reversed(rows))
        self.verify(False)
        failures = {
            r["calculation"]: int(r["values_checked"]) - int(r["passed"])
            for r in read_rows(self.out / "verification.csv")
            if r["values_checked"] != r["passed"]
        }
        self.assertEqual(
            failures,
            {
                "intrinsic_only_posterior via launch abundance": 2,
                "planet_frequencies.civs_per_MW vs geometry": 39,
                "planet_frequencies.civs_per_planet vs geometry": 39,
                "planet_frequencies.planets_per_civilization vs geometry": 39,
                "matched_fraction_weights.quiet_weight": 1,
                "matched_fraction_weights.ratio": 1,
                "conditional_territories percentiles vs spatial histograms": 48,
            },
        )

    def test_verifier_rejects_bad_percentages_partitions_and_launch_counts(self):
        self.copy_results()
        prior = dict(mu0_prior="Soft cutoff", q_prior="A")
        cases = [
            (
                "inside_by_shape",
                "inside_percent",
                150,
                dict(shape="olson", **prior),
                ["inside_by_shape.inside_percent in [0, 100]", "inside_by_shape vs component probabilities"],
            ),
            (
                "speed_above_half",
                "posterior_percent",
                -5,
                dict(shape="cook1", mu0_prior="Log-uniform", q_prior="Uniform"),
                [
                    "speed_above_half.posterior_percent in [0, 100]",
                    "speed_above_half vs component probabilities",
                ],
            ),
            (
                "outcomes",
                "posterior_percent",
                7,
                dict(shape="hanson", figure="explanations", category="1", **prior),
                ["outcomes sums", "inside_by_shape vs component probabilities"],
            ),
            (
                "hanson_launch_statistics",
                "expected_K",
                3023894.693081204,
                dict(mu="10000000000.0"),
                ["hanson_launch_statistics.expected_K vs geometry"],
            ),
        ]
        for table, field, value, keys, checks in cases:
            with self.subTest(table=table):
                self.change(table, field, value, **keys)
                error = self.verify(False)
                for check in checks:
                    self.assertIn(check, error)
                shutil.copyfile(RESULTS / (table + ".csv"), self.out / (table + ".csv"))

    def test_weak_high_abundance_bound_fails(self):
        self.copy_results()
        # A negative log bound alone permits almost all observers to be outside.
        self.change(
            "hanson_high_abundance_occupancy_bound", "ln_outside_probability_upper", "-0.01", mu="50000.0"
        )
        self.assertIn("P(outside) < 1e-9", self.verify(False))

    def test_verify_rejects_extrapolation_in_place_of_extended_run(self):
        self.copy_results()
        # Both round to one inside. The log estimate must come from the simulations.
        self.change(
            "hanson_small_q_checks",
            "ln_outside_probability_upper_estimate",
            "-45.19779362428585",
            mu="10000",
            q_min="0.0001",
        )
        self.assertIn("Hanson extended outside upper estimate", self.verify(False))

    def test_extended_histories_require_both_seeds_and_the_full_schedule(self):
        from analysis.rare import extended_log_normalizer as pooled

        originals = [
            np.loadtxt(HANSON_RUN / f"fixed10000_{i}.tsv", skiprows=1, encoding="utf-8") for i in range(2)
        ]
        shutil.copytree(ROOT / "data/hanson_small_q", self.out)
        first, second = sorted(self.out.glob("extended10000_*.tsv"))
        ends = [float(p.read_text(encoding="utf-8").splitlines()[-1].split()[2]) for p in (first, second)]
        expected = np.logaddexp(*ends) - np.log(2)
        self.assertAlmostEqual(pooled(self.out, originals), expected, places=10)
        rows = second.read_text(encoding="utf-8").splitlines(keepends=True)
        for defect, data in [
            ("truncated", "".join(rows[:-1])),
            ("same seed twice", first.read_text(encoding="utf-8")),
            ("skipped stage", "".join(rows[:-2] + [rows[-1]] * 2)),
        ]:
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                second.write_text(data, encoding="utf-8")
                pooled(self.out, originals)

    def test_corrupted_probabilities_paths_and_realized_percentiles_fail(self):
        self.copy_results()
        prior = dict(shape="hanson", mu0_prior="Log-uniform", q_prior="A")
        self.change("fixed_headlines", "q_ge_90_percent", "0", p="1", **prior)
        self.change("full_headlines", "high_q_and_inside_given_evidence_pct", "0", **prior)
        self.change(
            "benchmark_speed",
            "q_ge_90_percent",
            "0",
            shape="olson",
            mu0_prior="Log-uniform",
            q_prior="A",
            speed="0.5",
        )
        self.change(
            "path_weights",
            "relative_weight",
            "1",
            shape="cook",
            mu0_prior="Soft cutoff",
            available_paths="both",
        )
        self.change(
            "intrinsic_surface", "relative_weight", "2", mu0="10000.0", intrinsic_nonexpansion="0.999"
        )
        self.change("hanson_conditional_full", "median", "100000", mu0_prior="Log-uniform", panel="2")
        self.change("hanson_conditional_full", "median", "6.5", mu0_prior="Soft cutoff", panel="3")
        self.verify(False)
        failures = {
            r["calculation"]: int(r["values_checked"]) - int(r["passed"])
            for r in read_rows(self.out / "verification.csv")
        }
        for section in (
            "Fixed speed q_ge_90_percent",
            "Full posterior high_q_and_inside_given_evidence_pct",
            "Olson speed 0.5",
            "Relative weights of all four paths",
            "Quiet odds vs Jensen lower bound / cook / Soft cutoff / p=uniform",
            "Worked example / 3D weight ratio",
        ):
            self.assertEqual(failures[section], 1)
        self.assertEqual(failures["hanson realized launch counts and dates"], 2)

    def test_truncation_duplicate_and_missing_table_clear_old_success(self):
        self.copy_results()
        path = self.out / "path_weights.csv"
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        for defect, contents in [
            ("truncated", lines[:2]),
            ("duplicate", lines[:-1] + [lines[1]]),
            ("missing", None),
        ]:
            with self.subTest(defect=defect):
                for report in ("verification.csv", "verification_summary.csv"):
                    shutil.copyfile(RESULTS / report, self.out / report)
                if contents is None:
                    path.unlink()
                else:
                    path.write_text("".join(contents), encoding="utf-8")
                self.assertIn(path.name, self.verify(False))
                self.assertFalse((self.out / "verification.csv").exists())

    def test_cook_fixed_count_uncertainty(self):
        rows = read_rows(RESULTS / "cook_point_weights.csv")
        fixed = {
            (float(r["mu"]), float(r["q"])): float(r["relative_MC_SE"])
            for r in rows
            if r["weight_method"].startswith("fixed-count") and r["relative_SIA_weight"]
        }
        self.assertEqual(len(fixed), 131)
        self.assertTrue(all(se > 0 for se in fixed.values()))
        # Independent propagation from the two sets of archived count histograms.
        self.assertAlmostEqual(fixed[100.0, 0.9], 0.002728932068956098, places=14)
        self.assertAlmostEqual(fixed[100.0, 0.99], 0.0002114489366084321, places=14)
        self.assertEqual([(round(mu, 2), q) for (mu, q), se in fixed.items() if se > 0.1], [(56.23, 0.5)])

        self.copy_results()
        self.change("cook_point_weights", "relative_MC_SE", "", mu="100.0", q="0.9")
        self.assertIn("relative_MC_SE", self.verify(False))

    def test_archived_generators_keep_bundled_files_separate(self):
        for name in ("hanson_production", "hanson_surface", "olson_grid", "olson_surface", "mixed_prior"):
            shutil.copytree(
                ROOT / "original" / name,
                self.work / name,
                ignore=shutil.ignore_patterns("outputs", "__pycache__"),
            )
        cases = [
            ("hanson_surface", "build_data.py", (), "continuous_weights.npz"),
            ("olson_surface", "build_grid.py", (), "continuous_work/continuous_weights.npz"),
            ("mixed_prior", "decision_weights.py", ("--from-moments",), "results.csv"),
        ]
        for name, script, args, bundled in cases:
            with self.subTest(script=script):
                directory = self.work / name
                original = directory / bundled
                # A stale bundled file must neither be read for validation nor overwritten.
                original.write_bytes(b"sentinel")
                self.run_script(directory / script, *args)
                self.assertEqual(original.read_bytes(), b"sentinel")
                self.assertGreater((directory / "outputs" / original.name).stat().st_size, 0)
                self.run_script(directory / script, *args, "--out", original.parent, succeeds=False)
                self.assertEqual(original.read_bytes(), b"sentinel")

    def test_cook_grid_creates_run_directory_and_reuses_complete_files(self):
        driver = self.work / "run.py"
        shutil.copyfile(ROOT / "original/cook_grid/run.py", driver)
        shutil.copyfile(ROOT / "original/grid_batches.py", self.work / "grid_batches.py")
        for name in ("simulate", "simulate.exe", "inverse.bin", "grid.txt", "split.txt"):
            (self.work / name).write_bytes(b"fixture")
        run_task = runpy.run_path(str(driver))["run_task"]
        task = ("grid", 0, 3, 0, 42)
        target = self.work / "runs/grid_000_00.bin"

        def simulate(args, *, cwd, check):
            self.assertTrue(check)
            self.assertEqual(cwd, self.work)
            self.assertEqual(Path(args[-1]).parent.parent, target.parent)
            Path(args[-1]).write_bytes(bytes(12))

        with patch("subprocess.run", side_effect=simulate) as simulator:
            run_task(task)
            self.assertEqual(target.read_bytes(), bytes(12))
            run_task(task)
            simulator.assert_called_once()
            target.write_bytes(b"x" * 12)
            run_task(task)
            self.assertEqual(target.read_bytes(), bytes(12))
            (self.work / "inverse.bin").write_bytes(b"changed")
            run_task(task)
            run_task((*task[:-1], 43))
            self.assertEqual(simulator.call_count, 4)

    def test_tempered_samplers_reject_missing_or_incomplete_cdf(self):
        low = HANSON_RUN
        cdf = self.work / "birth.tsv"
        for name in ("tempered", "tempered_v2"):
            exe = compile_driver(low / f"{name}.cpp", self.work, openmp=True)
            for contents in (None, "", "0 1\n", "0 1\n0.9 2\n", "0 1\n1 0\n"):
                with self.subTest(sampler=name, contents=contents):
                    cdf.unlink(missing_ok=True)
                    if contents is not None:
                        cdf.write_text(contents, encoding="utf-8")
                    run = subprocess.run(
                        [exe, cdf, "out.tsv", "1", ".5", "0", "4", "1", "19", "1"],
                        cwd=self.work,
                        capture_output=True,
                        timeout=10,
                    )
                    self.assertEqual(run.returncode, 2, run.stderr)
                    self.assertIn(b"CDF", run.stderr)
                    self.assertFalse((self.work / "out.tsv").exists())

            cdf.write_text("0 1\n1 2\n", encoding="utf-8")
            command = [exe, cdf, "out.tsv", "1", ".5", "0", "4", "1", "19", "1"]
            bad = subprocess.run([*command, "missing.txt"], cwd=self.work, capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn(b"schedule", bad.stderr)
            # A real fixed schedule must survive the input checks.
            subprocess.run(
                [*command, low / "schedule1000_fixed.txt"],
                cwd=self.work,
                capture_output=True,
                check=True,
                timeout=10,
            )
            (self.work / "out.tsv").unlink()

    def test_hanson_jobs_preserve_archived_cross_fit_assignments(self):
        shutil.copyfile(HANSON_RUN / "run_all.py", self.work / "run_all.py")
        run_ordinary = runpy.run_path(str(self.work / "run_all.py"))["run_ordinary"]
        # These are the two historical splits that differ from block-index order.
        for name, mu, samples, seed, boundary in (
            ("base0.1", 0.1, 1000000, 71110, 49),
            ("base1000_more", 1000, 100000, 667991, 4),
        ):
            with self.subTest(name=name), patch("subprocess.run"):
                run_ordinary(name, mu, samples, seed)
                job = (self.work / (name + ".job")).read_text(encoding="utf-8")
                order = list(map(int, job.split("block_order")[-1].split()))
                expected = list(range(samples // 10000))
                expected[boundary : boundary + 2] = [boundary + 1, boundary]
                self.assertEqual(order, expected)

    def test_tempered_extension_keeps_original_stages(self):
        exe = compile_driver(HANSON_RUN / "tempered.cpp", self.work, openmp=True)
        cdf = self.work / "birth.tsv"
        cdf.write_text("0 1\n1 2\n", encoding="utf-8")
        out = self.work / "trace.tsv"
        command = [exe, cdf, out, "3", ".5", "0", "4", "1", "19", "1", HANSON_RUN / "schedule10000_fixed.txt"]
        subprocess.run(command, capture_output=True, check=True, timeout=15)
        original = out.read_bytes()
        self.assertAlmostEqual(float(original.splitlines()[-1].split()[1]), 0.01)
        subprocess.run([*command, "--extend-small-q"], capture_output=True, check=True, timeout=15)
        extended = out.read_bytes()
        self.assertTrue(extended.startswith(original))
        self.assertEqual(len(extended.splitlines()) - len(original.splitlines()), 48)
        self.assertAlmostEqual(float(extended.splitlines()[-1].split()[1]), 0.0001, places=14)

    def test_hanson_block_order_is_stable_and_preserves_every_draw(self):
        exe = compile_driver(HANSON_RUN / "simulate.cpp", self.work, openmp=True)
        cdf, job, output = (self.work / name for name in ("cdf", "job", "histories"))
        cdf.write_text("0 0\n1 1\n", encoding="utf-8")
        spec = "1 .5 20003 71110 1 1\n0 1\n0 1\n1\n"

        def simulate(threads, order=""):
            job.write_text(spec + order, encoding="utf-8")
            subprocess.run([exe, cdf, job, output, str(threads), "compact"], check=True)
            return output.read_bytes().splitlines()[1:]

        rows = simulate(1)
        self.assertEqual(len(rows), 20003)
        self.assertEqual(simulate(4), rows)
        # An explicit order can move the shorter final block without changing any draws.
        expected = rows[20000:] + rows[:20000]
        for threads in (1, 4):
            self.assertEqual(simulate(threads, "block_order 2 0 1\n"), expected)

        for bad in ("0 0 2", "0 1", "0 1 3", "0 1 2 3"):
            with self.subTest(order=bad):
                job.write_text(spec + "block_order " + bad, encoding="utf-8")
                output.write_bytes(b"keep")
                result = subprocess.run([exe, cdf, job, output, "2"], capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"block_order", result.stderr)
                self.assertEqual(output.read_bytes(), b"keep")

    def test_hanson_sampler_requires_complete_birth_lookup(self):
        exe = compile_driver(ROOT / "original/hanson_tables/stratify_radiation.cpp", self.work, openmp=True)
        lookup = self.work / "birth_lookup.txt"
        args = [str(exe), str(lookup), "20", "2026111701", "3"]
        valid = "3 8\n0 2\n1 1\n2 0\n"
        for contents in (
            None,
            "",
            "3 8\n0 2\n1 1\n",
            valid.replace("3 8", "3 4"),
            valid.replace("1 1", "1 0"),
            valid + "2 0\n",
        ):
            with self.subTest(contents=contents):
                if contents is not None:
                    lookup.write_text(contents, encoding="utf-8")
                run = subprocess.run(args, capture_output=True, encoding="utf-8")
                self.assertNotEqual(run.returncode, 0)
                self.assertIn(lookup.name, run.stderr)
                self.assertEqual(run.stdout, "")
        lookup.write_text(valid, encoding="utf-8")
        result = json.loads(subprocess.check_output(args))
        self.assertEqual([sum(row) for row in result["hist"]], [20] * 4)

    def test_hanson_history_staging_and_reuse(self):
        run = runpy.run_path(str(ROOT / "original/hanson_speed/history_runner.py"))["run_history"]
        output = self.work / "sample.tsv"
        args = (output, "simulate_fast", 2, 0.5, 1, 2, 19, 0, 1)
        partial = b"K\tJ\tN\n1\t1\t2\n"
        complete = partial + b"2\t0\t3\n"

        def simulate(command, **kwargs):
            staged = command[8]
            self.assertNotEqual(staged, output)
            self.assertFalse(output.exists())
            content, status = response
            staged.write_bytes(content)
            return subprocess.CompletedProcess(command, status, "ok", "failed")

        with patch("subprocess.run", side_effect=simulate) as native:
            for status, error in ((1, RuntimeError), (0, ValueError)):
                response = partial, status
                with self.assertRaises(error):
                    run(*args)
                self.assertEqual(list(self.work.iterdir()), [])
            response = complete, 0
            run(*args)
            self.assertEqual(output.read_bytes(), complete)
            self.assertIn("reused", run(*args))
            output.write_bytes(partial)
            with self.assertRaisesRegex(ValueError, "Incomplete history"):
                run(*args)
            self.assertEqual(output.read_bytes(), partial)
            self.assertEqual(native.call_count, 3)

    def test_incomplete_hanson_histories_preserve_saved_results(self):
        source = ROOT / "original/hanson_speed"
        for name in (
            "analyze_speed.py",
            "jobs.json",
            "outside_jobs.json",
            "mean_geometry.npz",
            "node_results.json",
        ):
            shutil.copyfile(source / name, self.work / name)
        first = json.loads((self.work / "jobs.json").read_text(encoding="utf-8"))[0]
        history = self.work / "histories" / f"v{first['v']:.3f}_y{first['y']:.3f}.tsv"
        history.parent.mkdir()
        for defect in ("missing", "partial", "wrong columns"):
            with self.subTest(defect=defect):
                if defect == "partial":
                    history.write_text("K\tJ\tN\n1\t0\t1\n", encoding="utf-8")
                elif defect == "wrong columns":
                    history.write_text("N\tJ\tK\n1\t0\t1\n", encoding="utf-8")
                output = self.run_script(self.work / "analyze_speed.py", succeeds=False)
                self.assertIn(history.name, output)
                self.assertEqual(
                    (self.work / "node_results.json").read_bytes(),
                    (source / "node_results.json").read_bytes(),
                )
                self.assertFalse((self.work / "integrated_results.json").exists())

    def test_cook_requires_explicit_cache_but_default_still_works(self):
        script = "analysis/rebuild_full.py"
        cache = self.work / "cache"
        for defect in ("missing", "incomplete"):
            with self.subTest(defect=defect):
                if defect == "incomplete":
                    (cache / "cook").mkdir(parents=True)
                output = self.run_script(script, "cook", "--cache", cache, "--out", self.out, succeeds=False)
                self.assertIn("summary.npz", output)
                self.assertFalse(self.out.exists())
        source = ROOT / "data/full/cook"
        if not source.exists():
            source = ROOT / "original/full_posterior"
        self.assertIn(str(source), self.run_script(script, "cook", "--out", self.out))
        for name in ("geometry.npz", "summary.npz", "quantile_jobs.csv", "spatial_draws.txt"):
            shutil.copyfile(source / name, cache / "cook" / name)
        log = self.run_script(script, "cook", "--cache", cache, "--out", self.work / "explicit")
        self.assertIn(str(cache.resolve() / "cook"), log)
        for name in ("cook_conditional_full.csv", "cook_full_outcomes.csv"):
            self.assertEqual((self.out / name).read_bytes(), (self.work / "explicit" / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
