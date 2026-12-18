"""Exercise uncertainty reporting and invalid inputs in isolated working copies."""

import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from analysis import archived, rebuild_full
from analysis.common import ROOT
from original.cook_grid.run_first import FIRST_JOBS, read_first_batch

if __spec__ is not None and __spec__.parent:
    from .native_support import require_compiler
else:
    from native_support import require_compiler


class SimulationInputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def invoke(self, directory, script, *args, status=0):
        run = subprocess.run(
            [sys.executable, script, *args], cwd=directory, capture_output=True, encoding="utf-8"
        )
        self.assertEqual(run.returncode, status, run.stderr)
        self.assertNotIn("Traceback", run.stderr)
        return run.stderr

    def test_cook_exports_errors_for_the_corrected_percentiles(self):
        folder = archived.stage(self.work, "full_posterior")
        reference = pd.read_csv(ROOT / "reference/realized_quantiles.csv")
        corrected = reference[reference["shape"] == "cook"]
        self.assertEqual(len(corrected), 12)
        legacy = folder / "realized_quantiles.csv"
        original = legacy.read_bytes()
        for direct in (True, False):
            with self.subTest(direct=direct):
                if not direct:
                    self.invoke(folder, "correct_quantiles.py", "correct")
                self.invoke(folder, "export_results.py")
                if direct:
                    self.assertEqual(legacy.read_bytes(), original)
                table = pd.read_csv(folder / "Cook-full-SIA-posterior.csv")
                panels = table[table.figure == 3].set_index(["mu0_prior", "series_or_panel"])
                for row in corrected.itertuples():
                    panel = panels.loc[(row.mu0_prior, row.metric + 1)]
                    key = {0.05: "p05", 0.5: "median", 0.95: "p95"}[row.p]
                    self.assertAlmostEqual(panel[key], row.estimate, places=8)
                    expected = np.hypot(row.histogram_SE, row.correction_SE)
                    np.testing.assert_allclose(panel[key + "_MC_SE"], expected, rtol=1e-6, atol=1e-10)

    def test_cook_without_histogram_groups_keeps_corrected_errors_blank(self):
        folder = archived.stage(self.work, "full_posterior")
        (folder / "proxy_groups.npz").rename(self.work / "saved.npz")
        self.invoke(folder, "correct_quantiles.py", "correct")
        self.invoke(folder, "export_results.py")
        table = pd.read_csv(folder / "Cook-full-SIA-posterior.csv")
        panels = table[table.figure == 3]
        corrected = panels.series_or_panel.isin([2, 3])
        errors = panels[["p05_MC_SE", "median_MC_SE", "p95_MC_SE"]]
        self.assertTrue(errors[corrected].isna().all().all())
        self.assertTrue(np.isfinite(errors[~corrected]).all().all())
        self.assertTrue(np.isfinite(panels[["p05", "median", "p95"]]).all().all())

    def test_standalone_olson_histogram_requires_each_stratum(self):
        folder = archived.stage(self.work, "olson_grid")
        path = folder / "results/fixed_count_histories.csv"
        rows = pd.read_csv(path)
        rows[rows.potential_N != 2].to_csv(path, index=False)
        previous = path.read_bytes()
        error = self.invoke(folder, "summarize.py", "--from-histograms", status=1)
        self.assertIn("Olson stratum N=2: expected 240000 histories, found 0", error)
        self.assertEqual(path.read_bytes(), previous)

    def test_cook_rejects_missing_first_origin_bin_before_export(self):
        folder = archived.stage(self.work, "cook_grid", unpack=True)
        for i, batch in FIRST_JOBS:
            path = folder / f"runs/first_{i:02d}_{batch}.csv"
            data = read_first_batch(path)
            if i == 13:
                # Remove the same bin from all four batches. There is no
                # remaining row for that bin to trigger a per-row check.
                data[~((data.time_bin == 8) & (data.radius_bin == 7))].to_csv(path, index=False)
        weights = folder / "results/weights_and_territory.csv"
        before = b"previous results"
        weights.write_bytes(before)
        error = self.invoke(folder, "analyze.py", status=1)
        self.assertIn("first_13_0.csv", error)
        self.assertIn("time bin 8, radius bin 7, found 0", error)
        self.assertEqual(weights.read_bytes(), before)

    def test_cook_validates_counts_and_masses_in_each_batch(self):
        folder = archived.stage(self.work, "cook_grid", unpack=True)
        path = folder / "runs/first_13_0.csv"
        data = read_first_batch(path)
        for column, message in (("count", "expected 200 samples"), ("stratum_mass", "stratum mass")):
            with self.subTest(column=column):
                changed = data.copy()
                changed.loc[0, column] *= 2
                changed.to_csv(path, index=False)
                with self.assertRaisesRegex(ValueError, message):
                    read_first_batch(path)

    def test_declining_density_is_applied_before_binning(self):
        from original.mixed_prior import decision_weights as mixed

        # A low mu gives unit count weight under both abundance priors. Only
        # one of the two draws in each occupied q bin contributes to outside.
        data = np.zeros((4, 11), dtype="<f8")
        data[:, 0] = 0.01
        data[:, 3] = 1
        data[:, 4] = [1, 0, 0, 1]
        data[:, 9] = [0.25, 0.75, 0.05, 0.1]  # 1 - q
        with patch.object(mixed.subprocess, "run") as sampler:
            sampler.return_value.stdout = data.tobytes()
            uniform = mixed.simulate_batch(self.work, "hanson", 0, 2)
            declining = mixed.simulate_batch(self.work, "hanson", 0, 2, declining=True)
        for i in range(2):
            np.testing.assert_allclose(uniform[i, :2], [[0.5, 0.5, 0], [0.25, 0.25, 0]])
            np.testing.assert_allclose(declining[i, :2], [[0.5, 0.075, 0], [0.125, 0.05, 0]])

    def test_declining_and_original_moments_cannot_be_interchanged(self):
        folder = ROOT / "original/mixed_prior"
        args = (self.work, folder / "decision_weights.py", "--out", self.work)
        self.invoke(*args, "--declining", "--from-moments", folder / "batch_moments.npz", status=2)
        self.invoke(*args, "--from-moments", folder / "declining_moments.npz", status=2)
        self.assertFalse(list(self.work.glob("*.csv")))

    @unittest.skipUnless(os.name == "posix", "requires POSIX file modes")
    def test_mixed_prior_preserves_output_modes(self):
        from original.mixed_prior import decision_weights as mixed

        with np.load(ROOT / "original/mixed_prior/batch_moments.npz") as saved:
            moments = {name: saved[name][:2] for name in saved.files}
        csv_path = self.work / "results.csv"
        archive = self.work / "batch_moments.npz"
        for path, mode in ((csv_path, 0o600), (archive, 0o640)):
            path.touch()
            path.chmod(mode)
        mixed.report(moments, self.work, save_moments=True)
        self.assertEqual(csv_path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(archive.stat().st_mode & 0o777, 0o640)
        mixed.report(moments, self.work)
        self.assertEqual(csv_path.stat().st_mode & 0o777, 0o600)

    def test_mixed_prior_respects_read_only_outputs(self):
        from original.mixed_prior import decision_weights as mixed

        stage = self.work / "stage"
        stage.mkdir()
        names = ("results.csv", "batch_moments.npz")
        for name in names:
            target = self.work / name
            with self.subTest(target=name):
                for output in names:
                    (self.work / output).write_bytes(b"previous")
                    (stage / output).write_bytes(b"new")
                target.chmod(0o444)
                try:
                    if os.access(target, os.W_OK):
                        self.skipTest("current user can write a read-only file")
                    with self.assertRaises(PermissionError):
                        mixed.publish(stage, self.work, *names)
                    for output in names:
                        self.assertEqual((self.work / output).read_bytes(), b"previous")
                finally:
                    target.chmod(0o644)

    def test_mixed_prior_failed_publication_preserves_both_files(self):
        from original.mixed_prior import decision_weights as mixed

        with np.load(ROOT / "original/mixed_prior/batch_moments.npz") as saved:
            moments = {name: saved[name][:2] for name in saved.files}
        csv_path = self.work / "results.csv"
        archive = self.work / "batch_moments.npz"
        csv_path.write_bytes(b"previous CSV")
        archive.write_bytes(b"previous archive")
        with (
            patch.object(mixed.np, "savez_compressed", side_effect=OSError("archive write failed")),
            self.assertRaisesRegex(OSError, "archive write failed"),
        ):
            mixed.report(moments, self.work, save_moments=True)
        self.assertEqual(csv_path.read_bytes(), b"previous CSV")
        self.assertEqual(archive.read_bytes(), b"previous archive")

        replace = Path.replace

        def fail_csv(source, target):
            if target == csv_path:
                raise PermissionError("CSV replacement failed")
            return replace(source, target)

        for existing in (True, False):
            if not existing:
                archive.unlink()
            with (
                self.subTest(existing=existing),
                patch.object(Path, "replace", fail_csv),
                self.assertRaisesRegex(PermissionError, "CSV replacement failed"),
            ):
                mixed.report(moments, self.work, save_moments=True)
            self.assertEqual(csv_path.read_bytes(), b"previous CSV")
            self.assertEqual(archive.exists(), existing)
            if existing:
                self.assertEqual(archive.read_bytes(), b"previous archive")

    def test_mixed_prior_requires_two_finite_batches_per_shape(self):
        folder = ROOT / "original/mixed_prior"
        with np.load(folder / "batch_moments.npz") as saved:
            good = {name: arr[:2] for name, arr in saved.items()}
        sample = self.work / "sample.npz"
        args = (self.work, folder / "decision_weights.py", "--from-moments", sample, "--out", self.work)
        np.savez(sample, **good)
        self.invoke(*args)
        results = self.work / "results.csv"
        before = results.read_bytes()
        errors = pd.read_csv(results).filter(regex="_mc_se$")
        self.assertEqual(errors.shape, (30, 6))
        self.assertTrue(np.isfinite(errors).all().all())
        for bad, message in (
            (good["cook"][:1], "at least two batches"),
            (good["cook"][:, :, :2], "dimensions"),
            (np.full_like(good["cook"], np.nan), "finite"),
        ):
            with self.subTest(message=message):
                np.savez(sample, **dict(good, cook=bad))
                error = self.invoke(*args, status=2)
                self.assertIn("cook:", error)
                self.assertIn(message, error)
                self.assertEqual(results.read_bytes(), before)

    def test_retained_run_retires_stale_histogram_groups(self):
        require_compiler()
        cache = self.work / "cache"
        work = cache / "work"
        self.invoke(
            self.work,
            ROOT / "analysis/rebuild_full.py",
            "hanson",
            "--simulate",
            "--cache",
            cache,
            "--work",
            work,
            "--batches",
            "8",
            "--power",
            "11",
            "--direct-batches",
            "2",
            "--direct-power",
            "2",
            "--workers",
            "2",
        )
        groups = work / "proxy_groups.npz"
        saved = groups.read_bytes()
        self.invoke(work, "run_posterior.py", "--batches", "9", "--power", "11", "--workers", "2")
        self.invoke(work, "summarize.py")
        with np.load(work / "summary.npz") as summary:
            self.assertEqual(len(summary["mom"]), 9)
        self.assertFalse(groups.exists())
        self.assertEqual((work / "intermediates/previous_proxy_groups.npz").read_bytes(), saved)
        rebuild_full.check_cache(cache / "hanson", "hanson")

    def test_overlapping_work_and_shape_cache_fail_before_sampling(self):
        cache = self.work / "cache"
        shape = cache / "hanson"
        for work in (shape, shape / "work", cache, self.work / "other" / ".." / "cache" / "hanson" / "work"):
            argv = ["rebuild_full.py", "hanson", "--simulate", "--cache", str(cache), "--work", str(work)]
            with (
                self.subTest(work=work),
                patch.object(sys, "argv", argv),
                patch.object(rebuild_full, "simulate") as simulate,
                patch.object(rebuild_full, "publish_cache") as publish,
                redirect_stderr(StringIO()) as error,
                self.assertRaises(SystemExit) as failure,
            ):
                rebuild_full.main()
            self.assertEqual(failure.exception.code, 2)
            self.assertIn("--work directory separate", error.getvalue())
            simulate.assert_not_called()
            publish.assert_not_called()
            self.assertFalse(cache.exists())
