"""Destructive test cases use temporary files only."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from analysis import archived, common, fixed, hanson_rate, rebuild_full
from analysis.compare_results import compare_results
from analysis.result_tables import read_table
from model import geometry, shapes
from original.full_posterior import history_inputs, summarize
from original.hanson_production.history_files import sample_history

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "replication_results"


class DataIntegrityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def test_unknown_selectors_cannot_silently_change_the_model(self):
        for integral in (common.prior_density, common.prior_tail):
            self.assertAlmostEqual(integral(9.0, "Log-uniform"), 1 / 11)
            with self.subTest(integral=integral), self.assertRaisesRegex(ValueError, "log_uniform"):
                integral(9.0, "log_uniform")
        with self.assertRaisesRegex(ValueError, "log_uniform"):
            common.exact_evidence("log_uniform")
        with self.assertRaisesRegex(ValueError, "cook4"):
            fixed.likelihood("cook4")
        with self.assertRaisesRegex(ValueError, "Olson"):
            fixed.outside_q_integrals("Olson", np.array([0.0]))
        with self.assertRaisesRegex(ValueError, "typo"):
            shapes.raw(6.0, shapes.Shape("bad", "bad", "typo", 5))

    def test_staged_copy_is_writable_even_if_source_is_read_only(self):
        source = self.work / "source"
        nested = source / "model" / "inputs"
        nested.mkdir(parents=True)
        record = nested / "table.csv"
        record.write_bytes(b"original")
        try:
            record.chmod(0o444)
            nested.chmod(0o555)
            nested.parent.chmod(0o555)
            with patch.object(archived, "ORIGINAL", source):
                staged = archived.stage(self.work, "model")
            for path in (staged, staged / "inputs", staged / "inputs/table.csv"):
                self.assertTrue(path.stat().st_mode & 0o200, path)
            (staged / "inputs/table.csv").write_bytes(b"fresh")
            self.assertEqual(record.read_bytes(), b"original")
            self.assertFalse(record.stat().st_mode & 0o200)
        finally:
            nested.parent.chmod(0o755)
            nested.chmod(0o755)
            record.chmod(0o644)

    def test_mixed_object_column_is_not_a_text_column(self):
        table = PUBLISHED / "decision_dates.csv"
        sample = pd.read_csv(table)
        sample["shape"] = sample["shape"].astype(object)
        sample.loc[0, "shape"] = 42
        with (
            patch("analysis.result_tables.pd.read_csv", return_value=sample),
            self.assertRaisesRegex(ValueError, "text values in shape"),
        ):
            read_table(table)

    def test_standalone_quantiles_require_both_olson_supplements(self):
        rebuild_full.setup(self.work, "olson")
        for name in rebuild_full.CACHE_FILES:
            shutil.copyfile(rebuild_full.DEFAULT_CACHE / "olson" / name, self.work / name)
        for supplement in ("tail_draws.txt", "broad_draws.txt"):
            with self.subTest(supplement=supplement):
                path = self.work / supplement
                path.touch()
                result = subprocess.run(
                    [sys.executable, "correct_quantiles.py", "correct"],
                    cwd=self.work,
                    capture_output=True,
                    encoding="utf-8",
                )
                path.unlink()
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("Both tail_draws.txt and broad_draws.txt", result.stderr)

    def test_bad_draws_cannot_be_filled_with_zero(self):
        jobs = pd.DataFrame({"id": [1630, 1631], "mu": [2, 0]})
        times = np.array([5.0, 13.79])
        path = self.work / "spatial_draws.txt"
        valid = "1630 6381 1 6.39594 0.02\n"
        for record in (
            "1630 6381 1",
            "1630 6381 1 nan 0.02",
            "1630 6381 2 6 0",
            "1630 0 1 0 1",
            "1630 -1 0 0 0",
            "1630 1.5 0 6 0",
            "1630 1 1 4.9 1",
            "1630 1 0 14 1",
            "1630 0 0 6 1",
            "1630 1 1 6 -1",
            "1631 1 1 6 1",
            "1630 1 1 6 1 2",
            valid * 2,
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                path.write_text(record, encoding="utf-8")
                history_inputs.read_draws(path, jobs, times, partial=True)
        path.write_text(valid, encoding="utf-8")
        self.assertEqual(len(history_inputs.read_draws(path, jobs, times)), 1)
        jobs.loc[1, "mu"] = 1
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            history_inputs.read_draws(path, jobs, times)

    def test_existing_draws_keep_their_job_schedule(self):
        jobs = pd.DataFrame({"id": [0], "seed": [42]})
        history_inputs.write_jobs(self.work, jobs)
        path = self.work / "quantile_jobs.csv"
        original = path.read_bytes()
        (self.work / "spatial_draws.txt").write_text("0 1 1 6 0\n", encoding="utf-8")
        history_inputs.write_jobs(self.work, jobs)
        with self.assertRaisesRegex(ValueError, "original job schedule"):
            history_inputs.write_jobs(self.work, jobs.assign(seed=43))
        self.assertEqual(path.read_bytes(), original)

    def test_unterminated_record_names_the_affected_draw_file(self):
        source = ROOT / "data/full/olson"
        rebuild_full.setup(self.work, "olson")
        for name in ("geometry.npz", "summary.npz", "quantile_jobs.csv"):
            shutil.copyfile(source / name, self.work / name)
        for command, name in (
            ("simulate", "spatial_draws.txt"),
            ("supplement", "tail_draws.txt"),
            ("broad", "broad_draws.txt"),
        ):
            with self.subTest(name=name):
                with (source / name).open("rb") as stream:
                    fragment = stream.readline().rstrip(b"\r\n")
                (self.work / name).write_bytes(fragment)
                run = subprocess.run(
                    [sys.executable, "correct_quantiles.py", command, "--limit", "0"],
                    cwd=self.work,
                    capture_output=True,
                    encoding="utf-8",
                )
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertIn(f"Unterminated last record in {name}", run.stderr)
                self.assertEqual((self.work / name).read_bytes(), fragment)

    def test_damaged_and_mislabeled_cache_rejected_by_replay(self):
        cache = self.work / "hanson"
        cache.mkdir()
        target = self.work / "tables"
        for shape, error in (("olson", "requested emergence model"), ("hanson", "five finite fields")):
            for name in rebuild_full.CACHE_FILES:
                shutil.copyfile(ROOT / "data/full" / shape / name, cache / name)
            if shape == "hanson":
                f = cache / "spatial_draws.txt"
                _, *rest = f.read_text(encoding="utf-8").splitlines()
                f.write_text("\n".join(["1630 6381 1", *rest]), encoding="utf-8")
            with self.subTest(shape=shape):
                result = subprocess.run(
                    [
                        sys.executable,
                        ROOT / "analysis/rebuild_full.py",
                        "hanson",
                        "--cache",
                        self.work,
                        "--out",
                        target,
                    ],
                    cwd=self.work,
                    capture_output=True,
                    encoding="utf-8",
                    env=dict(os.environ, PYTHONOPTIMIZE="1"),
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse(target.exists())

    def test_unbalanced_proposals_and_wrong_targets(self):
        source = ROOT / "data/full/hanson"
        shutil.copyfile(source / "summary.npz", self.work / "summary.npz")
        with np.load(source / "geometry.npz") as g, patch.dict(sys.modules, rates=hanson_rate):
            jobs = history_inputs.read_jobs(source, g)
            for changed in (jobs[jobs.rep != 0], jobs.iloc[:-1], jobs.assign(target=1)):
                with self.assertRaises(ValueError):
                    changed.to_csv(self.work / "quantile_jobs.csv", index=False)
                    history_inputs.read_jobs(self.work, g)

    def test_cook_shell_validates_each_batch_before_pooling(self):
        import io
        import zipfile

        from original.grid_batches import read_cook_shell

        with zipfile.ZipFile(ROOT / "original/cook_grid/histories.zip") as archive:
            rows = archive.read("runs/shell_1.csv").decode("utf-8").splitlines(keepends=True)
        self.assertEqual(read_cook_shell(rows, 1)[:, 0].max(), 208)
        for changed in (rows[:-1], [*rows, rows[-1]], [rows[0], rows[1].replace(",1\n", ",0\n"), *rows[2:]]):
            with self.assertRaisesRegex(ValueError, "Cook shell"):
                read_cook_shell(io.StringIO("".join(changed)), 1)

    def test_manifest_and_publication_failure(self):
        source = ROOT / "data/full/hanson"
        for name in rebuild_full.CACHE_FILES:
            shutil.copyfile(source / name, self.work / name)
        files = {name: rebuild_full.checksum(self.work / name) for name in rebuild_full.CACHE_FILES}
        manifest = dict(
            format=1, shape="hanson", sha256=files, batch_seeds=[{}] * 32, direct_batches=32, direct_power=4
        )
        metadata = self.work / rebuild_full.MANIFEST
        for invalid in (
            [],
            {},
            {**manifest, "batch_seeds": None},
            {**manifest, "direct_batches": True},
            {key: value for key, value in manifest.items() if key != "sha256"},
        ):
            metadata.write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaises(ValueError):
                rebuild_full.check_cache(self.work, "hanson")
        metadata.write_text(json.dumps(dict(manifest, direct_power=1000)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "power"):
            rebuild_full.check_cache(self.work, "hanson")
        metadata.write_text(json.dumps(manifest), encoding="utf-8")
        rebuild_full.check_cache(self.work, "hanson")
        (self.work / "spatial_draws.txt").write_text("1630 6381 1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest"):
            rebuild_full.check_cache(self.work, "hanson")
        cache = self.work / "fresh/hanson"
        with patch("numpy.savez_compressed", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                rebuild_full.publish_cache(self.work, cache, Namespace(shape="hanson"))
        self.assertFalse(cache.exists())

    def test_source_checksums_track_staged_rates_by_repository_path(self):
        for shape, origin in (
            ("hanson", "analysis/hanson_rate.py"),
            ("olson", "original/olson_grid/rates.py"),
            ("cook", "original/full_posterior/rates.py"),
        ):
            with self.subTest(shape=shape):
                rebuild_full.setup(self.work, shape)
                hashes = rebuild_full.source_checksums(self.work, shape)
                self.assertEqual(hashes[origin], rebuild_full.checksum(ROOT / origin))
                self.assertIn("model/grid.hpp", hashes)
                self.assertIn("original/full_posterior/full_history.cpp", hashes)
                self.assertNotIn("rates.py", hashes)
                (self.work / "rates.py").write_bytes(b"# changed staged copy\n")
                changed = rebuild_full.source_checksums(self.work, shape)
                self.assertEqual([key for key in hashes if hashes[key] != changed[key]], [origin])

    def test_checksums_normalize_only_text_line_endings(self):
        for suffix in ("py", "cpp", "hpp", "csv", "txt", "npz"):
            path = self.work / f"sample.{suffix}"
            path.write_bytes(b"a\nb\n")
            digest = rebuild_full.checksum(path)
            path.write_bytes(b"a\r\nb\r\n")
            with self.subTest(suffix=suffix):
                self.assertEqual(rebuild_full.checksum(path) == digest, suffix != "npz")

    def test_failed_cache_rename_leaves_separate_tables_untouched(self):
        cache = self.work / "cache/hanson"
        out = self.work / "results"
        out.mkdir()
        table = out / "hanson_full_outcomes.csv"
        table.write_bytes(b"previous")
        args = Namespace(shape="hanson", direct_batches=2, direct_power=1, out=out)
        rebuild_full.setup(self.work, args.shape)
        (self.work / "draws").mkdir()
        (self.work / "proposal_seeds.json").write_bytes(b"[]")
        np.savez(self.work / "geometry.npz", t=np.array([1.0]))
        np.savez(self.work / "proxy_groups.npz", groups=np.arange(8))
        np.savez(self.work / "summary.npz", mom=np.zeros(8), group_hist=np.ones(8))
        schedule = {"batches": [{"seeds": {}}] * 8, "power": 8, "inputs": {"geometry.npz": "wrong"}}
        plan = self.work / "draws/schedule.json"
        plan.write_text(json.dumps(schedule), encoding="utf-8")
        pd.DataFrame({"rep": [0, 1] * 24}).to_csv(self.work / "quantile_jobs.csv", index=False)
        (self.work / "spatial_draws.txt").write_bytes(b"")

        def write_table(work, shape, target):
            (target / table.name).write_bytes(b"fresh")

        with patch.object(rebuild_full, "export", side_effect=write_table):
            with self.assertRaisesRegex(ValueError, "sampled geometry"):
                rebuild_full.publish_cache(self.work, cache, args)
            self.assertFalse(cache.exists())
            self.assertEqual(table.read_bytes(), b"previous")
            schedule["inputs"]["geometry.npz"] = rebuild_full.checksum(self.work / "geometry.npz")
            plan.write_text(json.dumps(schedule), encoding="utf-8")
            with (
                patch.object(Path, "rename", side_effect=OSError("rename failed")),
                self.assertRaisesRegex(OSError, "rename failed"),
            ):
                rebuild_full.publish_cache(self.work, cache, args)
            self.assertEqual(table.read_bytes(), b"previous")
            self.assertFalse(cache.exists())
            rebuild_full.publish_cache(self.work, cache, args)
        self.assertEqual(table.read_bytes(), b"fresh")
        self.assertEqual((cache / table.name).read_bytes(), table.read_bytes())
        for name in ("geometry.npz", "proxy_groups.npz"):
            self.assertEqual((self.work / name).read_bytes(), (cache / name).read_bytes())
        with np.load(cache / "summary.npz") as summary:
            self.assertEqual(summary.files, ["mom"])
            np.testing.assert_array_equal(summary["mom"], np.zeros(8))
        manifest = json.loads((cache / rebuild_full.MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(manifest["source_sha256"], rebuild_full.source_checksums(self.work, args.shape))

    def test_explicit_work_does_not_require_a_system_temp_directory(self):
        work = self.work / "retained"
        argv = ["rebuild_full.py", "hanson", "--work", str(work), "--out", str(self.work / "out")]
        with (
            patch.object(sys, "argv", argv),
            patch.object(rebuild_full.tempfile, "TemporaryDirectory", side_effect=AssertionError),
            patch.object(rebuild_full, "replay") as replay,
            patch.object(rebuild_full, "export") as export,
        ):
            rebuild_full.main()
        self.assertTrue(work.is_dir())
        replay.assert_called_once_with(work.resolve(), "hanson", ROOT / "data/full/hanson")
        export.assert_called_once_with(work.resolve(), "hanson", (self.work / "out").resolve())

    def test_changed_raw_batch_and_settings_invalidate_summary(self):
        path = self.work / "batch-000.bin"
        with patch.object(summarize, "batch", side_effect=[(1, 2), (3, 4), (5, 6)]) as calculate:
            self.assertEqual(summarize.load_batch(path, "old:data", self.work), (1, 2))
            self.assertEqual(summarize.load_batch(path, "old:data", self.work), (1, 2))
            self.assertEqual(summarize.load_batch(path, "new:data", self.work), (3, 4))
            self.assertEqual(summarize.load_batch(path, "new:settings", self.work), (5, 6))
            self.assertEqual(calculate.call_count, 3)

    def test_missing_columns_and_bad_numeric_keys(self):
        path = self.work / "front_distance_example.csv"
        with (PUBLISHED / path.name).open(encoding="utf-8") as stream:
            header, *rows = csv.reader(stream)
        with path.open("w", newline="", encoding="utf-8") as stream:
            write = csv.writer(stream)
            write.writerows(row[:-1] for row in [header, *rows])
        with self.assertRaisesRegex(ValueError, "column names"):
            read_table(path)
        rows[0][header.index("age_Gyr")] = "invalid"
        with path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows([header, *rows])
        with self.assertRaisesRegex(ValueError, "age_Gyr"):
            read_table(path)

    def test_prescribed_intervals_require_exact_endpoints(self):
        for name, column in (
            ("quiet_prior_bins", "q_upper"),
            ("hanson_small_q_checks", "q_min"),
            ("hanson_small_q_checks", "q_max"),
            ("cook_p1_joint", "q_hi"),
            ("cook_fixed_p1", "modal_q_high"),
            ("fixed_q_intrinsic_joint", "intrinsic_upper"),
            ("hanson_q_speed_joint", "v_upper"),
        ):
            with self.subTest(table=name):
                path = self.work / f"{name}.csv"
                with (PUBLISHED / path.name).open(encoding="utf-8") as stream:
                    header, *rows = csv.reader(stream)
                index = header.index(column)
                row = next(r for r in rows if float(r[index]) > 0)
                row[index] = str(np.nextafter(float(row[index]), np.inf))
                with path.open("w", newline="", encoding="utf-8") as stream:
                    csv.writer(stream).writerows([header, *rows])
                with self.assertRaisesRegex(ValueError, f"invalid bin.*{column}"):
                    read_table(path)

    def test_olson_strata_require_all_scheduled_histories(self):
        folder = Path("original/olson_grid/results")
        staged = shutil.copytree(ROOT / folder, self.work / folder)
        path = staged / "fixed_count_histories.csv"
        data = pd.read_csv(path)
        for n in (2, 70, 207):
            with (
                self.subTest(n=n),
                patch.object(fixed, "ROOT", self.work),
                patch.object(fixed, "MAIN", ("olson",)),
            ):
                data[data.potential_N != n].to_csv(path, index=False)
                with self.assertRaisesRegex(ValueError, f"Olson stratum N={n}:"):
                    fixed.summarize(self.work / "out")
                self.assertFalse((self.work / "out").exists())
        data.loc[0, "histories"] -= 1
        data.to_csv(path, index=False)
        with patch.object(fixed, "ROOT", self.work), self.assertRaisesRegex(ValueError, "found 239999"):
            fixed.olson_kernel()

    def test_olson_histories_match_diagnostics_by_mu(self):
        folder = Path("original/olson_grid/results")
        staged = shutil.copytree(ROOT / folder, self.work / folder)
        diagnostics = staged / "launch_diagnostics.csv"
        header, *rows = diagnostics.read_text(encoding="utf-8").splitlines()
        histories = staged / "launch_histories.csv"
        original = histories.read_text(encoding="utf-8")
        nodes = np.array([3.0, 3.25, 4.0])
        expected = fixed.olson_kernel()(nodes)
        with patch.object(fixed, "ROOT", self.work):
            diagnostics.write_text("\n".join([header, *reversed(rows)]) + "\n", encoding="utf-8")
            np.testing.assert_array_equal(fixed.olson_kernel()(nodes), expected)
            histories.write_text(original.replace("\n1000.0,", "\n2000.0,"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Olson.*mu grids differ.*1000"):
                fixed.olson_kernel()
            histories.write_text(original, encoding="utf-8")
            diagnostics.write_text("\n".join([header, *rows, rows[0]]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate Olson diagnostic mu"):
                fixed.olson_kernel()

    def test_olson_detects_swapped_groups_with_equal_counts(self):
        folder = Path("original/olson_grid/results")
        staged = shutil.copytree(ROOT / folder, self.work / folder)
        path = staged / "launch_diagnostics.csv"
        with path.open(encoding="utf-8") as stream:
            header, *rows = csv.reader(stream)
        self.assertEqual(rows[1][header.index("histories")], rows[2][header.index("histories")])
        mu = header.index("mu")
        rows[1][mu], rows[2][mu] = rows[2][mu], rows[1][mu]
        with path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows([header, *rows])
        with (
            patch.object(fixed, "ROOT", self.work),
            self.assertRaisesRegex(ValueError, "Olson simulated_mean_K"),
        ):
            fixed.olson_kernel()

    def test_comparison_requires_independent_results(self):
        with self.assertRaisesRegex(ValueError, "itself"):
            compare_results(PUBLISHED)
        # A wheel can be run from another checkout, where samefile() alone
        # cannot distinguish bundled results from a genuine regeneration.
        (self.work / "analysis").mkdir()
        (self.work / "analysis/scientific_outputs.txt").touch()
        other = self.work / "replication_results"
        (other / "nested").mkdir(parents=True)
        for directory in (other, other / "nested"):
            with self.subTest(directory=directory), self.assertRaisesRegex(ValueError, "bundled results"):
                compare_results(directory)
        missing = self.work / "missing"
        run = subprocess.run(
            [sys.executable, ROOT / "analysis/compare_results.py", missing],
            capture_output=True,
            encoding="utf-8",
        )
        self.assertEqual(run.returncode, 2)
        self.assertIn(str(missing), run.stderr)
        self.assertNotIn(".csv", run.stderr)
        self.assertNotIn("Traceback", run.stderr)

    def test_backup_cannot_enter_staged_archive(self):
        source = self.work / "original/cook_grid"
        (source / "runs").mkdir(parents=True)
        shutil.copyfile(ROOT / "original/grid_batches.py", source.parent / "grid_batches.py")
        (source / "runs/first_13_0_backup.csv").write_text("old", encoding="utf-8")
        with zipfile.ZipFile(source / "histories.zip", "w") as archive:
            archive.writestr("runs/first_13_0.csv", "new")
        digest = hashlib.sha256((source / "histories.zip").read_bytes()).hexdigest()
        (self.work / "SHA256SUMS").write_text(
            f"{digest}  original/cook_grid/histories.zip\n", encoding="utf-8"
        )
        with patch.object(archived, "ORIGINAL", source.parent), patch.object(common, "ROOT", self.work):
            staged = archived.stage(self.work, "cook_grid", unpack=True)
        self.assertEqual([p.name for p in (staged / "runs").iterdir()], ["first_13_0.csv"])

    def test_cook_history_hash_is_checked_before_reading_or_extracting(self):
        original = self.work / "original"
        original.mkdir()
        shutil.copyfile(ROOT / "original/grid_batches.py", original / "grid_batches.py")
        for name in ("cook_grid", "cook_speed"):
            source = original / name
            source.mkdir()
            # A different valid ZIP would pass the archive's own CRC checks.
            with zipfile.ZipFile(source / "histories.zip", "w") as archive:
                archive.writestr("runs/unexpected.csv", "replaced")
            with (
                self.subTest(name=name),
                patch.object(archived, "ORIGINAL", original),
                self.assertRaisesRegex(ValueError, f"{name}/histories.zip.*SHA256SUMS"),
            ):
                archived.stage(self.work, name, unpack=True)
            self.assertFalse((self.work / name / "runs").exists())
        with patch.object(fixed, "ROOT", self.work), self.assertRaisesRegex(ValueError, "SHA256SUMS"):
            fixed.outside_q_integrals("cook", np.array([0.0]))

    def test_interrupted_hanson_jobs_resume_only_complete_histories(self):
        path = self.work / "history.tsv"
        valid = "K\tJ\tN\n2\t1\t2\n0\t0\t0\n"
        for previous in ("", "K\tJ\tN\n2\t1\t2\n", valid.replace("2\t1", "2\t8")):
            path.write_text(previous, encoding="utf-8")
            with self.subTest(previous=previous):

                def fail(cmd, **kwargs):
                    staged = Path(cmd[-1])
                    self.assertNotEqual(staged, path)
                    staged.touch()
                    raise subprocess.CalledProcessError(1, cmd)

                with (
                    patch("subprocess.run", side_effect=fail),
                    self.assertRaises(subprocess.CalledProcessError),
                ):
                    sample_history(path, 2, ["sampler", "cdf", "1", ".5", "1", "2", "7", "1", path])
                self.assertEqual(path.read_text(encoding="utf-8"), previous)
                with patch(
                    "subprocess.run",
                    side_effect=lambda cmd, **kw: cmd[-1].write_text(valid, encoding="utf-8"),
                ) as run:
                    sample_history(path, 2, ["sampler", "cdf", "1", ".5", "1", "2", "7", "1", path])
                    sample_history(path, 2, ["sampler", "cdf", "1", ".5", "1", "2", "7", "1", path])
                    run.assert_called_once()
                self.assertEqual(path.read_text(encoding="utf-8"), valid)

    def test_mixed_prior_geometry_agrees_on_shared_domain(self):
        # The archival grid extends two decades further in log10(mu*v**3).
        from original.mixed_prior.model import geometry as mixed_geometry
        from original.mixed_prior.model import shapes as mixed_shapes

        times = np.linspace(0, 13.79, 151)
        self.assertEqual(mixed_shapes.BY_KEY.keys(), shapes.BY_KEY.keys())
        for key in shapes.BY_KEY:
            np.testing.assert_array_equal(
                shapes.raw(times, shapes.BY_KEY[key]), mixed_shapes.raw(times, mixed_shapes.BY_KEY[key])
            )
        main, mixed = self.work / "main", self.work / "mixed"
        geometry.prepare(shapes.BY_KEY["hanson"], main)
        mixed_geometry.prepare(mixed_shapes.BY_KEY["hanson"], mixed)
        with np.load(main / "geometry.npz") as a, np.load(mixed / "geometry.npz") as b:
            self.assertEqual((a["logz"][-1], b["logz"][-1]), (10, 12))
            for key in a.files:
                expected = b[key][: len(a[key])] if a[key].ndim else b[key]
                np.testing.assert_allclose(a[key], expected, rtol=2e-13, atol=1e-14)
        self.assertEqual((main / "inverse.bin").read_bytes(), (mixed / "inverse.bin").read_bytes())


if __name__ == "__main__":
    unittest.main()
