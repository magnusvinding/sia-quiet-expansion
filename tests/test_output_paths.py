"""Exercise the public entry points against disposable bundled results."""

import hashlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

if __spec__ is not None and __spec__.parent:
    from .native_support import missing_prerequisite
else:
    from native_support import missing_prerequisite

from analysis.paths import figure_directory, output_directory
from analysis.verify import clear_reports, verify

ROOT = Path(__file__).resolve().parents[1]


class OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        cls.project = cls.work / "project"
        cls.project.mkdir()
        for name in ("reproduce.py", "SHA256SUMS"):
            shutil.copyfile(ROOT / name, cls.project / name)
        for name in ("model", "analysis", "original", "data", "reference", "replication_results"):
            shutil.copytree(
                ROOT / name,
                cls.project / name,
                ignore=shutil.ignore_patterns("__pycache__", "outputs", "figures"),
            )
        cls.published = cls.project / "replication_results"

    def run_cli(self, *args, script="reproduce.py", status=2):
        result = subprocess.run(
            [sys.executable, self.project / script, *args],
            cwd=self.work,
            encoding="utf-8",
            capture_output=True,
        )
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return result.stderr

    def snapshot(self):
        return {
            p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest())
            for p in self.published.iterdir()
        }

    def test_invalid_directories_fail_before_creating_reports(self):
        missing = self.work / "missing-results"
        reports = self.work / "unused-reports"
        file = self.project / "reproduce.py"
        for source in (missing, file):
            with self.subTest(path=source):
                error = self.run_cli("--verify-only", "--out", source, "--report-dir", reports)
                self.assertIn("Results directory", error)
                with self.assertRaisesRegex(ValueError, "Results directory"):
                    verify(source, report_dir=reports)
                self.assertFalse(reports.exists())
                self.assertFalse(missing.exists())
        self.assertIn("Expected an output directory", self.run_cli("--out", file))
        alias = self.project / "ANALYSIS"
        if alias.exists() and alias.samefile(self.project / "analysis"):
            with self.assertRaisesRegex(ValueError, "separate output"):
                output_directory(alias / "new")

    def test_published_results_and_nested_destinations_are_protected(self):
        before = self.snapshot()
        for target in (self.published, self.published / "nested"):
            for args in (("--out", target), ("--verify-only", "--report-dir", target)):
                with self.subTest(args=args):
                    self.assertIn("separate output", self.run_cli(*args))
        for script in ("fixed", "spatial", "eight_shapes", "rebuild_full"):
            extra = ["hanson"] if script == "rebuild_full" else []
            with self.subTest(script=script):
                error = self.run_cli(*extra, "--out", self.published, script=f"analysis/{script}.py")
                self.assertIn("separate output", error)
        self.assertEqual(self.snapshot(), before)

    def test_source_directories_are_protected_in_either_checkout(self):
        for name in ("tests", "videos", "scripts"):
            for root in (ROOT, self.project):
                with (
                    self.subTest(root=root, name=name),
                    self.assertRaisesRegex(ValueError, "separate output"),
                ):
                    output_directory(root / name / "nested")
            # An unrelated directory with the same name is a valid destination.
            self.assertEqual(output_directory(self.work / name), (self.work / name).resolve())
        self.assertIn("separate output", self.run_cli("--out", self.project / "tests"))
        self.assertIn(
            "--cache outside",
            self.run_cli("--simulate", "--cache", self.project / "scripts", script="analysis/spatial.py"),
        )

    def test_verification_leaves_bundled_results_untouched_even_when_aborted(self):
        before = self.snapshot()
        self.run_cli("--verify-only", status=0)
        reports = self.work / "reproduced" / "published"
        self.assertTrue((reports / "verification.csv").is_file())
        self.assertEqual(self.snapshot(), before)
        table = self.published / "path_weights.csv"
        saved = table.read_bytes()
        try:
            table.unlink()
            before = self.snapshot()
            error = self.run_cli("--verify-only", "--out", self.published, status=1)
            self.assertIn(table.name, error)
            self.assertEqual(self.snapshot(), before)
            self.assertFalse((reports / "verification.csv").exists())
            self.assertIn("aborted", (reports / "verification_summary.csv").read_text(encoding="utf-8"))
        finally:
            table.write_bytes(saved)

    def test_mixed_prior_preserves_archives_and_linked_outputs(self):
        script = "original/mixed_prior/decision_weights.py"
        ssa = self.project / "original/ssa/results.csv"
        before = ssa.read_bytes()
        error = self.run_cli("--from-moments", "--out", ssa.parent, script=script)
        self.assertIn("separate output", error)
        self.assertEqual(ssa.read_bytes(), before)

        mixed = (self.project / script).parent
        out = mixed / "outputs"
        self.run_cli("--from-moments", script=script, status=0)
        results = out / "results.csv"
        previous = results.read_bytes()
        self.assertEqual(len(previous.splitlines()), 31)
        (out / "batch_moments.npz").hardlink_to(mixed / "batch_moments.npz")
        self.assertIn("linked output", self.run_cli("--batches", "2", "--power", "1", script=script))
        self.assertEqual(results.read_bytes(), previous)
        moments = out / "batch_moments.npz"
        moments.unlink()
        moments.mkdir()
        self.assertIn("regular output file", self.run_cli("--batches", "2", "--power", "1", script=script))
        self.assertEqual(results.read_bytes(), previous)

    def test_linked_svg_is_rejected_before_replay(self):
        out = self.work / "svg-replay"
        figures = out / "figures"
        figures.mkdir(parents=True)
        original = self.work / "existing.svg"
        original.write_bytes(b"existing figure")
        (figures / "skeptical_q_priors.svg").hardlink_to(original)
        self.assertIn("linked output", self.run_cli("--figures", "--out", out))
        self.assertFalse(list(out.glob("*.csv")))
        self.assertEqual(original.read_bytes(), b"existing figure")

    def test_custom_report_directory(self):
        reports = self.work / "checks"
        before = self.snapshot()
        self.run_cli("--verify-only", "--report-dir", reports, status=0)
        self.assertTrue((reports / "verification_summary.csv").is_file())
        self.assertEqual(self.snapshot(), before)

    def test_direct_report_cleanup_rejects_bundled_path(self):
        with self.assertRaises(ValueError):
            clear_reports(self.published)
        self.assertEqual(
            figure_directory(self.published), Path.cwd() / "reproduced" / "published" / "figures"
        )

    def test_linked_files_and_directories_cannot_redirect_output(self):
        destination = self.work / "linked"
        destination.mkdir()
        source = self.published / "path_weights.csv"
        (destination / source.name).hardlink_to(source)
        with self.assertRaisesRegex(ValueError, "linked output"):
            output_directory(destination)
        alias = self.work / "alias"
        try:
            alias.symlink_to(self.published, target_is_directory=True)
            (destination / "figures").symlink_to(self.published, target_is_directory=True)
        except OSError as error:
            missing_prerequisite(f"Cannot create symlinks: {error}")
        self.assertIn("separate output", self.run_cli("--out", alias))
        self.assertIn(
            "separate output", self.run_cli("--verify-only", "--report-dir", destination, "--figures")
        )
