"""Safeguards for regenerating the decision-date histories."""

import io
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

if __spec__ is not None and __spec__.parent:
    from .native_support import compile_driver
else:
    from native_support import compile_driver

from original.decision_dates import run_simulations as runner

SOURCE = Path(__file__).resolve().parents[1] / "original" / "decision_dates"


class DecisionDateTests(unittest.TestCase):
    def test_schedule_matches_every_archived_batch(self):
        jobs = [
            tuple(map(int, row.split()))
            for row in (SOURCE / "inputs/jobs.csv").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(jobs), 55)
        self.assertEqual([n for n, _ in jobs], sorted({n for n, _ in jobs}))
        for speed, cap in runner.SPEEDS:
            for seed, scale in runner.SEEDS:
                with self.subTest(speed=speed, seed=seed):
                    expected = {n: max(2, math.ceil(count * scale / 12)) for n, count in jobs if n <= cap}
                    data = pd.read_csv(SOURCE / "histories" / f"{speed}-{seed}.csv")
                    totals = data.groupby(["n", "batch", "scenario"]).histories.sum()
                    index = pd.MultiIndex.from_product([list(expected), range(12), range(15)])
                    self.assertTrue(totals.index.equals(index))
                    self.assertTrue((totals == totals.index.get_level_values("n").map(expected)).all())

    def test_truncated_schedule_fails_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "ROOT", Path(tmp)):
            jobs = Path(tmp) / "inputs/jobs.csv"
            jobs.parent.mkdir()
            schedule = (SOURCE / "inputs/jobs.csv").read_text(encoding="utf-8").rstrip()
            for cut in (schedule.rsplit("\n", 1)[0], schedule[:-1]):
                with (
                    self.subTest(last_job=cut.splitlines()[-1]),
                    patch.object(runner.subprocess, "run") as launch,
                ):
                    jobs.write_text(cut, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "55 decision-date jobs"):
                        runner.main()
                    launch.assert_not_called()

    def test_wrong_count_in_complete_histogram_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "0.9-927731.csv"
            data = pd.read_csv(SOURCE / "histories" / path.name)
            data.loc[0, "histories"] += 1
            data.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Incomplete decision-date counts"):
                runner.read_histogram(path, runner.read_schedule(SOURCE))

    def test_calculation_preserves_independent_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "decision_dates"
            shutil.copytree(
                SOURCE,
                work,
                ignore=shutil.ignore_patterns(
                    "outputs", "__pycache__", "outside_histograms", "outside_histograms.exe", "radii.bin"
                ),
            )
            reference = work / "quiet-expansion-by-date.csv"
            reference.write_bytes(b"untouched reference")
            subprocess.run([sys.executable, "calculate.py"], cwd=work, check=True, stdout=subprocess.PIPE)
            self.assertEqual(reference.read_bytes(), b"untouched reference")
            actual = pd.read_csv(work / "outputs" / reference.name)
            expected = pd.read_csv(SOURCE / reference.name)
            pd.testing.assert_frame_equal(actual, expected, rtol=1e-10, atol=1e-12)

    def test_stale_binary_cannot_replace_histories(self):
        def simulate(args, **kwargs):
            name = "outside_histograms.exe" if os.name == "nt" else "outside_histograms"
            self.assertEqual(Path(args[0]), runner.ROOT / name)
            target = Path(args[3])
            # All other files are complete. One bad file must invalidate the set.
            if target.name == "uniform-29450291.csv":
                target.write_text("n,batch,scenario,k,histories\n" + row, encoding="utf-8")
            else:
                shutil.copyfile(SOURCE / "histories" / target.name, target)

        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "ROOT", Path(tmp)):
            shutil.copytree(SOURCE / "inputs", Path(tmp) / "inputs")
            folder = Path(tmp) / "histories"
            folder.mkdir()
            saved = folder / "0.9-927731.csv"
            saved.write_bytes(b"existing history")
            for row in ("", "2,0,0,2,1\n"):
                with (
                    self.subTest(row=row),
                    patch.object(runner.subprocess, "run", simulate),
                    redirect_stdout(io.StringIO()),
                ):
                    with self.assertRaisesRegex(ValueError, "uniform-29450291"):
                        runner.main()
                    self.assertEqual(list(folder.iterdir()), [saved])
                    self.assertEqual(saved.read_bytes(), b"existing history")

    def test_invalid_schedule_fails_before_output_is_opened(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            exe = compile_driver(SOURCE / "outside_histograms.cpp", work, openmp=True)
            jobs = work / "inputs" / "jobs.csv"
            jobs.parent.mkdir()
            target = work / "saved.csv"
            target.write_bytes(b"existing history")
            for contents in (None, "", "2 4\n3", "2 4\n3 0", "2 4\n2 5", "36 4"):
                with self.subTest(contents=contents):
                    if contents is not None:
                        jobs.write_text(contents, encoding="utf-8")
                    run = subprocess.run(
                        [str(exe), "1.5", "927731", str(target), "0.9", "35"],
                        cwd=work,
                        capture_output=True,
                        encoding="utf-8",
                    )
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn("inputs/jobs.csv", run.stderr)
                    self.assertEqual(target.read_bytes(), b"existing history")

    def test_dense_sampler_validates_inputs_before_loading_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            exe = compile_driver(SOURCE / "dense/histories.cpp", work, openmp=True)
            jobs = work / "jobs.csv"
            target = work / "batches.bin"
            target.write_bytes(b"previous batches")
            full = (SOURCE / "inputs/jobs.csv").read_text(encoding="utf-8")
            cases = (
                (None, "12", "jobs.csv"),
                ("", "12", "jobs.csv"),
                ("2 8\n3", "12", "jobs.csv"),
                (full.split("11882 ")[0], "12", "jobs.csv"),
                (full.split("14555 ")[0], "12", "jobs.csv"),
                (full.rstrip()[:-1], "12", "jobs.csv"),
                (full.replace("2 40000", "2+40000", 1), "12", "jobs.csv"),
                (full.replace("2 40000", "2 40000 extra", 1), "12", "jobs.csv"),
                (full, "0", "batch count"),
                (full, "13", "batch count"),
                (full, "1x", "integer argument"),
            )
            for case, (contents, batches, message) in enumerate(cases):
                with self.subTest(case=case, batches=batches, message=message):
                    if contents is not None:
                        jobs.write_text(contents, encoding="utf-8")
                    run = subprocess.run(
                        [str(exe), str(jobs), str(target), batches],
                        cwd=work,
                        capture_output=True,
                        encoding="utf-8",
                    )
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn(message, run.stderr)
                    self.assertEqual(target.read_bytes(), b"previous batches")
            jobs.write_text(full, encoding="utf-8")
            run = subprocess.run(
                [str(exe), str(jobs), str(jobs), "12"],
                cwd=work,
                capture_output=True,
                encoding="utf-8",
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("separate files", run.stderr)
            self.assertEqual(jobs.read_text(encoding="utf-8"), full)


if __name__ == "__main__":
    unittest.main()
