"""Small checks for the sample comparison and simulation-only cache guards."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

if __spec__ is not None and __spec__.parent:
    from .native_support import compile_driver, missing_prerequisite, require_compiler
else:
    from native_support import compile_driver, missing_prerequisite, require_compiler

from analysis.common import BY_KEY, MAIN, SHAPES, simulation_cache
from analysis.spatial import arrays_match, batch, replay_main, save_sample, summarize
from model.geometry import prepare

ROOT = Path(__file__).resolve().parents[1]


class SpatialReplayTests(unittest.TestCase):
    def test_speed_bin_limits_and_paired_errors(self):
        from analysis.common import Q_EDGES
        from analysis.spatial import speed_bin_errors, speed_bin_limits

        # With log-uniform abundance the mean has a closed form.
        mean = (1e10 - 0.1) / np.log(1e11)
        np.testing.assert_allclose(speed_bin_limits("Log-uniform"), 0.1 * np.diff(Q_EDGES) * mean, rtol=1e-12)
        # Common fluctuations cancel exactly if one bin carries all the evidence.
        evidence = np.array([1.0, 3.0])
        joint = np.zeros((2, 10, 10))
        joint[:, 0, 0] = evidence
        np.testing.assert_array_equal(speed_bin_errors(joint, evidence, 1, 0), 0)
        # Adding a fixed atom gives normalized atom probabilities of 5% and 2.5% per decile.
        errors = speed_bin_errors(joint, evidence, 0.5, 0.05)
        np.testing.assert_allclose(errors[:, 0], 1.25)
        self.assertAlmostEqual(errors[0, 1], 12.5)
        self.assertTrue(np.isnan(speed_bin_errors(joint[:1], evidence[:1], 1, 0)).all())

    def test_invalid_spatial_draws_fail_before_binning(self):
        rows = np.full((2, 11), 0.5, dtype="<f8")
        geometry = {
            "logz": np.array([-18.0, 10.0]),
            "logC": np.zeros(2),
            "logD": np.zeros(2),
            "S": np.array(1.0),
            "H": np.array(1.0),
        }

        def integrate(data, **overrides):
            with patch("analysis.spatial.subprocess.run") as run:
                run.return_value.stdout = data.tobytes()
                return batch(ROOT, "hanson", "uniform", 4400, 1, geometry | overrides)

        with np.errstate(divide="raise", invalid="raise"):
            integrate(rows)
            for col in range(rows.shape[1]):
                bad = rows.copy()
                bad[0, col] = np.nan
                with self.subTest(column=col), self.assertRaisesRegex(ValueError, "Nonfinite"):
                    integrate(bad)
            for col in (0, 1):
                bad = rows.copy()
                bad[0, col] = 0.0
                with self.subTest(column=col), self.assertRaisesRegex(ValueError, "positive"):
                    integrate(bad)
            for col in (1, 2, 9):
                bad = rows.copy()
                bad[0, col] = 1.1
                with self.subTest(column=col), self.assertRaisesRegex(ValueError, "must lie"):
                    integrate(bad)
            for field in ("logD", "logC", "S", "H"):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Invalid|Nonfinite"):
                    integrate(rows, **{field: np.full_like(geometry[field], np.nan)})
            for field in ("logD", "logC"):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Invalid"):
                    integrate(rows, **{field: np.full(2, -np.inf)})
            with np.errstate(over="ignore"), self.assertRaisesRegex(ValueError, "stellar_mass_MW"):
                integrate(rows, S=np.array(np.finfo(float).max))

    def test_historical_histograms_reject_nonfinite_inputs(self):
        from original.eight_shapes.estimate import hist
        from original.full_posterior.summarize import histogram

        for compute in (hist, histogram):
            for x, w in ((np.nan, 0), (np.inf, 1), (1, np.nan)):
                with self.subTest(compute=compute, x=x, w=w), self.assertRaisesRegex(ValueError, "Nonfinite"):
                    compute(np.array([x]), np.array([w]), 0)

    def test_archive_replacement_and_failed_write_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "shape.npz"
            save_sample(target, {"samples": np.arange(2)})
            before = target.read_bytes()
            with patch("numpy.savez_compressed", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    save_sample(target, {"samples": np.arange(3)})
            self.assertEqual(target.read_bytes(), before)
            self.assertEqual(list(target.parent.iterdir()), [target])
            save_sample(target, {"samples": np.arange(3)})
            with np.load(target) as saved:
                np.testing.assert_array_equal(saved["samples"], np.arange(3))

    def test_swapped_shape_caches_fail_before_writing_tables(self):
        from analysis import eight_shapes

        with tempfile.TemporaryDirectory() as tmp:
            for family, summary in (("spatial", summarize), ("eight_shapes", eight_shapes.summarize)):
                folder = shutil.copytree(ROOT / "data" / family, Path(tmp) / family)
                dest = folder / "hanson.npz"
                out = Path(tmp) / "tables"
                # Cook retains the original unlabeled archive in both families.
                shutil.copyfile(folder / "cook.npz", dest)
                with self.assertRaisesRegex(ValueError, "hanson.npz: unverified"):
                    summary(folder, out)
                save_sample(dest, {"sample_identity": np.array(f"{family}/olson")})
                with self.assertRaisesRegex(ValueError, "hanson.npz: expected sample identity"):
                    summary(folder, out)
                self.assertFalse(out.exists())

    def test_eight_shape_summary_requires_replicates_and_finite_histograms(self):
        from analysis import eight_shapes
        from original.eight_shapes.estimate import BINS

        shape = "hanson"
        valid = np.ones((2, 4, BINS))
        normal = np.ones((2, 2, 3))
        with tempfile.TemporaryDirectory() as tmp, patch.object(eight_shapes, "SHAPES", (shape,)):
            path = Path(tmp) / (shape + ".npz")
            for moments, hist in (
                (normal[:1], valid),
                (normal[:, :, :2], valid),
                (normal * np.nan, valid),
                (normal, valid[:, :2]),
                (normal, valid * np.nan),
                (normal, np.zeros_like(valid)),
            ):
                save_sample(
                    path,
                    {"moments": moments, "hist": hist, "sample_identity": np.array("eight_shapes/hanson")},
                )
                with self.assertRaises(ValueError):
                    eight_shapes.summarize(path.parent, Path(tmp) / "out")

    def test_spatial_summary_requires_complete_speed_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = shutil.copytree(ROOT / "data/spatial", Path(tmp) / "cache")
            out = Path(tmp) / "out"
            sample = cache / "hanson.npz"
            with np.load(sample) as data:
                saved = dict(data)
            saved["sample_identity"] = np.array("spatial/hanson")
            half_speed = saved.pop("moments_0.5")
            save_sample(sample, saved)
            run = subprocess.run(
                [sys.executable, ROOT / "analysis/spatial.py", "--cache", cache, "--out", out],
                capture_output=True,
                encoding="utf-8",
            )
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn("hanson.npz: missing speed samples for 0.5", run.stderr)
            self.assertNotIn("Traceback", run.stderr)
            self.assertFalse(out.exists())

            saved["moments_0.5"] = half_speed
            save_sample(sample, saved)
            summarize(cache, out)
            table = out / "speed_comparison.csv"
            before = table.read_bytes()
            self.assertEqual(len(before.splitlines()) - 1, 136)
            saved["moments_0.5"] = half_speed[:-1]
            save_sample(sample, saved)
            with self.assertRaisesRegex(ValueError, "hanson.npz: .*invalid moments for speed 0.5"):
                summarize(cache, out)
            self.assertEqual(table.read_bytes(), before)

    def test_replay_main_validates_before_copying_other_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "reference"
            reference.mkdir()
            for shape in SHAPES:
                save_sample(
                    reference / f"{shape}.npz",
                    {"moment": np.array([1.0]), "sample_identity": np.array(f"spatial/{shape}")},
                )

            for case in ("exact", "roundoff", "missing", "changed"):
                with self.subTest(case=case):
                    scratch = Path(tmp) / case
                    scratch.mkdir()
                    value = {"roundoff": 1 + 1e-14, "changed": 2.0}.get(case, 1.0)
                    for shape in MAIN:
                        key = "missing" if case == "missing" and shape == MAIN[-1] else "moment"
                        save_sample(
                            scratch / f"{shape}.npz",
                            {key: np.array([value]), "sample_identity": np.array(f"spatial/{shape}")},
                        )
                    with patch("analysis.spatial.simulate") as simulate:
                        if case in ("missing", "changed"):
                            with self.assertRaisesRegex(ValueError, "Spatial replay failed"):
                                replay_main(reference, scratch)
                            self.assertEqual({f.stem for f in scratch.iterdir()}, set(MAIN))
                        else:
                            self.assertEqual(replay_main(reference, scratch), (scratch, len(MAIN)))
                            for shape in SHAPES:
                                with np.load(scratch / f"{shape}.npz") as sample:
                                    self.assertEqual(sample["moment"].item(), value if shape in MAIN else 1.0)
                        simulate.assert_called_once_with(scratch, MAIN, batches=32, power=15, workers=4)

    def test_roundoff_and_substantive_changes(self):
        ref = np.array([3.0, 1e-21, 0.0])
        self.assertTrue(arrays_match(ref, np.array([3.0 + 1e-14, 2e-21, 0.0])))
        self.assertFalse(arrays_match(ref, np.array([3.001, 1e-21, 0.0])))
        self.assertFalse(arrays_match(ref, np.array([3.0, 1e-21, 1e-8])))
        self.assertFalse(arrays_match(ref, ref.astype("f4")))
        self.assertFalse(arrays_match(ref, ref[None]))
        self.assertFalse(arrays_match(np.array(32), np.array(31)))
        for value in (np.nan, np.inf, -np.inf):
            bad = np.array([3.0, value, 0.0])
            self.assertFalse(arrays_match(bad, bad))

    def test_simulation_requires_separate_cache_before_compilation(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Even a regression in the CLI guard must not start a simulation.
            env = dict(os.environ, CXX=str(Path(tmp) / "missing-compiler"))
            for entry in (["spatial.py"], ["eight_shapes.py"], ["rebuild_full.py", "hanson"]):
                for args in (
                    [],
                    ["--cache", ROOT / "data" / "spatial"],
                    ["--cache", ROOT / "replication_results"],
                ):
                    with self.subTest(script=entry[0], args=args):
                        cmd = [sys.executable, ROOT / "analysis" / entry[0], *entry[1:], "--simulate", *args]
                        run = subprocess.run(cmd, cwd=tmp, capture_output=True, encoding="utf-8", env=env)
                        self.assertEqual(run.returncode, 2, run.stderr)
                        self.assertIn("--cache", run.stderr.split("error:")[-1])

    def test_simulation_rejects_symlinked_reference_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            try:
                (cache / "hanson.npz").symlink_to(ROOT / "data" / "spatial" / "hanson.npz")
                (cache / "cook").symlink_to(ROOT / "original" / "full_posterior", target_is_directory=True)
            except OSError as error:
                missing_prerequisite(f"Cannot create symlinks: {error}")
            parser = argparse.ArgumentParser()
            for target in ("hanson.npz", "cook/summary.npz"):
                with self.subTest(target=target), self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                    simulation_cache(parser, cache, [target])
            self.assertEqual(simulation_cache(parser, cache, ["olson.npz"]), cache.resolve())

    def test_mixed_prior_only_needs_cxx_for_new_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, CXX=str(Path(tmp) / "missing-compiler"))
            script = ROOT / "original" / "mixed_prior" / "decision_weights.py"
            command = [sys.executable, script, "--out", tmp]
            run = subprocess.run(
                [*command, "--batches", "2", "--power", "8"],
                cwd=tmp,
                env=env,
                capture_output=True,
                encoding="utf-8",
            )
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn("CXX", run.stderr)
            subprocess.run([*command, "--from-moments"], cwd=tmp, env=env, check=True)
            self.assertTrue((Path(tmp) / "results.csv").is_file())

    def test_repeated_eight_shape_simulations(self):
        from analysis import eight_shapes

        require_compiler()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, SIA_SHAPE_WORK="unchanged"):
            outputs = [Path(tmp) / name for name in ("first", "second")]
            for out in outputs:
                eight_shapes.simulate(out, ["hanson"], workers=1, batches=2, power=7)
                self.assertEqual(os.environ["SIA_SHAPE_WORK"], "unchanged")
            with np.load(outputs[0] / "hanson.npz") as first, np.load(outputs[1] / "hanson.npz") as second:
                for key in ("hist", "moments"):
                    np.testing.assert_array_equal(first[key], second[key])

    def test_ssa_binary_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            exe = compile_driver(ROOT / "original/ssa/forward_check.cpp", work)
            radii = work / "radii.bin"
            np.ones(131073, dtype="<f8").tofile(radii)
            command = [exe, radii, "19"]
            # Valid speeds with LF, CRLF and Ctrl-Z in the low bytes.
            speeds = np.frombuffer(bytes.fromhex("0a0d0a1a0000e03f" * 8), dtype="<f8")
            data = np.column_stack((np.ones_like(speeds), speeds)).astype("<f8").tobytes()
            result = subprocess.run(command, input=data, capture_output=True, check=True)
            self.assertEqual(len(result.stdout), len(speeds) * 2 * 4)
            valid = np.array([[0, 0], [3, 1]], dtype="<f8")
            run = subprocess.run(command, input=valid.tobytes(), capture_output=True, check=True)
            self.assertEqual(run.stdout[:8], bytes(8))
            self.assertEqual(len(run.stdout), 16)
            for mu, v in ((-1, 0.5), (np.inf, 0), (np.nan, 1), (1, -0.1), (1, 1.1), (1, np.nan)):
                with self.subTest(mu=mu, v=v):
                    record = np.array([mu, v], dtype="<f8")
                    bad = subprocess.run(command, input=record.tobytes(), capture_output=True)
                    self.assertNotEqual(bad.returncode, 0)
                    self.assertIn(b"abundance or speed", bad.stderr)
                    self.assertEqual(bad.stdout, b"")
            incomplete = subprocess.run(command, input=data[:-1], capture_output=True)
            self.assertNotEqual(incomplete.returncode, 0)
            self.assertIn(b"Incomplete", incomplete.stderr)
            if Path("/dev/full").exists():
                with open("/dev/full", "wb") as disk:
                    failed = subprocess.run(command, input=data, stdout=disk, stderr=subprocess.PIPE)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn(b"Cannot write", failed.stderr)

    def test_spatial_binary_stream_and_zero_quiet_exposure(self):
        drivers = (
            ("model/spatial.cpp", 12, ["uniform"]),
            ("original/mixed_prior/model/spatial.cpp", 14, ["uniform"]),
            ("original/full_posterior/full_history.cpp", 12, []),
        )
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "geometry μ₀"
            prepare(BY_KEY["hanson"], work)
            for source, width, mode in drivers:
                with self.subTest(source=source):
                    exe = compile_driver(ROOT / source, Path(tmp))
                    invalid_args = [[], ["17", "unifrom"]] if mode else [[]]
                    for args in invalid_args:
                        with self.subTest(args=args):
                            bad = subprocess.run([str(exe), *args], cwd=work, input=b"", capture_output=True)
                            self.assertNotEqual(bad.returncode, 0)
                            self.assertEqual(bad.stdout, b"")
                            self.assertIn(b"Usage:", bad.stderr)
                    inputs = np.full((5, 7), 0.5, dtype="<f8")
                    inputs[:, 0] = 2 / width  # mu = 1
                    inputs[0, 0] = 0  # mu = 0
                    inputs[1, 1] = 0  # v = 0
                    inputs[2, 2] = 1  # q = 0
                    inputs[3:, 3] = [0, 1]  # endpoints of the arrival quantile
                    # Component 5 is copied into output component 2 unchanged.
                    # Include characters subject to Windows text-mode translation.
                    inputs[0, 5] = np.frombuffer(bytes.fromhex("0a0d0a1a0000e03f"), dtype="<f8")[0]
                    run = subprocess.run(
                        [str(exe), "17", *mode],
                        cwd=work,
                        input=inputs.tobytes(),
                        stdout=subprocess.PIPE,
                        check=True,
                    )
                    selected = subprocess.run(
                        [exe, "17", *mode, str(work)],
                        cwd=work.parent,
                        input=inputs.tobytes(),
                        stdout=subprocess.PIPE,
                        check=True,
                    )
                    self.assertEqual(selected.stdout, run.stdout)
                    rows = np.frombuffer(run.stdout, dtype="<f8").reshape(5, 11)
                    self.assertEqual(rows[:, 2].tobytes(), inputs[:, 5].tobytes())
                    self.assertTrue(np.isfinite(rows).all())
                    # Empty-sky, outside and analytic weights coincide. No host exists.
                    np.testing.assert_array_equal(rows[:3, 3], rows[:3, 4])
                    np.testing.assert_array_equal(rows[:3, 3], rows[:3, 10])
                    np.testing.assert_array_equal(rows[:3, 5:9], 0.0)
                    self.assertEqual(rows[0, 3], width / 10)
                    # For v = 0 and mu = 1 the loud fraction is 1/3 and
                    # the proposal Jacobian contributes width * log(10) * 8/9.
                    self.assertAlmostEqual(rows[1, 3], width * np.log(10) * (8 / 9) * np.exp(-1 / 3))
                    self.assertEqual(rows[2, 9], 1.0)
                    self.assertGreater(rows[2, 3], 0.0)
                    # Check all seven fields, including the reserved coordinate.
                    values = (-1e-12, np.inf, 1.0001, -np.inf, -0.5, np.nan, 2.0)
                    for column, value in enumerate(values):
                        with self.subTest(column=column):
                            record = inputs[0].copy()
                            record[column] = value
                            bad = subprocess.run(
                                [exe, "17", *mode, work], input=record.tobytes(), capture_output=True
                            )
                            self.assertNotEqual(bad.returncode, 0)
                            self.assertIn(b"finite coordinates in [0, 1]", bad.stderr)
                            self.assertEqual(bad.stdout, b"")


if __name__ == "__main__":
    unittest.main()
