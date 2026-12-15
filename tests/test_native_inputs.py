"""Archived grid runs must fail cleanly if a binary input or output is unavailable."""

import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

if __spec__ is not None and __spec__.parent:
    from .native_support import compile_driver
else:
    from native_support import compile_driver

ROOT = Path(__file__).resolve().parents[1]


def fail_on_flush(args, work):
    """Simulate a full disk on Linux after a successful open."""
    limit = """
import os, resource, signal, sys
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (4, 4))
os.execv(sys.argv[1], sys.argv[1:])
"""
    return subprocess.run([sys.executable, "-c", limit, *args], cwd=work, capture_output=True, timeout=10)


class LookupTests(unittest.TestCase):
    def test_cook_drivers_reject_unwritable_paths_before_sampling(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            subprocess.run([sys.executable, ROOT / "original/cook_grid/prepare.py"], cwd=work, check=True)
            (work / "speeds.txt").write_text("0.5\n", encoding="utf-8")
            for name, args in (
                ("cook_grid/shell.cpp", ["15", "0"]),
                ("cook_grid/first_origin.cpp", ["0", "1", "15"]),
                ("cook_speed/small_counts.cpp", ["0"]),
            ):
                with self.subTest(driver=name):
                    exe = compile_driver(ROOT / "original" / name, work)
                    result = subprocess.run(
                        [exe, *args, "missing/out.csv"], cwd=work, capture_output=True, timeout=10
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(b"Cannot open output", result.stderr)

    def test_hanson_drivers_report_open_and_write_errors(self):
        source = ROOT / "original"
        high = source / "hanson_production/sia_highmu"
        low = high / "prior/extracted/sia_shifted_run"
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            cdf = "first_birth_cdf.tsv"
            for name, rows in (
                (cdf, "0 0\n1 1\n"),
                ("first_ha.tsv", "0 1\n1 1\n"),
                ("first_quadrature.tsv", "0 2\n"),
                ("cells", "0 1 0 1 1\n"),
                ("job", "1 .5 7 19 1 1\n0 1\n0 1\n1\n"),
            ):
                (work / name).write_text(rows, encoding="utf-8")
            tree = [cdf, "1", ".5", "1", "7", "19", "1", "OUTPUT", "0"]
            # The fast samplers report progress at 100 histories. A failed
            # open should exit before reaching that first progress message.
            fast = [*tree, "2"]
            fast[4] = "100"
            for path, args in (
                (low / "simulate.cpp", [cdf, "job", "OUTPUT", "1", "compact"]),
                (
                    low / "first_origin.cpp",
                    ["cells", "OUTPUT", "1", ".2", "0", ".5", "7", "19", "1", "32", "./"],
                ),
                (high / "simulate_tree.cpp", tree),
                (source / "hanson_production/sia_mu10/simulate_fast.cpp", fast),
                (source / "hanson_speed/simulate_fast.cpp", fast),
                (source / "hanson_speed/simulate_outside.cpp", fast),
            ):
                with self.subTest(driver=path):
                    exe = compile_driver(path, work, openmp=True)
                    cases = [("missing/out.tsv", b"Cannot open output")]
                    if Path("/dev/full").exists():
                        cases.append(("/dev/full", b"Cannot write output"))
                    for target, message in cases:
                        command = [exe, *(target if arg == "OUTPUT" else arg for arg in args)]
                        run = subprocess.run(command, cwd=work, capture_output=True, timeout=10)
                        self.assertNotEqual(run.returncode, 0)
                        self.assertIn(message, run.stderr)
                        if target == "missing/out.tsv":
                            self.assertNotIn(b"finished=", run.stderr)

                    if path.parent != low:
                        output = work / "history μ₀.tsv"
                        command = [exe, *(output if arg == "OUTPUT" else arg for arg in args)]
                        if sys.platform == "linux":
                            old = output.read_bytes() if output.exists() else None
                            failed = fail_on_flush(command, work)
                            self.assertNotEqual(failed.returncode, 0)
                            self.assertIn(b"Cannot write output", failed.stderr)
                            self.assertEqual(output.read_bytes() if output.exists() else None, old)
                            self.assertFalse(list(work.glob("history*.tmp-*")))
                        subprocess.run(command, cwd=work, capture_output=True, timeout=10, check=True)
                        rows = output.read_bytes().splitlines()
                        self.assertEqual(rows[0], b"K\tJ\tN")
                        self.assertEqual(len(rows), int(args[4]) + 1)

    def test_grid_count_boundaries_and_abandoned_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            saved = work / "previous.bin"
            saved.write_bytes(b"old")
            exe = compile_driver(ROOT / "tests/grid_contract.cpp", work)
            subprocess.run([exe], cwd=work, check=True)
            self.assertEqual(saved.read_bytes(), b"old")
            self.assertEqual(set(work.iterdir()), {saved, exe, work / "committed.bin"})

    def test_grid_launcher_rejects_swaps_and_replaces_stale_batches(self):
        from original.olson_grid import run_all

        with tempfile.TemporaryDirectory() as temp, chdir(temp):
            work = Path(temp)
            driver = ROOT / "original/olson_grid"
            exe = compile_driver(driver / "simulate.cpp", work)
            subprocess.run([sys.executable, driver / "prepare.py"], cwd=work, check=True)
            task = run_all.jobs()[0]
            self.assertEqual(task[:3], ("grid", 0, 75000))
            run_all.run(task)
            target = work / "runs/grid_000_00.bin"
            correct = target.read_bytes()
            # Simulate the pre-fix failure. The row at index 8 has mu=10.
            subprocess.run([exe, "grid", "8", "75000", str(task[3]), target], cwd=work, check=True)
            self.assertNotEqual(target.read_bytes(), correct)
            for swapped in (True, False):
                for name in ("grid.txt", "split.txt"):
                    path = work / name
                    rows = path.read_text(encoding="utf-8").splitlines()
                    rows[0], rows[8] = rows[8], rows[0]
                    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
                if swapped:
                    with self.assertRaisesRegex(ValueError, "ordered"):
                        run_all.jobs()
            run_all.run(task)
            self.assertEqual(target.read_bytes(), correct)

    def test_grid_rejects_bad_rows_before_output(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            exe = compile_driver(ROOT / "original/olson_grid/simulate.cpp", work)
            subprocess.run([sys.executable, ROOT / "original/olson_grid/prepare.py"], cwd=work, check=True)
            grid, splits = work / "grid.txt", work / "split.txt"
            row, split = (
                grid.read_text(encoding="utf-8").splitlines()[0],
                splits.read_text(encoding="utf-8").splitlines()[0],
            )
            target = work / "sample.bin"
            target.write_bytes(b"old")
            invalid = [(row, split + "\n" + extra) for extra in (split, "junk", "1")]
            invalid.extend([(row, ""), (row + "\n1", split), (row + "\n99999999999", split)])
            grid_rows = grid.read_text(encoding="utf-8").splitlines()
            split_rows = splits.read_text(encoding="utf-8").splitlines()
            for rows in (grid_rows, split_rows):
                rows[0], rows[8] = rows[8], rows[0]
            invalid.append(("\n".join(grid_rows), "\n".join(split_rows)))
            invalid.append((row + "\n" + row, split + "\n" + split))
            invalid.append((" ".join([*row.split()[:2], "10", *row.split()[3:]]), split))
            for index in (2, 5):
                for value in ("0", "-1", "nan", "inf"):
                    fields = row.split()
                    fields[index] = value
                    invalid.append((" ".join(fields), split))
            for bad_row, bad_split in invalid:
                with self.subTest(row=bad_row, split=bad_split):
                    grid.write_text(bad_row, encoding="utf-8")
                    splits.write_text(bad_split, encoding="utf-8")
                    run = subprocess.run(
                        [exe, "grid", "0", "1", "9", target], cwd=work, capture_output=True, timeout=5
                    )
                    self.assertEqual(run.returncode, 2, run.stderr)
                    self.assertRegex(run.stderr, rb"(grid|split)\.txt")
                    self.assertEqual(target.read_bytes(), b"old")

    def test_probe_rejects_invalid_sample_and_arm_ranges(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            exe = compile_driver(ROOT / "model/probe.cpp", work)
            for args in (("0", "0", "1"), ("-1", "0", "1"), ("1", "2", "1"), ("1", "0", "8")):
                with self.subTest(args=args):
                    run = subprocess.run([exe, "0", *args], cwd=work, capture_output=True)
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn(b"Invalid batch, sample size or arm range", run.stderr)

    def test_atomic_grid_replacement(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            exe = compile_driver(ROOT / "original/olson_grid/simulate.cpp", work)
            subprocess.run([sys.executable, ROOT / "original/olson_grid/prepare.py"], cwd=work, check=True)
            target = work / "sample.bin"
            target.write_bytes(b"old")
            args = [exe, "fixed", "2", "4", "93", target]
            for index, value in ((2, "2abc"), (3, "4.5"), (4, "-1"), (4, "93x")):
                args_bad = args.copy()
                args_bad[index] = value
                result = subprocess.run(args_bad, cwd=work, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"Invalid integer", result.stderr)
                self.assertEqual(target.read_bytes(), b"old")
            if sys.platform == "linux":
                failed = fail_on_flush(args, work)
                self.assertEqual(failed.returncode, 2, failed.stderr)
                self.assertIn(b"Cannot write output", failed.stderr)
                self.assertEqual(target.read_bytes(), b"old")
                self.assertFalse(list(work.glob("sample.bin.tmp-*")))
            subprocess.run(args, cwd=work, check=True)
            self.assertEqual(target.stat().st_size, 16)
            self.assertFalse(list(work.glob("sample.bin.tmp-*")))

            # The Windows command line and the exclusive staging file must both
            # preserve characters outside the active ANSI code page.
            inputs = work / "inputs μ₀"
            inputs.mkdir()
            for name in ("grid.txt", "split.txt", "inverse.bin"):
                (work / name).rename(inputs / name)
            output = work / "results μ₀" / "試料 ₀.bin"
            command = [*args[:-1], output, inputs]
            failed = subprocess.run(command, cwd=work, capture_output=True)
            self.assertEqual(failed.returncode, 2, failed.stderr)
            self.assertIn(output.name.encode("utf-8"), failed.stderr)
            output.parent.mkdir()
            output.write_bytes(b"old")
            subprocess.run(command, cwd=work, check=True)
            self.assertEqual(output.read_bytes(), target.read_bytes())
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_invalid_inputs_and_failed_writes(self):
        grid = ("fixed", "2", "4", "93")
        for source, lookup, args in (
            ("cook_grid/simulate.cpp", "inverse.bin", grid),
            ("olson_grid/simulate.cpp", "inverse.bin", grid),
            ("full_posterior/spatial_base.cpp", "spatial_inverse.bin", grid),
            ("cook_speed/direct.cpp", "inverse.bin", ("jobs.txt", "0")),
        ):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as temp:
                work = Path(temp)
                exe = compile_driver(ROOT / "original" / source, work)
                (work / "jobs.txt").write_text("0 .5 0 1 1 1 1 1 1 1 4 65\n", encoding="utf-8")
                for data in (None, b"", b"truncated", bytes(64)):
                    if data is not None:
                        (work / lookup).write_bytes(data)
                    run = subprocess.run([exe, *args, "result.bin"], cwd=work, capture_output=True)
                    self.assertEqual(run.returncode, 2, run.stderr)
                    self.assertIn(lookup.encode(), run.stderr)
                    self.assertFalse((work / "result.bin").exists())
                if source == "olson_grid/simulate.cpp":
                    subprocess.run(
                        [sys.executable, ROOT / "original/olson_grid/prepare.py"], cwd=work, check=True
                    )
                    run = subprocess.run([exe, *args, "missing/out.bin"], cwd=work, capture_output=True)
                    self.assertEqual(run.returncode, 2)
                    self.assertIn(b"Cannot open output", run.stderr)
                    subprocess.run([exe, *args, "result.bin"], cwd=work, check=True)
                    self.assertEqual((work / "result.bin").stat().st_size, 16)


if __name__ == "__main__":
    unittest.main()
