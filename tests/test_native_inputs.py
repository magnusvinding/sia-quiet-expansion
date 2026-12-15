"""Archived grid runs must fail cleanly if a binary input or output is unavailable."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
COMPILER = shutil.which(os.environ.get("CXX") or "c++")


@unittest.skipUnless(COMPILER, "A C++17 compiler is required for archived simulation tests")
class LookupTests(unittest.TestCase):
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
                exe = work / "driver"
                subprocess.run([COMPILER, "-std=c++17", ROOT / "original" / source, "-o", exe], check=True)
                (work / "jobs.txt").write_text("0 .5 0 1 1 1 1 1 1 1 4 65\n")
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
                    self.assertIn(b"Cannot write", run.stderr)
                    subprocess.run([exe, *args, "result.bin"], cwd=work, check=True)
                    self.assertEqual((work / "result.bin").stat().st_size, 16)


if __name__ == "__main__":
    unittest.main()
