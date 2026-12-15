"""Build the small C++ test drivers with the same compiler as the simulations."""

import os
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from common import executable_path, simulation_compiler


def require_compiler():
    try:
        return simulation_compiler()
    except SystemExit as error:
        if os.environ.get("CXX"):
            raise RuntimeError(str(error)) from error
        raise unittest.SkipTest(str(error)) from error


def compile_driver(source, work, *, openmp=False):
    compiler = require_compiler()
    exe = executable_path(work, source.stem)
    options = [compiler, "-std=c++17"]
    if openmp:
        options.append("-fopenmp")
        probe = subprocess.run(
            [*options, "-x", "c++", "-", "-o", str(exe)],
            input=b"#include <omp.h>\nint main() { return 0; }",
            capture_output=True,
        )
        if probe.returncode:
            raise unittest.SkipTest(f"OpenMP is unavailable with {compiler}")
    subprocess.run([*options, str(source), "-o", str(exe)], check=True)
    return exe
