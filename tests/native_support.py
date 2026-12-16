"""Check native test prerequisites and compile the small C++ drivers."""

import os
import subprocess
import unittest

from analysis.common import executable_path, simulation_compiler


def missing_prerequisite(reason):
    """The replication workflow promises these checks on its hosted runners."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        raise AssertionError(reason)
    raise unittest.SkipTest(reason)


def require_compiler():
    try:
        return simulation_compiler()
    except SystemExit as error:
        if os.environ.get("CXX"):
            raise RuntimeError(str(error)) from error
        missing_prerequisite(str(error))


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
            missing_prerequisite(f"OpenMP is unavailable with {compiler}")
    subprocess.run([*options, str(source), "-o", str(exe)], check=True)
    return exe
