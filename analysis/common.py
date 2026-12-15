"""Shared units, emergence priors, bin definitions and simulation configuration."""
import os
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
# Re-export the shared model definitions used by the analysis scripts.
from shapes import BY_KEY as BY_KEY, raw as raw
from geometry import RHO as RHO, cosmology as cosmology


def replay_environment():
    """Use UTF-8 for archived Python scripts, including redirected output."""
    return {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    }


def simulation_cache(parser, cache, targets):
    """Keep simulated files out of the bundled data, even through symlinks."""
    if cache is None:
        parser.error("--simulate requires --cache, for example --cache fresh/run.")
    cache = cache.resolve()
    protected = ((ROOT / "data").resolve(), (ROOT / "original" / "full_posterior").resolve())
    destinations = [cache] + [(cache / name).resolve() for name in targets]
    if any(path.is_relative_to(root) for path in destinations for root in protected):
        parser.error("Choose a --cache outside data/ and original/full_posterior/, for example fresh/run.")
    return cache


def executable_path(directory, name):
    """Select the same filename for compiling and running a native program."""
    return directory / (name + (".exe" if os.name == "nt" else ""))


def simulation_compiler():
    """Locate the C++17 compiler for optional simulations."""
    requested = os.environ.get("CXX")
    for name in ((requested,) if requested else ("g++", "clang++", "c++")):
        compiler = shutil.which(name)
        if compiler:
            return compiler
    raise SystemExit("The optional simulation needs a C++17 compiler. Set CXX to its executable path.")


SHAPES = ("cook1", "cook", "hanson", "cook4", "olson", "hanson12",
          "hanson_undelayed", "cook_unadjusted")
MAIN = ("hanson", "olson", "cook")
PRIORS = ("Log-uniform", "Soft cutoff")
Q_PRIORS = {"Uniform": 1., "A": .01, "B": .001, "C": .0001}
Q_EDGES = np.array([0., .1, .5, .9, .99, .999, .9999, .99999, .999999, .9999999, 1.])
LN10 = np.log(10.)


def primitive(z):
    return z * ndtr(z) + np.exp(-z*z/2) / np.sqrt(2*np.pi)


SOFT_NORM = primitive(8.) - primitive(-3.)


def prior_density(x, prior):
    return np.ones_like(x) / 11 if prior == PRIORS[0] else ndtr(7-x) / SOFT_NORM


def prior_tail(x, prior):
    """P(log10 mu0 >= x) for a prior supported on [-1, 10]."""
    y = np.clip(x, -1., 10.)
    if prior == PRIORS[0]:
        return (10-y)/11
    return (primitive(7-y)-primitive(-3.))/SOFT_NORM


def exact_evidence(prior):
    """All-grabby weights for matching, independently expanding, and no other civ."""
    def integrate(fn):
        return quad(lambda x: prior_density(x, prior)*fn(10.**x), -1, 10,
                    epsabs=1e-13)[0]
    return (integrate(lambda m: -np.expm1(-m)),
            integrate(lambda m: (-np.expm1(-m)-m*np.exp(-m))/m),
            integrate(lambda m: m*np.exp(-m)))
