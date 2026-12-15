"""Support running individual analysis scripts from an uninstalled checkout."""

import sys
from importlib.machinery import ModuleSpec
from importlib.util import spec_from_file_location
from pathlib import Path


def source_spec(filename: str) -> ModuleSpec:
    """Give a directly executed script the module specification used for relative imports."""
    script = Path(filename).resolve()
    sys.path.insert(0, str(script.parent.parent))
    spec = spec_from_file_location(f"{script.parent.name}.{script.stem}", script)
    if spec is None:
        raise ImportError(f"Cannot determine the analysis module for {script}")
    return spec
