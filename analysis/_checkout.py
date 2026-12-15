"""Support running individual analysis scripts from an uninstalled checkout."""

import sys
from pathlib import Path


def source_package() -> str:
    """Give a directly executed script the same relative imports as python -m."""
    directory = Path(__file__).resolve().parent
    sys.path.insert(0, str(directory.parent))
    return directory.name
