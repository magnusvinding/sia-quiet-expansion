"""Keep generated tables, reports and figures separate from bundled inputs."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or (__spec__ is not None and __spec__.parent == "analysis"):
    from original.mixed_prior import output_paths
else:
    from ..original.mixed_prior import output_paths

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = (ROOT / "replication_results").resolve()


def is_published(path: Path) -> bool:
    return output_paths.in_project_subdirectory(path, ROOT, {"replication_results"})


def is_protected(path: Path) -> bool:
    return output_paths.is_protected(path, ROOT)


def output_directory(path: Path, pattern: str = "*.csv", *other_patterns: str) -> Path:
    return output_paths.output_directory(path, pattern, *other_patterns, root=ROOT)


def clear_reports(out: Path) -> None:
    """An interrupted or failed run must never inherit an earlier pass."""
    out = output_directory(out, "verification*.csv")
    for name in ("verification_summary.csv", "verification.csv"):
        (out / name).unlink(missing_ok=True)


def report_directory(results: Path, requested: Path | None = None) -> Path:
    """Checking bundled tables must also work in a read-only installation."""
    if requested is None:
        requested = Path.cwd() / "reproduced" / "published" if is_published(results) else results
    return output_directory(requested, "verification*.csv")


def figure_directory(results: Path, requested: Path | None = None) -> Path:
    """Keep figures with the reports unless the caller supplies a figure directory."""
    if requested is None:
        requested = report_directory(results) / "figures"
    return output_directory(requested, "*.png", "*.svg")
