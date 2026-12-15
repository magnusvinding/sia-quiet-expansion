"""Keep generated tables, reports and figures separate from bundled inputs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = (ROOT / "replication_results").resolve()
PROTECTED = tuple((ROOT / name).resolve() for name in ("original", "data", "model", "analysis", "reference"))


def is_published(path: Path) -> bool:
    """Recognize the bundled results even when a wheel runs in a separate checkout."""
    path = path.resolve()
    return path.is_relative_to(PUBLISHED) or any(
        parent.name == "replication_results" and (parent.parent / "analysis/scientific_outputs.txt").is_file()
        for parent in (path, *path.parents)
    )


def output_directory(path: Path, pattern: str = "*.csv") -> Path:
    """Check the directory and any existing files that a writer could truncate."""
    path = path.resolve()
    if path == ROOT or is_published(path) or any(path.is_relative_to(base) for base in PROTECTED):
        raise ValueError(f"Choose a separate output directory outside {path}, such as reproduced.")
    for target in path.glob(pattern):
        if target.is_symlink() or (target.is_file() and target.stat().st_nlink > 1):
            raise ValueError(f"Refusing to overwrite linked output {target}")
    return path


def report_directory(results: Path, requested: Path | None = None) -> Path:
    """Checking bundled tables must also work in a read-only installation."""
    if requested is None:
        requested = Path.cwd() / "reproduced" / "published" if is_published(results) else results
    return output_directory(requested, "verification*.csv")


def figure_directory(results: Path, requested: Path | None = None) -> Path:
    """Keep figures with the reports unless the caller supplies a PNG directory."""
    if requested is None:
        requested = report_directory(results) / "figures"
    return output_directory(requested, "*.png")
