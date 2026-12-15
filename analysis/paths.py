"""Keep generated tables, reports and figures separate from bundled inputs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = (ROOT / "replication_results").resolve()
PROTECTED_NAMES = {"original", "data", "model", "analysis", "reference", "tests", "videos", "scripts"}
PROTECTED = tuple((ROOT / name).resolve() for name in PROTECTED_NAMES)


def _project_root(directory: Path) -> bool:
    """Also recognize a separate checkout when running the installed wheel."""
    return directory == ROOT or (directory / "analysis/scientific_outputs.txt").is_file()


def is_published(path: Path) -> bool:
    """Recognize the bundled results even when a wheel runs in a separate checkout."""
    path = path.resolve()
    return path.is_relative_to(PUBLISHED) or any(
        parent.name == "replication_results" and _project_root(parent.parent)
        for parent in (path, *path.parents)
    )


def is_protected(path: Path) -> bool:
    """Keep generated outputs and simulation caches outside project sources and inputs."""
    path = path.resolve()
    if _project_root(path) or is_published(path) or any(path.is_relative_to(base) for base in PROTECTED):
        return True
    return any(
        parent.name in PROTECTED_NAMES and _project_root(parent.parent) for parent in (path, *path.parents)
    )


def output_directory(path: Path, pattern: str = "*.csv") -> Path:
    """Check the directory and any existing files that a writer could truncate."""
    path = path.resolve()
    if is_protected(path):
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
