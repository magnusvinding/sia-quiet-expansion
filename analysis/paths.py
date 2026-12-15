"""Keep generated tables, reports and figures separate from bundled inputs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = (ROOT / "replication_results").resolve()
PROTECTED_NAMES = {"original", "data", "model", "analysis", "reference", "tests", "videos", "scripts"}
PROTECTED = tuple((ROOT / name).resolve() for name in PROTECTED_NAMES)


def _project_root(directory: Path) -> bool:
    """Also recognize a separate checkout when running the installed wheel."""
    return directory == ROOT or (directory / "analysis/scientific_outputs.txt").is_file()


def _project_subdirectory(path: Path, names: set[str]) -> bool:
    """Identify a project directory in this checkout or a separate one used with a wheel."""
    for parent in (path, *path.parents):
        name = parent.name.casefold()
        if name not in names or not _project_root(parent.parent):
            continue
        if parent.name == name:
            return True
        # A case variant is protected only when it names the same directory.
        canonical = parent.with_name(name)
        if canonical.exists() and parent.exists() and parent.samefile(canonical):
            return True
    return False


def is_published(path: Path) -> bool:
    """Recognize the bundled results even when a wheel runs in a separate checkout."""
    path = path.resolve()
    return path.is_relative_to(PUBLISHED) or _project_subdirectory(path, {"replication_results"})


def is_protected(path: Path) -> bool:
    """Keep generated outputs and simulation caches outside project sources and inputs."""
    path = path.resolve()
    return (
        _project_root(path)
        or any(path.is_relative_to(base) for base in (*PROTECTED, PUBLISHED))
        or _project_subdirectory(path, PROTECTED_NAMES | {"replication_results"})
    )


def output_directory(path: Path, pattern: str = "*.csv") -> Path:
    """Check the directory and any existing files that a writer could truncate."""
    path = path.resolve()
    if path.exists() and not path.is_dir():
        raise ValueError(f"Expected an output directory, found a file at {path}")
    if is_protected(path):
        raise ValueError(f"Choose a separate output directory outside {path}, such as reproduced.")
    for target in path.glob(pattern):
        if target.is_symlink() or (target.is_file() and target.stat().st_nlink > 1):
            raise ValueError(f"Refusing to overwrite linked output {target}")
    return path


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
    """Keep figures with the reports unless the caller supplies a PNG directory."""
    if requested is None:
        requested = report_directory(results) / "figures"
    return output_directory(requested, "*.png")
