"""Shared output guards kept with the mixed-prior archive so it can also run on its own."""

from pathlib import Path
from stat import S_ISLNK, S_ISREG

SOURCE_DIRS = {
    "original",
    "data",
    "model",
    "analysis",
    "reference",
    "tests",
    "videos",
    "scripts",
    "replication_results",
}


def _project_root(directory: Path, root: Path) -> bool:
    """Also recognize a separate checkout when running an archived copy or installed wheel."""
    return directory == root or (directory / "analysis/scientific_outputs.txt").is_file()


def in_project_subdirectory(path: Path, root: Path, names: set[str]) -> bool:
    """Recognize bundled directories in this installation and any other checkout."""
    path = path.resolve()
    if any(path.is_relative_to((root / name).resolve()) for name in names):
        return True
    for parent in (path, *path.parents):
        name = parent.name.casefold()
        if name not in names or not _project_root(parent.parent, root):
            continue
        if parent.name == name:
            return True
        # A case variant is protected only when it names the same directory.
        canonical = parent.with_name(name)
        if canonical.exists() and parent.exists() and parent.samefile(canonical):
            return True
    return False


def is_protected(path: Path, root: Path) -> bool:
    return _project_root(path.resolve(), root) or in_project_subdirectory(path, root, SOURCE_DIRS)


def check_output_file(target: Path) -> None:
    """An existing output must be a regular, unlinked file."""
    try:
        info = target.lstat()
    except FileNotFoundError:
        return
    if S_ISLNK(info.st_mode) or (S_ISREG(info.st_mode) and info.st_nlink > 1):
        raise ValueError(f"Refusing to overwrite linked output {target}")
    if not S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular output file at {target}")


def output_directory(
    path: Path, pattern: str = "*.csv", *other_patterns: str, root: Path, archived_default: Path | None = None
) -> Path:
    """Check the directory and any existing files that a writer could truncate."""
    path = path.resolve()
    if path.exists() and not path.is_dir():
        raise ValueError(f"Expected an output directory, found a file at {path}")
    # Compare the resolved destination with the literal default. A symlink at
    # the archived driver's outputs/ must not grant access to another directory.
    in_outputs = archived_default is not None and path.is_relative_to(archived_default)
    if not in_outputs and is_protected(path, root):
        raise ValueError(f"Choose a separate output directory outside {path}, such as reproduced.")
    for glob in (pattern, *other_patterns):
        for target in path.glob(glob):
            check_output_file(target)
    return path
