"""Build release archives in a fresh tree containing the files named in MANIFEST.in."""

import shutil
from collections.abc import Iterator
from contextlib import chdir, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from setuptools import build_meta  # type: ignore[import-untyped]

# Editable installs must continue to point at the working tree.
build_editable = build_meta.build_editable
get_requires_for_build_editable = build_meta.get_requires_for_build_editable
prepare_metadata_for_build_editable = build_meta.prepare_metadata_for_build_editable

type Settings = dict[str, str | list[str]] | None


@contextmanager
def source_tree() -> Iterator[None]:
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for line in (root / "MANIFEST.in").read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            directive, name = line.split(maxsplit=1)
            path = Path(name)
            if directive != "include" or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Expected a relative file name in MANIFEST.in: {line}")
            source = root / path
            if not source.resolve().is_relative_to(root) or not source.is_file():
                raise ValueError(f"Expected a source file inside the project at {name}")
            (stage / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, stage / path)
        with chdir(stage):
            yield


def build_sdist(sdist_directory: str, config_settings: Settings = None) -> str:
    directory = str(Path(sdist_directory).resolve())
    with source_tree():
        return build_meta.build_sdist(directory, config_settings)


def build_wheel(
    wheel_directory: str, config_settings: Settings = None, metadata_directory: str | None = None
) -> str:
    directory = str(Path(wheel_directory).resolve())
    metadata = str(Path(metadata_directory).resolve()) if metadata_directory is not None else None
    with source_tree():
        return build_meta.build_wheel(directory, config_settings, metadata)


def prepare_metadata_for_build_wheel(metadata_directory: str, config_settings: Settings = None) -> str:
    directory = str(Path(metadata_directory).resolve())
    with source_tree():
        return build_meta.prepare_metadata_for_build_wheel(directory, config_settings)
