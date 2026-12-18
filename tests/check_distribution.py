"""Check the sdist against tracked sources and the wheel against replay inputs."""

import hashlib
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from datetime import date
from email.parser import BytesParser
from pathlib import Path

import yaml
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]

SDIST_METADATA = {
    "PKG-INFO",
    "setup.cfg",
    "sia_quiet_expansion.egg-info/PKG-INFO",
    "sia_quiet_expansion.egg-info/SOURCES.txt",
    "sia_quiet_expansion.egg-info/dependency_links.txt",
    "sia_quiet_expansion.egg-info/entry_points.txt",
    "sia_quiet_expansion.egg-info/requires.txt",
    "sia_quiet_expansion.egg-info/top_level.txt",
}


def check_files(expected: set[str], actual: set[str], allowed: set[str], archive: Path) -> None:
    if missing := expected - actual:
        raise ValueError(f"{archive.name} is missing {sorted(missing)}")
    if extras := actual - allowed:
        raise ValueError(f"{archive.name} includes untracked files such as {min(extras)}")


def check_distribution(directory: Path) -> None:
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, encoding="utf-8")
    tracked = set(names.removesuffix("\0").split("\0"))
    (source,) = directory.glob("*.tar.gz")
    with tarfile.open(source) as tar:
        required = {p for p in tracked if not p.startswith(".") and not p.endswith("/.gitignore")}
        files = {member.name.partition("/")[2] for member in tar if member.isfile()}
        check_files(required, files, tracked | SDIST_METADATA, source)

    (wheel,) = directory.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        inputs = {
            p
            for p in tracked
            if p.startswith(
                ("model/", "original/", "data/", "reference/", "replication_results/", "analysis/")
            )
            and not p.endswith((".md", ".gitignore"))
        }
        # The package root maps to the checkout. Catch omitted top-level
        # modules and new subpackages even outside the known input trees.
        inputs.update(
            p for p in tracked if p.endswith(".py") and not p.startswith(("scripts/", "tests/", "videos/"))
        )
        prefix = "sia_quiet_expansion/"
        (metadata,) = (p for p in archive.namelist() if p.endswith(".dist-info/METADATA"))
        metadata_prefix = metadata.rpartition("/")[0] + "/"
        if any(not p.startswith((prefix, metadata_prefix)) for p in archive.namelist()):
            raise ValueError(f"{wheel.name} includes files outside the package and its metadata")
        files = {
            p.removeprefix(prefix) for p in archive.namelist() if p.startswith(prefix) and not p.endswith("/")
        }
        check_files(inputs, files, tracked, wheel)
        manifest = archive.read("sia_quiet_expansion/SHA256SUMS")
        if manifest != (ROOT / "SHA256SUMS").read_bytes():
            raise ValueError("The packaged binary manifest differs from the checked-out copy")
        for line in manifest.decode("utf-8").splitlines():
            expected_hash, path = line.split("  ", 1)
            with archive.open("sia_quiet_expansion/" + path) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                    raise ValueError(f"Incorrect binary input in wheel: {path}")
        headers = BytesParser().parsebytes(archive.read(metadata), headersonly=True)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    expected = {
        Requirement(pin.replace("==", ">="))
        for pin in (ROOT / "requirements.in").read_text(encoding="utf-8").splitlines()
        if pin and not pin.startswith("#")
    }
    if {Requirement(dep) for dep in headers.get_all("Requires-Dist", [])} != expected:
        raise ValueError("Wheel dependency floors differ from the tested direct dependencies")
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    if headers["Version"] != project["version"] or citation["version"] != project["version"]:
        raise ValueError("Distribution and citation versions differ")
    expression = project["license"]
    if headers["License-Expression"] != expression:
        raise ValueError("The wheel license expression differs from pyproject.toml")
    # CFF 1.2 treats a license list as alternatives. State the component scopes in its message.
    if " AND " in expression and (
        "license" in citation or any(name not in citation["message"] for name in expression.split(" AND "))
    ):
        raise ValueError("The citation must describe the component licenses separately")
    if Version(project["version"]).is_devrelease:
        if "date-released" in citation:
            raise ValueError("A development checkout cannot have a release date")
    else:
        date.fromisoformat(str(citation["date-released"]))


if __name__ == "__main__":
    check_distribution(Path(sys.argv[1]))
