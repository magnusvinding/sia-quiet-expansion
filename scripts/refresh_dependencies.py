"""Refresh package bounds and both uv lockfiles from reviewed dependency pins."""

import json
import re
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path


def update_bounds(project: str, pins: str) -> str:
    """Keep the other TOML fields and comments intact, refusing unfamiliar pin formats."""
    bounds = []
    seen = set()
    for line in pins.splitlines():
        pin = line.partition("#")[0].strip()
        if not pin:
            continue
        if not re.fullmatch(r"[a-zA-Z0-9._-]+==[a-zA-Z0-9.+!-]+", pin):
            raise ValueError(f"Expected a direct name==version pin, found {pin!r}")
        name = re.sub(r"[-_.]+", "-", pin.partition("==")[0].lower())
        if name in seen:
            raise ValueError(f"Duplicate dependency {name}")
        seen.add(name)
        bounds.append(pin.replace("==", ">="))

    block = "dependencies = [\n" + "".join(f"    {json.dumps(dep)},\n" for dep in bounds) + "]"
    updated, count = re.subn(r"(?ms)^dependencies = \[\n.*?^\]", block, project)
    expected = tomllib.loads(project)
    expected["project"]["dependencies"] = bounds
    if not bounds or count != 1 or tomllib.loads(updated) != expected:
        raise ValueError("Check requirements.in and the [project] dependencies list before updating")
    return updated


def refresh(root: Path) -> None:
    """Reuse existing pins and publish the generated files only after both resolutions succeed."""
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("Dependency refresh requires uv. Install uv and make sure it is on PATH.")
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        for name in ("requirements.in", "requirements-dev.txt", "requirements.txt", "requirements-ci.txt"):
            shutil.copyfile(root / name, stage / name)
        with (root / "pyproject.toml").open(encoding="utf-8") as stream:
            project = stream.read()
            newline = "\r\n" if stream.newlines == "\r\n" else "\n"
        pins = (stage / "requirements.in").read_text(encoding="utf-8")
        (stage / "pyproject.toml").write_text(update_bounds(project, pins), encoding="utf-8", newline=newline)
        flags = ["--universal", "--only-binary=:all:", "--python-version", "3.12"]
        for args in (
            [*flags, "requirements.in", "-o", "requirements.txt"],
            [
                "--generate-hashes",
                *flags,
                "requirements.txt",
                "requirements-dev.txt",
                "-o",
                "requirements-ci.txt",
            ],
        ):
            subprocess.run([uv, "pip", "compile", *args], cwd=stage, check=True, stdout=subprocess.DEVNULL)
        for name in ("requirements.txt", "requirements-ci.txt", "pyproject.toml"):
            if (stage / name).read_bytes() != (root / name).read_bytes():
                (stage / name).replace(root / name)


if __name__ == "__main__":
    refresh(Path(__file__).resolve().parents[1])
