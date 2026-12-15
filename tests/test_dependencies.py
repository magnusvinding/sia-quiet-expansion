"""Exercise dependency updates without contacting a package index."""

import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.refresh_dependencies import refresh, update_bounds

PROJECT = '[project]\nname = "example"\ndependencies = [\n    "numpy>=2.2",\n]\n'


class DependencyTests(unittest.TestCase):
    def test_missing_uv_reports_a_setup_error_before_staging(self):
        with tempfile.TemporaryDirectory() as temp, patch("shutil.which", return_value=None):
            root = Path(temp)
            with self.assertRaisesRegex(SystemExit, "requires uv.*PATH"):
                refresh(root)
            self.assertEqual(list(root.iterdir()), [])

    def test_updated_bounds_keep_the_checkout_line_endings(self):
        for newline in ("\n", "\r\n"):
            with self.subTest(newline=newline), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                project = root / "pyproject.toml"
                project.write_text(PROJECT, encoding="utf-8", newline=newline)
                (root / "requirements.in").write_text("numpy==2.3.5\n", encoding="utf-8")
                for name in ("requirements-dev.txt", "requirements.txt", "requirements-ci.txt"):
                    (root / name).touch()
                with patch("shutil.which", return_value="uv"), patch("subprocess.run"):
                    refresh(root)
                expected = PROJECT.replace("numpy>=2.2", "numpy>=2.3.5").replace("\n", newline)
                self.assertEqual(project.read_bytes(), expected.encode("utf-8"))

    def test_only_direct_bounds_change(self):
        updated = update_bounds(PROJECT, "numpy==2.3.5\n# plotting\nPillow==13.0.0\n")
        self.assertEqual(
            tomllib.loads(updated)["project"],
            {"name": "example", "dependencies": ["numpy>=2.3.5", "Pillow>=13.0.0"]},
        )
        for pins in ("", "numpy>=2", "numpy==2\nNumPy==3", "-r other.txt"):
            with self.subTest(pins=pins), self.assertRaises(ValueError):
                update_bounds(PROJECT, pins)

    def test_second_resolution_failure_preserves_both_lockfiles_and_bounds(self):
        originals = {
            "pyproject.toml": PROJECT,
            "requirements.in": "numpy==2.3.5\n",
            "requirements-dev.txt": "ruff==0.17.7\n",
            "requirements.txt": "numpy==2.2\n",
            "requirements-ci.txt": "previous hashes\n",
        }

        def compile_lockfile(args, *, cwd, **kwargs):
            (cwd / args[-1]).write_text("new pins\n", encoding="utf-8")
            if "--generate-hashes" in args:
                raise subprocess.CalledProcessError(1, args)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, content in originals.items():
                (root / name).write_text(content, encoding="utf-8")
            with (
                patch("shutil.which", return_value="uv"),
                patch("subprocess.run", side_effect=compile_lockfile),
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    refresh(root)
            self.assertEqual({p.name: p.read_text(encoding="utf-8") for p in root.iterdir()}, originals)
