"""Offline packaging checks. No network or real campaign data required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import prepare_orbit as build


class OrbitPackageTests(unittest.TestCase):
    def test_public_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "package"
            source = root / "snapshot"
            source.mkdir()
            (source / "LICENSE").write_text("fixture")
            (source / "test.csv").write_text("must never be copied")
            (source / "SHA256SUMS").write_text("")
            (source / "dev.csv").write_text("fixture")
            with patch.object(build, "verify"), patch.object(build, "private_snapshot") as private:
                build.assemble(package, source)
                private.assert_not_called()
            self.assertFalse(list(package.rglob("test.csv")))
            for stage in ("validation", "tests"):
                self.assertFalse((package / stage / "assets").exists())
            for path in ("src/scoring.py", "src/audit.py", "task/score_spec.json"):
                self.assertEqual((package / "environment" / path).read_bytes(),
                                 (build.ROOT / path).read_bytes())
            with self.assertRaises(ValueError):
                build.assemble(package, source)

    def test_refuses_checkout(self):
        with self.assertRaises(ValueError):
            build.assemble(build.ROOT / "orbit" / "generated")

    def test_failed_verification_leaves_no_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dev.csv").write_text("invalid")
            with self.assertRaises(ValueError):
                build.assemble(root / "package", root)
            self.assertFalse((root / "package").exists())
