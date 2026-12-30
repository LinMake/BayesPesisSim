"""Regression checks for the frozen M3a-U comparison."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from pesisresearch import runner_uncertainty_study as driver
from pesisresearch.common import digest


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        patched = patch.object(driver.study, "ROOT", root)
        patched.start()
        self.addCleanup(patched.stop)
        self.name = "RunnerFinish3_fixture"
        self.path = root / self.name / "manifest.json"
        self.path.parent.mkdir()
        self.path.write_text("{}")
        self.pins = {self.name: {"stream": 3, "manifest_sha256": digest(self.path)}}
        self.child = {"inputs": {str(self.path): digest(self.path)}}

    def test_parent_chain(self):
        folder = driver._parent(Mock(), self.pins, 3, self.name, self.child)
        self.assertEqual(folder, self.path.parent)
        with self.assertRaisesRegex(ValueError, "parent or stream"):
            driver._parent(Mock(), self.pins, 3, "RunnerFinish0_fixture", self.child)

    def test_manifest_mismatch(self):
        self.path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed frozen"):
            driver._parent(Mock(), self.pins, 3, self.name, self.child)

    def test_missing_stale_or_extra_parent(self):
        for inputs in ({}, {str(self.path): "wrong"},
                       {**self.child["inputs"], "RunnerFinish0_fake/manifest.json": "other"}):
            with self.assertRaisesRegex(ValueError, "recorded parent"):
                driver._parent(Mock(), self.pins, 3, self.name, {"inputs": inputs})

    def test_source_mismatch(self):
        files = {path.relative_to(driver.ROOT).as_posix(): digest(path)
                 for path in (driver.ROOT / "src/pesisresearch").glob("*.py")}
        self.assertEqual(driver._code({"code": files}), files)
        for module in ("runner_uncertainty", "runner_uncertainty_study", "scoring_uncertainty"):
            key = f"src/pesisresearch/{module}.py"
            with self.assertRaisesRegex(ValueError, "code fingerprint"):
                driver._code({"code": {**files, key: "different"}})

    def test_require_prices(self):
        with patch.object(driver, "ROOT", self.path.parent):
            self.assertFalse(driver._prices(False).exists())
            with self.assertRaisesRegex(ValueError, "Missing"):
                driver._prices(True)

