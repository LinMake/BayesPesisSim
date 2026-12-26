"""Regression tests for the issue 30 comparison lineage."""
import json
from pathlib import Path
import tempfile
import unittest

from pesisresearch.common import digest
from pesisresearch.comparison_inputs import check_ledger, parent, verified


class LineageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.original = self.root / "FinishStudy0_a"
        self.original.mkdir()
        outputs = {}
        self.child = {"inputs": {}}
        for year in range(2023, 2027):
            p = self.original / f"{year}_FinishContext.csv"
            p.write_text("original")
            outputs[p.name] = digest(p)
            self.child["inputs"][str(p)] = digest(p)
        (self.original / "manifest.json").write_text(json.dumps({"outputs": outputs}))

    def resolve(self):
        return parent(self.root, self.child, "FinishStudy0", "FinishContext")

    def test_later_completed_snapshot_cannot_change_parent(self):
        other = self.root / "FinishStudy0_z"
        other.mkdir()
        (other / "manifest.json").write_text("{}")
        self.assertEqual(self.resolve(), self.original)

    def test_changed_parent_output(self):
        (self.original / "2024_FinishContext.csv").write_text("different")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.resolve()

    def test_mixed_annual_inputs(self):
        key, value = self.child["inputs"].popitem()
        self.child["inputs"][key.replace("Study0_a", "Study0_b")] = value
        with self.assertRaisesRegex(ValueError, "Mixed"):
            self.resolve()

    def test_odds_and_stakes(self):
        cfg = {"research": {"priced_years": [2025, 2026]}, "betting": {"caps": [0.05]}}
        odds = self.root / "odds.csv"
        odds.write_text("price")
        meta = {"inputs": {str(odds): digest(odds)}, "config": cfg}
        check_ledger(meta, cfg, digest(odds))
        with self.assertRaisesRegex(ValueError, "staking"):
            check_ledger(meta, dict(cfg, betting={"caps": [0.1]}), digest(odds))
        odds.write_text("changed")
        with self.assertRaisesRegex(ValueError, "odds"):
            check_ledger(meta, cfg, digest(odds))

    def test_frozen_structure_ignores_rerun_and_detects_tampering(self):
        data = self.root / "stream_structure.csv"
        data.write_text("frozen")
        meta = {"outputs": {data.name: digest(data)}}
        (self.root / "RunnerFinish0_new").mkdir()
        self.assertEqual(verified(self.root, meta, data.name).read_text(), "frozen")
        data.write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            verified(self.root, meta, data.name)
