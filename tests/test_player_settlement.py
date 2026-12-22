"""Synthetic tests for the separate flat-stake research report."""
import importlib.util
from pathlib import Path
import unittest

import pandas as pd

spec = importlib.util.spec_from_file_location(
    "compare_batter", Path(__file__).resolve().parents[1] / "scripts" / "compare_batter.py"
)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


class FlatSettlementTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(dict(
            day=pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02"]),
            result=[1, 0, 0], odds_home=2., odds_away=2., model=[.65, .65, .25],
        ))

    def test_reset_and_complement(self):
        result = comparison.flat(self.rows, "model", .15, 1000)
        self.assertEqual(result["bets"], 3)
        self.assertEqual(result["turnover"], 150)
        self.assertEqual(result["final"], 1050)
        self.assertFalse(result["unfunded"])

    def test_no_borrowing_against_same_day_wins(self):
        self.assertTrue(comparison.flat(self.rows, "model", .15, 50)["unfunded"])

    def test_no_bets(self):
        result = comparison.flat(self.rows, "model", .55, 1000)
        self.assertEqual(result["bets"], 0)
        self.assertEqual(result["final"], 1000)
