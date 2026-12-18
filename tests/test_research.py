"""Tests for the isolated research scripts. No personal data or model fits."""
import unittest
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import sys
import pandas as pd
import numpy as np
from bayespesissim.config import ROOT

sys.path.insert(0, str(ROOT / "src"))
from pesisresearch.metrics import binary, counts, paired, season_folds, verify_cutoffs
from pesisresearch.history import read_results, official_index
from pesisresearch.bankroll import describe
from pesisresearch.validation import event_diagnostics
from bayespesissim.betting.bankroll import settle


class ResearchTests(unittest.TestCase):
    def test_metrics_and_ties(self):
        r, c = binary([0, 1, 1, 0], [0.1, 0.9, 0.5, 0.5])
        self.assertAlmostEqual(r["auc"], 0.875)
        self.assertAlmostEqual(r["ece"], 0.05)
        self.assertAlmostEqual(r["brier"], 0.13)
        self.assertAlmostEqual(r["log_loss"], -np.log(0.45) / 2)
        self.assertEqual(c.n.sum(), 4)
        self.assertTrue(np.isnan(binary([0, 0], [0, 1])[0]["auc"]))
        for p in (1.01, np.nan, -1):
            with self.assertRaises(ValueError):
                binary([1], [p])

    def test_cutoffs_and_pairs(self):
        g = pd.DataFrame(
            dict(
                year=[2022, 2023, 2023],
                day=pd.to_datetime(["2022-01-01", "2023-01-01", "2023-01-01"]),
                result=[0, 1, 0],
                model=[0.5, 0.9, 0.1],
            )
        )
        _, train, test = next(season_folds(g, [2023]))
        self.assertEqual(len(train), 1)
        self.assertEqual(len(test), 2)
        verify_cutoffs(g.assign(cutoff_day=g.day))
        with self.assertRaises(ValueError):
            verify_cutoffs(g.assign(cutoff_day=g.day + pd.Timedelta(days=1)))
        d = paired(g, "model", "model", dict(seed=42, paired_samples=10))
        self.assertTrue(all(v == 0 for v in d.values()))

    def test_ledger(self):
        f = pd.DataFrame(dict(day=[1, 1, 2], odds_home=2.0, odds_away=2.0, result=[1, 0, 0]))
        bets, path = settle(f, np.full(3, 0.8), np.full(3, 0.2), 0.1, 0.05, 0.25, 1000)
        self.assertEqual(path.tolist(), [1000, 950])
        self.assertEqual(describe(bets, path, 1000)["losing_streak"], 2)
        empty, path = settle(f, np.full(3, 0.5), np.full(3, 0.5), 0.1, 0.05, 0.25, 1000)
        self.assertEqual(describe(empty, path, 1000)["bets"], 0)

    def test_events_use_previous_seasons(self):
        frames = {}

        class Fake:
            config = {"research": dict(evaluation_years=[2023], bins=10)}

            def source(self, p):
                return p

            def write(self, key, rows):
                frames[key] = pd.DataFrame(rows)

        a = pd.DataFrame(
            dict(
                s=list(range(24)) * 2,
                year=[2022] * 24 + [2023] * 24,
                date=pd.to_datetime(["2022-01-01"] * 24 + ["2023-01-01"] * 24),
                usable=True,
                t=24,
                slot=1,
                runs=[0] * 24 + [1] * 24,
            )
        )
        with patch("pandas.read_parquet", return_value=a):
            event_diagnostics(Fake())
        self.assertEqual(frames["event_joint"].unseen.tolist(), [24, 24])

    def test_missing_counts(self):
        row = counts(
            pd.DataFrame(dict(stat=["runs", "runs"], expected=[1, 2], observed=[2, np.nan]))
        ).iloc[0]
        self.assertEqual((row.n, row.missing, row.bias), (1, 1, -1))

    def test_duplicate_sources(self):
        class Fake:
            def source(self, p):
                return p

            def write(self, *args):
                pass

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.pickle"
            pd.to_pickle([[10, "2005-01-01", 1, 2, 1]] * 2, path)
            self.assertEqual(len(read_results(path)[10]), 2)
            records = pd.DataFrame(
                dict(
                    match_id=[10, 10],
                    player_id=[1, 2],
                    team_id=1,
                    original_number=1,
                    turns_at_bat=3,
                )
            )
            with patch("pandas.read_pickle", return_value=records):
                self.assertEqual(official_index(Path(tmp), Fake(), {10}, {1: 1, 2: 1}), {})
