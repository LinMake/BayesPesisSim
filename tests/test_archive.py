"""Run with the reference archive and default model after steps 01 through 04."""
import unittest
import pandas as pd
import numpy as np
from bayespesissim.config import MODEL, REPLAY, matches
from bayespesissim.evaluation.rolling import metrics


@unittest.skipUnless((MODEL / "predictions.csv").exists(), "Historical data are optional")
class ArchiveTests(unittest.TestCase):
    def test_archive(self):
        games = matches()
        self.assertEqual(len(games), 1351)
        self.assertTrue(games[["score_ok", "winner_ok", "teams_ok"]].values.all())
        fit = pd.read_csv(MODEL / "joint_season.csv").set_index("game_id")
        self.assertTrue((fit.cutoff <= (games.loc[fit.index].day - games.day.min()).dt.days).all())

    def test_forecasts(self):
        pred = pd.read_csv(MODEL / "predictions.csv").set_index("game_id")
        self.assertEqual(len(pred), 900)
        test = pred[pred.year >= 2025]
        for name, expected, tolerance in [
            ("joint", 0.53828549, 0.00001),
            ("roles", 0.53663, 0.012),
        ]:
            p = test[name].clip(1e-8, 1 - 1e-8)
            loss = -np.log(np.where(test.result, p, 1 - p)).mean()
            self.assertAlmostEqual(loss, expected, delta=tolerance)
