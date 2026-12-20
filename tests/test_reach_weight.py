"""Check component isolation and the joint transition sampler."""
import unittest
from unittest.mock import patch
import pandas as pd
import numpy as np
from bayespesissim.bayesian import posterior
from pesisresearch.reach_weight import blend, Experiment, RUNNER
from types import SimpleNamespace
from pesisresearch.conditional import turn


class ReachWeightTests(unittest.TestCase):
    @patch("pesisresearch.reach_weight.tag", return_value="regulation")
    @patch("pesisresearch.reach_weight.annotate")
    @patch("pesisresearch.reach_weight.replay")
    @patch("pesisresearch.reach_weight.Hitters.rates", return_value={})
    def test_joker_history_is_preserved(self, *mocks):
        trial = object.__new__(Experiment)
        trial.raw = "all periods"
        trial.data = trial.out = None
        trial.rates(SimpleNamespace(config={"research": {}}), RUNNER, None, None)
        self.assertEqual(trial.raw, "all periods")
        self.assertEqual(trial.regulation, "regulation")

    def test_scale_only_batter(self):
        theta = np.arange(26, dtype=float).reshape(1, 2, 13)
        original = theta.copy()
        batter = np.full((1, 2, 12), 2.0)
        for w in [0, 0.25, 0.5, 0.75, 1]:
            result = blend(theta, batter, w)
            np.testing.assert_allclose(result[:, :, :12], original[:, :, :12] - 2 + 2 * w)
            np.testing.assert_array_equal(result[:, :, 12], original[:, :, 12])
            np.testing.assert_array_equal(theta, original)
        with self.assertRaises(ValueError):
            blend(theta, batter, -0.01)

    @patch.object(posterior, "settings", return_value={"first_prediction": 2023})
    @patch.object(posterior, "matches")
    def test_extract_batter(self, matches, settings):
        matches.return_value = pd.DataFrame({"day": [pd.Timestamp("2022-01-01")]})
        a = pd.DataFrame(
            dict(
                date=pd.Timestamp("2022-01-01"),
                batter=[1, 2],
                team=1,
                value=[1.0, -1.0],
                var=1.0,
                w=1.0,
            )
        )
        z = pd.DataFrame(
            dict(
                game_id=7,
                date=pd.Timestamp("2023-01-01"),
                season=2023,
                team=1,
                side=np.repeat([1, 0], 12),
                batter=np.tile([1, 2], 12),
                w=1 / 12,
            )
        )
        bat = []
        full = []
        posterior.fit(a, z, {"team": 10, "batter": 2}, 365, players_out=full, batter_out=bat)
        np.testing.assert_allclose(bat, full, atol=1e-10)
        self.assertGreater(bat[0][2], 0)
        self.assertLess(bat[0][3], 0)

    def test_both_factors_on_retry(self):
        # Three equally likely destinations at the opener. Pressure excludes
        # zero runs and the batter excludes one run. Only two runs can survive.
        b = np.ones((4, 261, 24, 125))
        b[:, :, 0, :24] = 0
        b[:, :, 0, 24:49] = 1 / 3
        b[:, :, 0, 49:74] = 2 / 3
        p = np.zeros((13, 5))
        p[1:, 4] = 1
        p[1:, 3] = 1
        skill = np.ones((12, 24, 125))
        skill[:, :, 49] = 0
        totals = np.zeros((12, 116))
        rate = np.ones((4, 261, 6))
        cdf = np.zeros((4, 261, 6, 125))
        for _ in range(50):
            runs, _ = turn(
                b,
                np.zeros((24, 9, 3)),
                np.ones((3, 9, 9)),
                np.zeros(12),
                0,
                0.0,
                (cdf, cdf, rate, rate),
                np.full((12, 6), -1.0),
                totals,
                4,
                False,
                False,
                0,
                -1,
                True,
                p,
                skill,
            )
            self.assertEqual(runs, 2)
