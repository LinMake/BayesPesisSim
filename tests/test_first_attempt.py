import unittest

import numpy as np
import pandas as pd
from scipy.special import expit

from pesisresearch import joint_advance as joint
from pesisresearch.conditional import first_draw
from pesisresearch.first_attempt import Attempts, opportunities, probabilities
from unittest.mock import patch


class TestFirstAttempt(unittest.TestCase):
    def test_exact_mixture_and_original_mass(self):
        # Distinct destination bins for failure, success and no recorded attempt.
        intercept = np.ones((1, 1, 9, 125))
        slope = np.zeros_like(intercept)
        intercept[0, 0, 0, :2] = 0.6
        slope[0, 0, 0, 0] = -0.6
        intercept[0, 0, 6, :2] = 0
        c = np.full((1, 1, 3), 0.6)
        for a in [-1, 0, 0.25, 0.6, 1]:
            for q in [0, 0.2, 1]:
                draws = [first_draw((intercept, slope, c, c), 0, 0, 0, q, i, a)
                         for i in (np.arange(100) + 0.5) / 100]
                p = a if a >= 0 else 0.6
                np.testing.assert_allclose(np.bincount(draws, minlength=3),
                                           np.array([p * (1-q), p * q, 1-p]) * 100)

    def test_table_matches_direct_prediction(self):
        ids = np.arange(24).reshape(1, 2, 12)
        arms = np.array([[25, 26]])
        coef = dict(ctx=pd.Series(np.arange(36) / 100), batter=pd.Series({5: 0.3}),
                    runner=pd.Series({1: -0.4}), pitcher=pd.Series({25: 0.1}))
        model = dict(intercept=-0.2, fields=joint.FIELDS[:3], coef=coef)
        result = probabilities(model, ids, arms)
        for outs in range(3):
            ctx = (12 * outs + 5) / 100
            self.assertAlmostEqual(result[0, 0, 5, 13 * outs + 1], expit(ctx - 0.2))
            self.assertAlmostEqual(result[0, 0, 5, 13 * outs + 12], expit(ctx + 0.2))
            self.assertAlmostEqual(result[0, 1, 5, 13 * outs + 12], expit(ctx - 0.2))

    def test_unchanged_second_and_no_duplicate_first_tilt(self):
        d = Attempts.__new__(Attempts)
        ref = np.full((1, 2, 3, 12, 13), 0.2)
        with patch("pesisresearch.joint_matches.JointMatches.matchup_table", return_value=ref):
            m = d.matchup_table("SuccessOnly")
        np.testing.assert_array_equal(m[:, :, 1:, :, :13], ref[:, :, 1:])
        self.assertTrue((m[:, :, 0, :, :13] == 0).all())
        self.assertTrue((m[:, :, 0, :, 52:] == -1).all())
        np.testing.assert_allclose(m[:, :, 0, :, 13:52], -np.exp(-0.2))

    def test_tag_semantics(self):
        frame = pd.DataFrame({key: [1, 2, 3] for key in joint.KEYS + joint.FIELDS})
        frame = frame.assign(period=[0, 1, 2], slot=5, outs=2, label=[0, 2, 1],
                             confirmed=[True, False, True])
        self.assertEqual(opportunities(frame).outcome.tolist(), [1, 0])
        with self.assertRaises(ValueError):
            opportunities(frame.assign(confirmed=True))
