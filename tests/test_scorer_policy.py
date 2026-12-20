"""Controls for scorer choice and regulation-only counting."""
import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pesisresearch.scorer_policy import stages, offset, tilt
from pesisresearch.conditional import turn


class ScorerPolicyTests(unittest.TestCase):
    def test_isolated_changes(self):
        state = np.arange(24)[:, None]
        p = np.tile([0.0, 0.1, 0.2], (24, 1))
        policy = dict(
            stages(
                p,
                state,
                np.array([False, True, False]),
                [0.5, 0.1, 0.2, 0.3, -0.4, 0.4, 0.3, -0.5, 0.3],
            )
        )
        for name, x in policy.items():
            self.assertTrue(np.all(x >= 0))
            self.assertTrue(np.all(x.sum(1) <= 1))
            self.assertTrue(np.all(x[:, 0] == 0))
        occupied = (state.ravel() & 4) > 0
        lone = state.ravel() % 8 == 4
        np.testing.assert_array_equal(policy["Outs"][~occupied], p[~occupied])
        np.testing.assert_array_equal(policy["Save"][occupied], policy["Outs"][occupied])
        np.testing.assert_allclose(policy["Leader"].sum(1), policy["Save"].sum(1))
        np.testing.assert_array_equal(policy["LonePick"][~lone], policy["Slot10"][~lone])
        np.testing.assert_allclose(policy["LonePick"].sum(1), policy["LoneCall"].sum(1))
        self.assertGreater(policy["Leader"][4, 1], policy["Save"][4, 1])
        self.assertLess(policy["Save"][0, 1], p[0, 1])

    def test_fit(self):
        self.assertEqual(offset(np.array([]), np.array([])), 0.0)
        d = offset(np.full(20, 0.5), np.ones(20))
        self.assertGreater(d, 0.0)
        np.testing.assert_allclose(tilt(np.array([0.0, 1.0]), d), [0.0, 1.0])

    def test_histogram_counts_only_regulation(self):
        base = np.ones((4, 261, 24, 125))
        base[:, :, 0, :4] = 0
        base[:, :, 4, :49] = 0
        rate = np.ones((4, 261, 6))
        cdf = np.zeros((4, 261, 6, 125))
        for inning in [0, 4]:
            totals = np.zeros((12, 114))
            runs, _ = turn(
                base,
                np.zeros((24, 9, 3)),
                np.zeros((3, 9, 9)),
                np.zeros(12),
                0,
                0.0,
                (cdf, cdf, rate, rate),
                np.full((12, 6), -1.0),
                totals,
                4,
                False,
                False,
                inning,
            )
            self.assertEqual(runs, 1)
            self.assertEqual(totals[:, 9:33].sum(), 2 if inning == 0 else 0)
            self.assertEqual(totals[0, 67], int(inning == 0))
            self.assertEqual(totals[0, 63], int(inning == 0))
