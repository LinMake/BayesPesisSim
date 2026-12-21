import unittest

import numpy as np
import pandas as pd
from pesisresearch.reach_rotation import annotate, adjusted, opening_cdf, slot_offsets


class ReachOrderTests(unittest.TestCase):
    def test_does_not_cross_sides_periods_or_missing_innings(self):
        d = pd.DataFrame(dict(game_id=1, home=[True]*7+[False], period=[0]*6+[1,0],
                              inning=[0,0,1,1,1,3,0,1], appearance=[1,2,1,2,3,1,1,1],
                              slot=[9,11,9,1,2,3,4,5]))
        a = annotate(d.sample(frac=1, random_state=42))
        # Last regular was 9. Reopening with 9 is offset 8 from slot 1.
        self.assertEqual(a["shift"].dropna().to_dict(), {2: 8})
        self.assertEqual(a.loc[2, "cursor"], 0)
        self.assertTrue(a.loc[2, "opener"])

    def test_opener_shrinkage_and_wraparound(self):
        d = pd.DataFrame(dict(inning=[1]*20, cursor=8, shift=1))
        skip = np.ones((3, 9, 9))
        pooled = opening_cdf(d, skip, False)
        split = opening_cdf(d, skip, True)
        np.testing.assert_array_equal(split[:3], skip)
        self.assertAlmostEqual(pooled[3,8,0], .5)
        self.assertAlmostEqual(split[3,8,0], .375)
        self.assertAlmostEqual(split[4,8,0], .5)
        self.assertTrue((np.diff(split, axis=-1) >= 0).all())
        self.assertTrue((split[..., -1] == 1).all())

    def test_reach_isolated_to_empty_starts(self):
        old = np.ones((2, 2, 12, 24, 125), dtype=np.float32)
        old[..., 0, 1] = .25
        offsets = np.zeros((12, 3))
        offsets[1, 0] = np.log(2)
        new = adjusted(old, offsets, True)
        np.testing.assert_array_equal(old[..., 1:, :], new[..., 1:, :])
        self.assertAlmostEqual(new[0,0,1,0,1] / new[0,0,1,0,0], 1)
        self.assertAlmostEqual(new[0,0,2,0,1] / new[0,0,2,0,0], .5)
        self.assertEqual(old[0,0,1,0,1], .25)
        self.assertEqual(new[0,0,1,0,24], new[0,0,1,0,0])

    def test_slot_prior_and_occupied_exclusion(self):
        d = pd.DataFrame(dict(slot=[1, 2, 3], usable=True, mask=[0, 0, 1], outs=0, t=[1, 0, 1]))
        delta = slot_offsets(d)
        self.assertGreater(delta[0,0], 0)
        self.assertLess(delta[1,0], 0)
        np.testing.assert_allclose(delta[2:], 0)
