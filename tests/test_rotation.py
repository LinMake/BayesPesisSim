"""Check the replay clock and isolated transition weights."""
import unittest
import numpy as np
import pandas as pd
from pesisresearch.rotation import replay, weights


def sample(slots, runs=None):
    return pd.DataFrame(
        dict(
            game_id=1,
            period=0,
            inning=0,
            turn=0,
            slot=slots,
            runs=runs if runs is not None else np.zeros(len(slots), int),
        )
    )


class RotationTests(unittest.TestCase):
    def test_consumption(self):
        a = replay(sample([1, 4, 10, 5, 11, 6, 7, 8, 9, 12]))
        self.assertEqual(list(a.left), [12, 9, 8, 7, 6, 5, 4, 3, 2, 1])
        self.assertEqual(a.stop.sum(), 1)
        self.assertTrue(a.stop.iloc[-1])

    def test_reset_after_pair(self):
        a = replay(sample([1, 10, 2, 11, 3], [0, 1, 0, 1, 0]))
        self.assertEqual(list(a.left), [12, 11, 10, 9, 10])
        self.assertEqual(
            list(a.left), list(replay(sample([1, 10, 2, 11, 3], [0, 1, 0, 1, 4])).left)
        )

    def test_new_half(self):
        x = sample([1, 10, 5, 6])
        x.loc[2:, "inning"] = 1
        self.assertEqual(list(replay(x).left), [12, 11, 12, 11])

    def test_bands(self):
        rows = [
            dict(lo=1, hi=1, out=np.log(2), joint_out=np.log(2), joint_score=np.log(3)),
            dict(lo=2, hi=12, out=-1, joint_out=-1, joint_score=1),
        ]
        self.assertFalse(weights("Playoff", rows).any())
        last = weights("Last", rows)
        np.testing.assert_allclose(last[1], [0.5, 0.5, 1, 1, 1])
        self.assertFalse(last[2:].any())
        np.testing.assert_allclose(weights("Scoring", rows)[1, :4], np.array([1, 3, 2, 6]) / 6)
        self.assertTrue(np.all(weights("Depth", rows)[1:, 4] == 1))
        opening = weights("Opening", rows)
        self.assertEqual(opening[0, 0], 1)
        np.testing.assert_array_equal(opening[1:], weights("Scoring", rows)[1:])
        anchor = weights("Anchor", rows)
        np.testing.assert_array_equal(anchor[0, :2], [0, 1])
        np.testing.assert_array_equal(anchor[1:], weights("Scoring", rows)[1:])
