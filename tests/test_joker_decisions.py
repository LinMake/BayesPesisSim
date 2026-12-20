"""Availability is evaluated immediately before the historical appearance."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pesisresearch.joker_decisions import reconstruct, split_policy, personalize


class DecisionsTest(unittest.TestCase):
    def sample(self):
        return pd.DataFrame(
            dict(
                game_id=1,
                period=0,
                inning=[0] * 5 + [1] * 3,
                turn=0,
                appearance=[1, 2, 3, 4, 5, 1, 2, 3],
                slot=[1, 10, 12, 10, 2, 10, 4, 11],
                s=0,
            )
        )

    def test_prefix_and_reset(self):
        a = self.sample()
        result = reconstruct(a)
        self.assertEqual(result.used.tolist(), [0, 0, 1, 5, 5, 0, 1, 1])
        self.assertEqual(result.cursor.tolist(), [0, 1, 1, 1, 1, -1, -1, 4])
        self.assertEqual(
            result.eligible.tolist(), [True, True, True, False, False, False, False, True]
        )
        self.assertEqual(result.repeat.sum(), 1)
        pd.testing.assert_frame_equal(result.iloc[:3], reconstruct(a.iloc[:3]))

    def test_gap(self):
        with self.assertRaises(ValueError):
            reconstruct(self.sample().drop(index=1))

    def test_probabilities(self):
        a = reconstruct(self.sample())
        cdf = np.broadcast_to([0.1, 0.3, 0.5], (24, 9, 3))
        base, p, share, choice = split_policy(a[a.eligible], cdf)
        np.testing.assert_allclose(base[24, 1], [0.0, 0.2, 0.2])
        np.testing.assert_allclose(p[24, 1], (1 + 20 * 0.4) / 21)
        np.testing.assert_allclose((p * choice).sum(2), (p * share).sum(2))
        self.assertTrue((p[7 * 24 :] == 0).all())
        factors = pd.Series(
            [1.0, 2.0],
            index=pd.MultiIndex.from_tuples([(5, False), (5, True)], names=["player", "third"]),
        )
        z = personalize(choice, np.array([[5, 6, 7]]), factors)[0]
        np.testing.assert_allclose(z[0], choice[0])
        self.assertGreater(z[4, 0, 0], choice[4, 0, 0])
        for used in range(8):
            for i in range(3):
                if used & (1 << i):
                    self.assertTrue((z[used * 24 : (used + 1) * 24, :, i] == 0).all())
        np.testing.assert_allclose(z.sum(-1), choice.sum(-1))
