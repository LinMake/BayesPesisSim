import numpy as np
import pandas as pd
import unittest
from pesisresearch.conditional import next_owners, advance_accept
from pesisresearch.reach_decay import discounted


class MatchupTests(unittest.TestCase):
    def test_flow(self):
        ids = np.array([4, 8, 2])

        def move(mask, dest):
            return next_owners(mask, dest, 7, ids, np.empty_like(ids)).tolist()

        assert move(0, 1) == [7, 12, 12]
        assert move(1, 6) == [12, 7, 4]
        assert move(2, 5) == [7, 12, 8]
        assert move(1, 1) == [12, 12, 12]
        assert move(1, 26) == [12] * 3
        assert move(4, 24) == [12] * 3

    def test_odds_multiplier(self):
        for mask, dest in [(1, 2), (2, 4), (4, 25)]:
            for delta in [-0.5, 0, 0.5]:
                self.assertAlmostEqual(
                    advance_accept(delta, mask, dest) / advance_accept(delta, mask, 24),
                    np.exp(delta),
                )

    def test_history(self):
        frame = pd.DataFrame(dict(year=[2021, 2022], batter=[1, 1], context=[1, 1], reach=[0, 1]))
        bg = np.full((288, 3), 0.5)
        p, _ = discounted(frame, pd.Index([1]), bg, 2023, 1)
        assert p[0, 1] > 0.5 and np.all(p[-1] == 0.5)
        with self.assertRaises(ValueError):
            discounted(frame, pd.Index([1]), bg, 2022, 1)
