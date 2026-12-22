import unittest

import numpy as np
import pandas as pd
from pesisresearch.conditional import debit_jump, after_pair, turn
from pesisresearch.order_clock import replay


def sequence(slots, scores):
    return replay(pd.DataFrame(dict(game_id=1, year=2025, period=0, inning=0, turn=0,
                                    appearance=range(1,len(slots)+1), slot=slots,
                                    runs=scores, s=0, t=0, made=0, outs=0, end="")))


class ClockTests(unittest.TestCase):
    def test_forced_jokers_are_recorded_after_selection(self):
        # Two runs on the opener, then an endless live state. Only the
        # refreshed nine regular positions and three unused jokers can end it.
        base = np.ones((4, 261, 24, 125))
        base[:, :, 0, :58] = 0
        base[:, :, 8, :8] = 0
        cdf = np.zeros((4, 261, 6, 125))
        rate = np.ones((4, 261, 6))
        skip = np.ones((3, 9, 9))
        policy = (np.ones((5, 4, 24, 2)), np.ones((4, 3, 9, 9)),
                  np.ones((150, 8, 1)), np.ones((150, 8, 1, 3)))
        totals = np.zeros((12, 1983))
        runs, _ = turn(base, np.zeros((192, 9, 3)), skip, np.zeros(12), 0, 0.,
                       (cdf, cdf, rate, rate), np.full((12, 6), -1.), totals,
                       target=4, inning=0, rotation=True, inning_policy=policy, clock=6)
        self.assertEqual(runs, 2)
        actions = totals[:, 355:1955].reshape(4, 150, 8, 4)
        np.testing.assert_array_equal(actions.sum((0,1,2)), [10,1,1,1])
        np.testing.assert_array_equal(totals[:, 1955:1962].sum(0), [13,3,0,1,1,0,1])

    def test_skip_is_anchored_and_bounded(self):
        self.assertEqual(debit_jump(5, 9, 6, False), (6,9))
        self.assertEqual(debit_jump(4, 3, 5, True), (5,3))
        self.assertEqual(debit_jump(5, 3, 5, True), (2,1))
        d = sequence([10, 7, 11, 1], [0]*4)
        self.assertEqual(d.skipped_slots.tolist(), [0,0,0,2])
        self.assertEqual(d.after.tolist(), [9,8,8,5])

    def test_pair_on_last_joker(self):
        d = sequence(list(range(1,13))+[1], [0]*11+[2,0])
        self.assertEqual(d.rescued.sum(), 1)
        self.assertEqual(d.before.iloc[-1], 9)
        self.assertEqual(d.joker_pairs.sum(), 1)
        self.assertEqual(d.exhausted.sum(), 0)
        self.assertEqual(after_pair(6,0,1,2), 9)
        self.assertEqual(after_pair(6,2,2,3), 2)
        self.assertEqual(after_pair(6,1,3,6), 9)
        self.assertGreater(after_pair(5,1,3,6), 150)

    def test_repeated_joker_stays_used_across_extension(self):
        d = sequence([10,1,10,2], [0,2,0,0])
        self.assertEqual(d.clean.tolist(), [True,True,False,False])
        self.assertEqual(d.before.iloc[-1], 9)

    def test_invalid_regular_is_retained(self):
        d = sequence(list(range(1,10))+[1], [0]*10)
        self.assertEqual(d.after.iloc[-1], -1)
        self.assertFalse(d.clean.iloc[-1])
