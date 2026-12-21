"""Drive the match loop through deterministic fourth-inning score paths."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from pesisresearch import conditional
from pesisresearch.fourth_order import no_points, options


class TestFourthOrder(unittest.TestCase):
    def test_2024_qualification_and_unknown_phases(self):
        np.testing.assert_array_equal(no_points(pd.Series([1, 2, 3]), 2024), [False, True, True])
        for year, phase in [(2025, 3), (2024, 4), (2026, None)]:
            with self.assertRaises(ValueError):
                no_points(pd.Series([phase]), year)

    def schedule(self, arm, first_leader=0, playoff=False, deficit=0):
        calls = []
        period = -1

        def half(base, joker, skip, theta, cursor, shift, extra, probs, totals,
                 target, available, attempt, inning, need, rotation, *args):
            nonlocal period
            side = int(theta[0])
            if inning == 0 and (not calls or calls[-1][1] == 3):
                period += 1
            self.assertFalse(rotation)
            calls.append((period, inning, side, need))
            if inning == 0:
                if period == 0:
                    return (2 if side == first_leader else 0), 0
                return (deficit if side == 1 else 0), 0
            return 0, 0

        with patch.object(conditional, "turn", half):
            conditional.games.py_func(
                1, 2026, None, None, None, np.array([[[0], [1]]]),
                np.zeros((1, 2, 2)), np.ones(1), np.array([.5]), None,
                np.zeros((1, 2, 1)), **options(arm, np.array([playoff])))
        self.assertTrue(all(need == -1 for _, inning, _, need in calls if inning < 3))
        return [r for r in calls if r[1] == 3]

    def test_balance_and_skip_only(self):
        self.assertEqual([x[2] for x in self.schedule("TrackRun2")], [0, 1, 0, 1])
        self.assertEqual([x[2] for x in self.schedule("Balanced")], [0, 1, 1, 0])
        self.assertEqual(self.schedule("Omit", 1), [(0, 3, 0, -1), (1, 3, 1, -1), (1, 3, 0, -1)])

    def test_winning_and_clinching_targets(self):
        self.assertEqual(self.schedule("Chase", playoff=True)[1][-1], 3)
        self.assertEqual(self.schedule("Chase", playoff=True)[-1][-1], 1)
        self.assertEqual(self.schedule("Fourth")[-1][-1], 1)
        self.assertEqual(len(self.schedule("Fourth", playoff=True)), 3)
        self.assertEqual(self.schedule("FourthOpen", playoff=True, deficit=2)[-1][-1], 2)
        self.assertEqual(self.schedule("Fourth", first_leader=1, playoff=True)[-1][-1], 1)
