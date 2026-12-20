"""Check third-out calibration, interrupted regulars and run-pair counters."""
import unittest
import numpy as np
from pesisresearch.conditional import turn
from pesisresearch.turns import adjust, initialize


class TurnTests(unittest.TestCase):
    def test_activation(self):
        tables = initialize([])
        self.assertEqual([p[0, 2] for p in tables.values()], [0, 1, 1, 1])
        self.assertEqual([p[0, 3] for p in tables.values()], [0, 0, 1, 1])

    def test_shrinkage(self):
        self.assertAlmostEqual(adjust(0.2, 0, 0, 35), 0)
        self.assertLess(adjust(0.2, 4, 10, 35), adjust(0.2, 40, 100, 35))
        self.assertAlmostEqual(adjust(0, 100, 100, 35), 1.6)

    def simulate(self, cursor=0, inning=0, skip=0, runs=0):
        b = np.ones((4, 261, 24, 125))
        b[:, :, 0, : 24 + 25 * runs] = 0
        p = np.zeros((13, 317))
        p[0, 3] = 1
        p[1:, 293:] = 1
        skip_table = np.ones((3, 9, 9))
        skip_table[:, :, :skip] = 0
        totals = np.zeros((12, 124))
        rate = np.ones((4, 261, 6))
        cdf = np.zeros((4, 261, 6, 125))
        score, next_slot = turn(
            b,
            np.zeros((192, 9, 3)),
            skip_table,
            np.zeros(12),
            cursor,
            0.0,
            (cdf, cdf, rate, rate),
            np.full((12, 6), -1.0),
            totals,
            4,
            False,
            False,
            inning,
            -1,
            True,
            p,
        )
        return next_slot, totals

    def test_resume_before_skip(self):
        pending, t = self.simulate(cursor=8)
        self.assertEqual(pending, -9)
        self.assertEqual(t[8, 123], 1)
        _, again = self.simulate(cursor=pending, inning=1, skip=2)
        self.assertEqual(again[8, 9], 1)

    def test_no_return_after_period(self):
        cursor, t = self.simulate(cursor=8, inning=3)
        self.assertEqual(cursor, 0)
        self.assertEqual(t[:, 123].sum(), 0)

    def test_pair_on_third_out(self):
        for runs in [1, 2, 4]:
            _, t = self.simulate(runs=runs)
            self.assertEqual(t[:, 120].sum(), int(runs >= 2))
            self.assertEqual(t[:, 119].sum(), 1)
            self.assertEqual(t[:, 73].sum(), runs)
