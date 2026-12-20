"""Deterministic stopping paths, including scarce joker choices."""
import unittest
import numpy as np
from pesisresearch.conditional import chase_target, last_joker, turn


class StoppingTests(unittest.TestCase):
    def test_reply(self):
        for playoff in (True, False):
            self.assertEqual(chase_target(-2, 0, playoff), 0)
            self.assertEqual(chase_target(0, -1, playoff), 1)
            self.assertEqual(chase_target(2, 0, playoff), 3)
        self.assertEqual(chase_target(0, 1, True), 0)
        self.assertEqual(chase_target(0, 1, False), 1)
        self.assertEqual(chase_target(2, 1, True), 2)

    def test_last_joker(self):
        self.assertEqual(last_joker(np.zeros(3), 5, 0.2), 1)
        self.assertEqual(last_joker(np.array([0.5, 0.5, 0.75]), 1, 0.1), 2)
        with self.assertRaises(ValueError):
            last_joker(np.zeros(3), 7, 0.4)

    def play(self, first, need=-1, skip=0):
        base = np.ones((4, 261, 24, 125))
        base[:, :, 0, :first] = 0
        # State 8 remains live indefinitely without a stopping rule.
        base[:, :, 8, :8] = 0
        cdf = np.zeros((4, 261, 6, 125))
        rate = np.ones((4, 261, 6))
        totals = np.zeros((12, 116))
        skips = np.ones((3, 9, 9))
        skips[:, :, :skip] = 0
        runs, cursor = turn(
            base,
            np.zeros((192, 9, 3)),
            skips,
            np.zeros(12),
            0,
            0.0,
            (cdf, cdf, rate, rate),
            np.full((12, 6), -1.0),
            totals,
            4,
            False,
            False,
            3,
            need,
            True,
        )
        return runs, cursor, totals

    def test_winning_play_keeps_all_runs(self):
        runs, _, t = self.play(3 * 25 + 8, need=2)
        self.assertEqual(runs, 3)
        self.assertEqual(t[:, 60].sum(), 1)
        self.assertEqual(t[3, 114], 1)
        self.assertEqual(t[3, 69], 1)

    def test_two_runs_extend_one_rotation(self):
        for runs in (0, 1, 2, 3):
            _, cursor, t = self.play(runs * 25 + 8)
            self.assertEqual(t[:, 60].sum(), 12 + int(runs >= 2))
            self.assertEqual(cursor, int(runs >= 2))
            self.assertEqual(t[3, 115], 1)
            np.testing.assert_array_equal(t[9:, 60], np.ones(3))

    def test_skipped_regulars_consume_slots(self):
        _, _, t = self.play(8, skip=8)
        self.assertEqual(t[:, 60].sum(), 4)
        self.assertEqual(t[8, 60], 1)

    def test_third_out_before_rotation(self):
        _, _, t = self.play(24)
        self.assertEqual(t[:, 60].sum(), 1)
        self.assertEqual(t[3, 115], 0)
