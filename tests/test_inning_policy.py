import unittest

import numpy as np
import pandas as pd

from pesisresearch.conditional import inning_choice, out_accept, sequence_band
from pesisresearch.inning_policy import annotate, joker_weights, out_weights, skip_cdf


class TestInningPolicy(unittest.TestCase):
    def setUp(self):
        self.rows = annotate(pd.DataFrame(dict(
            game_id=1, period=0, inning=0, turn=0, appearance=range(1, 7),
            slot=[1, 10, 3, 5, 11, 6], s=[0, 0, 8, 9, 8, 8], t=[0, 8, 9, 8, 8, 24],
            made=[0, 1, 0, 0, 0, 2], usable=True)))

    def test_jumps_exclude_openers_jokers_and_occupied_bases(self):
        self.assertEqual(self.rows.skip_seen.tolist(), [False, False, True, False, False, True])
        self.assertEqual(self.rows.skipped.sum(), 1)
        base = np.ones((4, 3, 9, 9))
        table = skip_cdf(self.rows, base)
        self.assertAlmostEqual(table[0, 1, 1, 0], 30 / 31)
        np.testing.assert_equal(table[1:], base[1:])
        np.testing.assert_equal(table[..., -1], 1)

    def test_first_out_and_bands(self):
        self.assertEqual(self.rows.first_out.sum(), 1)
        self.assertEqual([sequence_band(i) for i in range(7)], [0, 1, 2, 3, 3, 3, 4])
        weights = out_weights(self.rows)
        self.assertTrue(((weights > 0) & (weights <= 1)).all())
        self.assertLess(out_accept((weights,), 0, 0, 0, 0, 8), 1)
        self.assertEqual(out_accept((weights,), 1, 0, 0, 0, 8), 1)
        np.testing.assert_equal(weights[4], 1)

    def test_joker_timing_and_share_are_separate(self):
        row = np.array([.1, .1, .4])
        ones = np.ones(3)
        self.assertEqual(inning_choice(row, 1., ones, .1), 2)
        self.assertEqual(inning_choice(row, 1., ones, .41), 3)
        self.assertEqual(inning_choice(row, 2., ones, .41), 2)
        share = np.array([4., 10., 1.])
        self.assertEqual(inning_choice(row, 1., share, .15), 0)
        self.assertEqual(inning_choice(row, 1., share, .41), 3)
        timing, mix = joker_weights(self.rows)
        np.testing.assert_allclose(timing[1:], 1)
        np.testing.assert_allclose(mix[1:], 1)
