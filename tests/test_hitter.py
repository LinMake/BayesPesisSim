"""Regression checks for the competing-outcome hierarchy."""
import numpy as np
import unittest
import pandas as pd
from pesisresearch.hitter import actors, posterior, distribution, factors


class HitterTests(unittest.TestCase):
    def test_alignment(self):
        self.assertEqual(actors("laiton|paloi", "12", 12), (True, False, False))
        self.assertEqual(actors("paloi|haavoittui", "12,13", 13), (False, True, False))
        self.assertEqual(actors("paloi|eteni", "12,13", 13), (False, False, False))
        self.assertEqual(actors("paloi|haavoittui", "12", 13), (False, False, True))

    def test_partial_pooling(self):
        p, scale = posterior(
            np.array([[2], [100], [100], [0]]), np.array([2, 100, 0, 0]), np.array([0.5])
        )
        self.assertTrue(0.5 < p[0, 0] < p[1, 0] < 1)
        self.assertAlmostEqual(p[1, 0] + p[2, 0], 1)
        self.assertAlmostEqual(p[3, 0], 0.5)
        self.assertTrue(0.04 <= scale <= 0.7)

    def test_splits(self):
        p = np.array([[0.4, 0.7, 0.5], [0.4, 0.7, 0.9]])
        q = distribution(p)
        np.testing.assert_allclose(q.sum(axis=1), 1)
        np.testing.assert_array_equal(q[0, :2], q[1, :2])
        self.assertLess(q[1, 2], q[0, 2])

    def test_missing_and_incremental(self):
        bg = np.full((288, 3), 0.5)
        values = np.stack([bg.copy(), bg])
        values[0, :, 1] = 0.7
        ids = np.zeros((1, 2, 12))
        ids[0, 1, :] = 99
        mix = np.zeros((4, 24, 125, 4))
        mix[:, :, 0, 0] = 1
        mix[:, :, 1, 1] = 1
        args = (ids, pd.Index([0]), values, bg, mix)
        np.testing.assert_allclose(factors(*args, 1), 1)
        f = factors(*args, 2)
        np.testing.assert_allclose(f[:, 1], 1)
        self.assertTrue((f[:, 0, :, :, 1] < 1).all())
