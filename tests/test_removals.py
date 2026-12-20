"""Regression tests for the isolated out and wound adjustments."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from pesisresearch.removals import wounds, mean_tilt, fit_removals, ACCEPT, WOUND, BOTH


class RemovalTests(unittest.TestCase):
    def test_wound_and_out(self):
        self.assertEqual(wounds("paloi|haavoittui", "12,13", 12), (1, 0, 0))
        self.assertEqual(wounds("haavoittui|haavoittui", "12,13", 12), (1, 1, 0))
        self.assertEqual(wounds("haavoittui", "12", 12), (0, 1, 0))

    def test_ambiguous(self):
        self.assertEqual(wounds("haavoittui|paloi", "12", 12), (0, 0, 1))
        self.assertEqual(wounds("haavoittui", "", 12), (0, 0, 1))

    def test_mean(self):
        p = np.array([0.5, 0.4, 0.1])
        x = np.arange(3)
        delta = mean_tilt(p, x, 80, 100)
        self.assertAlmostEqual(
            np.average(x, weights=p * np.exp(delta * x)), (80 + 60 * 0.6) / 160, places=6
        )
        self.assertEqual(mean_tilt(p, x, 0, 0), 0)

    @patch("pesisresearch.removals.tables")
    def test_isolation(self, prior):
        prior.return_value = ({"Pair": np.ones((13, 317))}, [])
        a = pd.DataFrame(
            [
                dict(
                    s=s,
                    year=2021,
                    usable=True,
                    left=k,
                    end="three_outs",
                    t=24 if k % 3 else s,
                    runs=0,
                    ambiguous=0,
                    wound=k % 3 == 0,
                    prior=0,
                    multi=k % 3 != 0 and s < 16,
                    max_play=1,
                    added=0 if k % 3 == 0 else 3 - s // 8,
                )
                for s in range(24)
                for k in range(1, 13)
            ]
        )
        p, _ = fit_removals(a, 2023)
        self.assertEqual(p["Pair"][0, 4], 0)
        self.assertEqual(p["Runner"][0, 4], 1)
        for k in [1, 7, 8, 9, 10, 11, 12]:
            np.testing.assert_array_equal(p["Accum"][k], p["Runner"][k])
        self.assertFalse(np.array_equal(p["Accum"][2:7], p["Runner"][2:7]))
        for v in p.values():
            self.assertTrue((v[1:, ACCEPT:WOUND] > 0).all())
            self.assertTrue((v[1:, BOTH:] <= v[1:, WOUND:BOTH]).all())
        single, _ = fit_removals(a, 2023, True)
        np.testing.assert_allclose(single["SinglePlay"][1:, ACCEPT:WOUND], 1)
