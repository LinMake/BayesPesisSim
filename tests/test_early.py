"""Regression checks for the early batting contrasts."""
import unittest
import numpy as np
import pandas as pd
from pesisresearch.early import positions, skip_table, calibrate, WIDTH, ACCEPT, WOUND, SKIP


class EarlyTests(unittest.TestCase):
    def test_jokers_and_unknown_openers(self):
        a = pd.DataFrame(
            dict(
                game_id=1,
                period=0,
                turn=0,
                inning=[0, 0, 0, 0, 1, 1],
                slot=[10, 1, 11, 4, 7, 9],
                skip=[0, 0, 0, 2, 0, 1],
                mask=0,
            )
        )
        d = positions(a)
        self.assertEqual(list(d.order), [0, 1, 0, 1])
        self.assertEqual(list(d.cursor), [0, 1, 6, 7])
        self.assertEqual(list(d.known), [True, True, False, True])

    def test_skip_cdf(self):
        d = pd.DataFrame(dict(order=[0, 1, 2], outs=0, cursor=0, skip=[0, 2, 3], known=True))
        c = skip_table(d).reshape(3, 3, 9, 9)
        np.testing.assert_allclose(c[:, :, :, -1], 1)
        self.assertTrue((np.diff(c, axis=-1) >= 0).all())
        self.assertLess(c[1, 0, 0, 0], c[0, 0, 0, 0])

    def test_isolation_and_cutoff(self):
        d = pd.DataFrame(
            [
                dict(
                    year=2021,
                    order=r,
                    known=True,
                    cursor=0,
                    skip=0,
                    outs=s // 8,
                    usable=True,
                    left=8,
                    end="three_outs",
                    s=s,
                    ambiguous=0,
                    runs=0,
                    t=24 if r == 0 else s,
                    batter_wound=int(r == 2),
                    prior=0,
                    risk=r == 0,
                )
                for r in range(4)
                for s in range(24)
            ]
        )
        base = np.ones((13, WIDTH))
        base[0] = 0
        p, _ = calibrate(d, base, 2023)
        later = pd.concat([d, d.assign(year=2023, risk=True)])
        q, _ = calibrate(later, base, 2023)
        for key in p:
            np.testing.assert_array_equal(p[key], q[key])
        np.testing.assert_allclose(p["Runner"][:3, ACCEPT:WOUND], 1)
        np.testing.assert_allclose(p["FirstOut"][:3, ACCEPT + 1000 : WOUND], 1)
        self.assertFalse(np.array_equal(p["FirstOut"], p["Runner"]))
        self.assertFalse(np.array_equal(p["Batter"], p["FirstOut"]))
        np.testing.assert_array_equal(p["Batter"][:, ACCEPT:SKIP], p["Skip"][:, ACCEPT:SKIP])
        self.assertEqual(p["Skip"][0, 6], 1)
