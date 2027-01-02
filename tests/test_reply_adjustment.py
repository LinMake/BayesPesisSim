import unittest
from dataclasses import replace

import numpy as np

from pesisresearch import reply_adjustment as a
from pesisresearch.conditional import first_draw
from test_reply_pooling import example, rp, rt

CTX = dict(year=2023, period=0, inning=3, turn=1, s=17, slot=2)
FIT = a.Fit(2023, 2022, 2, 0, "2-3", .5, .25, 30)


def integration():
    h, q = example()
    row = rp.predict(h, q, "CleanClock").iloc[0]
    fit = a.Fit.from_pooling(row, h.year.max())
    kernel = rt.fit(h, 2023, "CleanClock")
    table, _ = rt.trace(kernel, year=2023, s=17, slot=2, j=130, q=.7)
    return kernel, table.first_only.to_numpy(), fit


class Adjustment(unittest.TestCase):
    def setUp(self):
        self.p = np.arange(125, dtype=float)
        self.p[18] = 0
        self.p /= self.p.sum()

    def apply(self, fit=FIT, **kwargs):
        return a.adjust(self.p, fit, enabled=True, **(CTX | kwargs))

    def test_mass_odds_and_weights(self):
        p = self.p.copy()
        q, status = self.apply()
        self.assertEqual(status, "adjusted")
        np.testing.assert_array_equal(p, self.p)
        np.testing.assert_array_equal(p > 0, q > 0)
        np.testing.assert_array_equal(q[:16], p[:16])
        np.testing.assert_array_equal(q[24:], p[24:])
        np.testing.assert_array_equal(q[24::25], p[24::25])
        self.assertAlmostEqual(q[16:24].sum(), p[16:24].sum())
        self.assertAlmostEqual(q[16]/q[17:24].sum(), p[16]/p[17:24].sum()/3)
        np.testing.assert_allclose(q[17:24]/q[17:24].sum(), p[17:24]/p[17:24].sum())

    def test_controls(self):
        for changes in (dict(period=2), dict(inning=2), dict(turn=0), dict(s=23),
                        dict(s=1), dict(s=9), dict(s=16), dict(s=24)):
            q, status = self.apply(**changes)
            self.assertEqual(status, "ineligible")
            np.testing.assert_array_equal(q, self.p)
        self.assertEqual(self.apply(period=1)[1], "adjusted")
        self.assertEqual(self.apply(replace(FIT, challenger=.5))[1], "identity")

    def test_support(self):
        for fit in (None, replace(FIT, support=0), replace(FIT, role=1),
                    replace(FIT, slot=3), replace(FIT, band="1")):
            q, status = self.apply(fit)
            self.assertNotEqual(status, "adjusted")
            np.testing.assert_array_equal(q, self.p)
        for v in (0, 1, np.nan, None):
            for name in ("baseline", "challenger"):
                self.assertEqual(self.apply(replace(FIT, **{name:v}))[1], "unsupported_rate")
        for sl in (0, 13, 2.5):
            self.assertEqual(self.apply(slot=sl)[1], "unsupported_slot")
        for sl, band in [(1,"1"), (3,"2-3"), (6,"4-6"), (8,"7-9"), (12,"joker")]:
            fit = replace(FIT, slot=sl, role=(sl-1)//3, band=band)
            self.assertEqual(self.apply(fit, slot=sl)[1], "adjusted")

    def test_empty_or_terminal_only(self):
        for i in [16, 19, 24, 49]:
            self.p = np.eye(125)[i]
            q, status = self.apply()
            self.assertEqual(status, "no_contrast")
            np.testing.assert_array_equal(q, self.p)

    def test_leakage(self):
        for y in [2023, 2024, 2022.5]:
            with self.assertRaises(ValueError):
                self.apply(replace(FIT, last_training_year=y))
        with self.assertRaises(ValueError):
            self.apply(year=2024)
        h, q = example()
        def extract(panel):
            return a.Fit.from_pooling(rp.predict(h, panel, "CleanClock").iloc[0], 2022)
        self.assertEqual(extract(q), extract(q.assign(t=24, runs=3, final=100)))
        with self.assertRaises(ValueError):
            a.Fit.from_pooling(rp.predict(h, q, "CleanClock").iloc[-1], 2022)

    def test_boundaries(self):
        p = np.zeros(125)
        p[[16, 19, 24]] = [.25, .25, .5]
        for u, i in [(0,16), (np.nextafter(.25,0),16), (.25,19), (.5,24),
                     (np.nextafter(1.,0),24)]:
            self.assertEqual(a.draw(a.cdf(p), u), i)
        for u in (-1, 1, np.nan):
            with self.assertRaises(ValueError):
                a.draw(a.cdf(p), u)
        for bad in [p[:24], p*2, -p, p*np.nan]:
            with self.assertRaises(ValueError):
                a.adjust(bad, FIT, **CTX)

    def test_hb3_noop(self):
        kernel, p, fit = integration()
        intercept, slope = kernel.extra[:2]
        original = intercept[0,130,2] + .7*slope[0,130,2]
        q, status = self.apply(fit)
        self.assertEqual(status, "adjusted")
        for u in [0., .1, .7, .99, original[16], original[19]]:
            expected = first_draw(kernel.extra, 0, 130, 2, .7, u, -1.)
            item, status = a.sample(p, fit, u, original_cdf=original, **CTX)
            self.assertEqual((item, status), (expected, "disabled"))
        q, _ = a.adjust(p, fit, enabled=True, **CTX)
        self.assertLess(q[16], p[16])
        u = (q[16]+p[16])/2
        self.assertEqual(a.sample(p, fit, u, enabled=True, **CTX), (19, "adjusted"))
