import unittest

import numpy as np
import pandas as pd

from pesisresearch import context_outs as co
from test_joint_reply import example as parent_example, jr, vector


def example():
    h, q = parent_example()
    return tuple(d.assign(left=[1, 3, 5, 6, 8, 12, 4, 1, 2],
                          batting_before=0, fielding_before=1) for d in (h, q))


class Context(unittest.TestCase):
    def setUp(self):
        self.h, self.q = example()

    def test_strict_history(self):
        h, q = self.h, self.q
        a = co.predict(h, q)
        b = co.predict(pd.concat([h, q, q.assign(year=2025)]),
                       q.assign(runs=4, t=24, third_out=True, capacity=0, next_left=0))
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(set(a.depth), {"1-3", "4-6", "7+"})
        self.assertEqual(a.matched_n.iloc[2], 2)
        self.assertEqual(a.matched_n.iloc[0], 0)
        self.assertEqual(a.tier.iloc[0], "down1-2")

    def test_formula(self):
        p = co.predict(self.h, self.q)
        r = p.iloc[0]
        self.assertEqual((r.depth_n, r.depth_outs, r.fourth_n, r.fourth_outs), (2,1,2,1))
        for k in (10,30,100):
            depth = (1+k*r.baseline_third_out)/(2+k)
            self.assertAlmostEqual(r[f"depth_{k}_third_out"], depth)
            self.assertAlmostEqual(r[f"context_{k}_third_out"], (1+k*depth)/(2+k))
        self.assertEqual(p.fallback.iloc[2], "depth_only")
        self.assertEqual(p.depth_30_third_out.iloc[2], p.context_30_third_out.iloc[2])

    def test_conservation(self):
        p = co.predict(self.h, self.q)
        base = vector(p, "empty_30")
        for family in ("depth", "context"):
            for k in (10,30,100):
                v = vector(p, f"{family}_{k}")
                np.testing.assert_array_equal(v > 0, base > 0)
                np.testing.assert_allclose(v.sum(1), 1)
                np.testing.assert_allclose(v[:,1:]/(1-v[:,0:1]), base[:,1:]/(1-base[:,0:1]))

    def test_missing_and_sparse(self):
        for h, q, reason in [(self.h, self.q.drop(columns="left"), "unknown_depth"),
                             (self.h.drop(columns="left"), self.q, "no_cell"),
                             (self.h.iloc[:1], self.q, "boundary"),
                             (self.h.iloc[1:2], self.q, "boundary"),
                             (self.h.iloc[:0], self.q, "unsupported")]:
            p = co.predict(h, q)
            self.assertTrue(p.fallback.eq(reason).all())
            np.testing.assert_array_equal(vector(p,"context_30"), vector(p,"empty_30"))
        p = co.predict(self.h, self.q.drop(columns="batting_before"))
        self.assertTrue(p.tier.eq("missing").all())
        self.assertTrue(p.matched_n.eq(0).all())

    def test_invalid(self):
        h, q = self.h, self.q
        for bad in (q.assign(left=0), q.assign(period=2), pd.concat([q,q])):
            with self.assertRaises(ValueError):
                co.predict(h, bad)
        with self.assertRaises(ValueError):
            co.predict(pd.concat([h,h]), q)
        with self.assertRaises(ValueError):
            co.evaluate(co.predict(h,q), pd.concat([q,q]))

    def test_parent(self):
        h,q = self.h, self.q
        p = co.predict(h,q)
        parent = jr.predict(h,q)
        pd.testing.assert_frame_equal(p[parent.columns], parent)
        r,a = co.evaluate(p,q,repeats=5)
        old,b = jr.evaluate(parent,q,repeats=5)
        pd.testing.assert_frame_equal(a,b)
        self.assertTrue(a.scoring_third.iloc[1] and a.winning_turn.iloc[1] and a.exhaustion.iloc[1])
        self.assertEqual(a.outcome.iloc[1], "third_out")
        self.assertEqual(a.reason.iloc[7], "ambiguous")
        g = r.query("depth == 'all' and phase == 'all' and tier == 'all' and min_controls == 0")
        keys = ["year","band","variant"]
        cols = ["eligible","n","live","quarantined","games","brier","logloss"]
        for v in ("joint_30", "empty_30"):
            pd.testing.assert_frame_equal(g[g.variant.eq(v)].set_index(keys)[cols],
                                          old[old.variant.eq(v) & old.reference.eq("baseline")].set_index(keys)[cols])

    def test_paired(self):
        q = pd.concat([self.q, self.q.assign(year=2025, game_id=self.q.game_id+20)])
        p = co.predict(self.h,q)
        r,_ = co.evaluate(p,q)
        z,_ = co.evaluate(p.iloc[::-1],q.iloc[::-1])
        pd.testing.assert_frame_equal(r,z)
        self.assertEqual(set(r.year), {"all",2024,2025})
        self.assertTrue(r.min_controls.eq(1).any())
        row = r.query("year == 2024 and band == '2-3' and variant == 'context_30'").iloc[0]
        self.assertEqual((row.games,row.n), (1,2))
        for m in co.METRICS:
            self.assertAlmostEqual(row[m+"_low"],row[m+"_high"])
            self.assertAlmostEqual(row[m+"_low"],row[m+"_delta"])
        t = p.context_30_third_out.iloc[0]
        self.assertAlmostEqual(row.third_brier, (t**2+(1-t)**2)/2)
        self.assertAlmostEqual(row.third_logloss, -np.log(t*(1-t))/2)
