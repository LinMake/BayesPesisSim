import unittest

import numpy as np
import pandas as pd

from pesisresearch import short_depth as sd
from test_context_outs import example as parent, co, vector


def example():
    h,q = parent()
    h.loc[[0,1], "inning"] = 1
    h.loc[7, "left"] = 2
    q.loc[2, ["left","slot"]] = [2,2]
    return h,q


class Short(unittest.TestCase):
    def setUp(self):
        self.h,self.q = example()

    def test_strict_history(self):
        h,q = self.h,self.q
        a = sd.predict(h,q)
        b = sd.predict(pd.concat([h,q,q.assign(year=2025)]),
                       q.assign(runs=4, t=24, third_out=1, capacity=0))
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(a.exact_n.iloc[:3].tolist(), [1,1,0])
        self.assertEqual(a.exact_outs.iloc[:3].tolist(), [0,1,0])
        for k in (10,30,100):
            self.assertAlmostEqual(a[f"short_{k}_third_out"].iloc[1],
                                   (1+k*a.context_30_third_out.iloc[1])/(1+k))

    def test_fourth_and_quarantine(self):
        h,q = self.h,self.q
        h.loc[0,"inning"] = 3
        h.loc[1,"quarantined"] = True
        p = sd.predict(h,q)
        self.assertFalse(p.exact_n.any())
        np.testing.assert_array_equal(vector(p,"context_30"),vector(p,"short_30"))
        with self.assertRaises(ValueError):
            sd.predict(h,pd.concat([q,q]))
        with self.assertRaises(ValueError):
            sd.evaluate(p,q.iloc[:-1])

    def test_identity(self):
        h,q = self.h,self.q
        for history, panel in [(h,q.drop(columns="left")), (h.iloc[:0],q),
                               (h.iloc[:1],q),(h.iloc[1:2],q)]:
            p = sd.predict(history,panel)
            np.testing.assert_array_equal(vector(p,"short_30"),vector(p,"context_30"))
        p = sd.predict(h,q)
        self.assertEqual(p.status.iloc[2], "no_cell")
        self.assertEqual(p.status.iloc[3], "outside")
        base = vector(p,"context_30")
        for k in (10,30,100):
            v = vector(p,f"short_{k}")
            np.testing.assert_array_equal(v[2:7],base[2:7])
            np.testing.assert_array_equal(v>0,base>0)
            np.testing.assert_allclose(v.sum(1),1)
            np.testing.assert_allclose(v[:,1:]/(1-v[:,0:1]),base[:,1:]/(1-base[:,0:1]))

    def test_parent(self):
        h,q = self.h,self.q
        p = sd.predict(h,q)
        old = co.predict(h,q)
        pd.testing.assert_frame_equal(p[old.columns],old)
        r,c = sd.evaluate(p,q)
        ref,_ = co.evaluate(old,q)
        row = ref.query("year == 'all' and variant == 'context_30' and reference == 'depth_30'").iloc[0]
        for col in ["starts","eligible","live","n","games",*co.METRICS]:
            self.assertAlmostEqual(r.iloc[0][col],row[col])
        self.assertEqual(c.iloc[0][["scoring_thirds","exhausted_thirds","exhausted",
                                    "quarantined","observed","overlap"]].tolist(),[1,1,2,2,1,2])
        self.assertEqual(r.query("scope == 'short'").iloc[0].n,3)
        for table in (r,c):
            self.assertFalse({"game_id","appearance","period"} & set(table))

    def test_paired(self):
        q = self.q.copy()
        q.loc[2,"left"] = 5
        p = sd.predict(self.h,q)
        a,_ = sd.evaluate(p,q)
        b,_ = sd.evaluate(p.iloc[::-1],q.iloc[::-1])
        pd.testing.assert_frame_equal(a,b)
        r = a.query("scope == 'short' and variant == 'short_30' and reference == 'context_30'").iloc[0]
        self.assertEqual((r.games,r.n),(1,2))
        for metric in co.METRICS:
            self.assertAlmostEqual(r[metric+"_delta"],r[metric+"_low"])
            self.assertAlmostEqual(r[metric+"_delta"],r[metric+"_high"])
            self.assertAlmostEqual(r[metric+"_delta"],r[metric]-r[metric+"_reference"])
