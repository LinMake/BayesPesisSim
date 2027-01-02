import unittest

import numpy as np
import pandas as pd

from pesisresearch import joint_reply as jr
from pesisresearch import reply_pooling as rp


def example():
    q = pd.DataFrame(dict(year=2024, game_id=[10, 10, 11, 12, 13, 14, 15, 16, 17],
                          period=0, inning=3, turn=1, appearance=[1, 2, 1, 2, 1, 1, 2, 1, 2],
                          s=17, slot=[2, 3, 5, 6, 1, 8, 11, 2, 3],
                          t=[16, 24, 19, 17, 24, 24, 20, 24, 16],
                          runs=[0, 1, 0, 0, 1, 0, 1, 0, 0],
                          third_out=[0, 1, 0, 0, 0, 0, 0, 0, 0],
                          winning_turn=[0, 1, 0, 0, 1, 0, 0, 0, 0],
                          exhaustion=[0, 1, 0, 0, 0, 1, 0, 0, 0],
                          quarantined=False,
                          ending=["continue", "third_out", "continue", "continue", "winning_turn",
                                  "exhaustion", "continue", "unresolved", "quarantined"]))
    h = q.assign(year=2022, game_id=q.game_id-9, inning=[3, 3, 1, 2, 0, 1, 0, 3, 3])
    return h, q


def vector(p, name):
    return p[[name+"_"+c for c in jr.CLASSES]].to_numpy()


class Joint(unittest.TestCase):
    def setUp(self):
        self.h, self.q = example()

    def test_partition(self):
        a = jr.classify(self.q)
        self.assertEqual(list(a.outcome), ["empty", "third_out", "first_second", "other_live",
                                           "scoring", "stop", "scoring", "quarantine", "quarantine"])
        self.assertTrue(a.loc[1, ["scoring_third", "winning_turn", "exhaustion"]].all())
        self.assertEqual(a.reason.tolist()[-2:], ["ambiguous", "excluded_successor"])
        self.assertEqual(jr.classify(self.q.assign(quarantined=True)).reason.unique().tolist(),
                         ["excluded_start"])

    def test_inconsistent_and_missing(self):
        d = self.q.copy()
        d.loc[0, "t"] = 24
        d.loc[1, "t"] = 16
        d.loc[2, "third_out"] = np.nan
        d.loc[3, "t"] = np.nan
        self.assertTrue(jr.classify(d).reason.iloc[:4].eq("ambiguous").all())

    def test_time_and_labels(self):
        h, q = self.h, self.q
        extra = pd.concat([h, q, q.assign(year=2025)])
        p = jr.predict(h, q)
        pd.testing.assert_frame_equal(p, jr.predict(extra, q.assign(t=24, runs=3,
                                      third_out=True, winning_turn=True, final_score=10)))
        self.assertEqual(p.common_n.iloc[0], 7)
        self.assertEqual(p.history_excluded.iloc[0], 2)
        self.assertEqual(p.role_n.iloc[0], 3)
        self.assertAlmostEqual(p.baseline_empty.iloc[0], (1+120/7)/123)
        self.assertAlmostEqual(p.joint_30_empty.iloc[0], (1+30*p.baseline_empty.iloc[0])/32)

    def test_duplicates(self):
        h, q = self.h, self.q
        with self.assertRaises(ValueError):
            jr.predict(h, pd.concat([q, q]))
        with self.assertRaises(ValueError):
            jr.predict(pd.concat([h, h]), q)
        with self.assertRaises(ValueError):
            jr.evaluate(jr.predict(h, q), pd.concat([q, q]))
        with self.assertRaises(ValueError):
            jr.evaluate(jr.predict(h, q), q.iloc[1:])

    def test_conservation(self):
        p = jr.predict(self.h, self.q)
        base = vector(p, "baseline")
        for name in jr.VARIANTS:
            v = vector(p, name)
            np.testing.assert_allclose(v.sum(1), 1)
            self.assertTrue((v >= 0).all())
            if name.startswith("empty"):
                np.testing.assert_array_equal(v[:, [0,4,5]], base[:, [0,4,5]])
                np.testing.assert_allclose(v[:,2]*base[:,3], v[:,3]*base[:,2])
        self.assertGreater(p.empty_30_empty.iloc[0], p.baseline_empty.iloc[0])
        self.assertGreater(p.joint_30_third_out.iloc[0], p.baseline_third_out.iloc[0])

    def test_sparse(self):
        p = jr.predict(self.h.iloc[:1], self.q)
        self.assertEqual(p.level.iloc[2], "common")
        self.assertEqual(p.empty_level.iloc[0], "no_nonempty")
        np.testing.assert_array_equal(vector(p, "baseline"), vector(p, "empty_30"))
        r, _ = jr.evaluate(p, self.q, repeats=10)
        self.assertEqual(r.zero_hits.iloc[0], 6)
        self.assertTrue(np.isfinite(r.logloss).all())
        p = jr.predict(self.h.iloc[1:2], self.q)
        self.assertTrue(p.empty_level.eq("no_live").all())
        p = jr.predict(self.h.iloc[:0], self.q)
        self.assertTrue(p.level.eq("unsupported").all())
        r, _ = jr.evaluate(p, self.q, repeats=10)
        self.assertTrue(r.n.eq(0).all() and r.brier.isna().all())

    def test_live_parity(self):
        p = jr.predict(self.h, self.q)
        r, a = jr.evaluate(p, self.q, repeats=10)
        clean = self.q[a.reason.eq("")]
        h = self.h.assign(usable=True, end="observed")
        for model in rp.MODELS:
            b = rp.evaluate(rp.predict(h, clean, model), clean, repeats=10)
            for band in r.band.unique():
                n = b.loc[b.band.eq(band) & b.phase.eq("all"), "eligible"]
                self.assertEqual(r[r.band.eq(band)].live.iloc[0], n.iloc[0] if len(n) else 0)

    def test_paired(self):
        q = pd.concat([self.q, self.q.assign(year=2025, game_id=self.q.game_id+20)])
        p = jr.predict(self.h, q)
        r, _ = jr.evaluate(p, q)
        z, _ = jr.evaluate(p.iloc[::-1], q.iloc[::-1])
        pd.testing.assert_frame_equal(r, z)
        self.assertEqual(set(r.year), {"all", 2024, 2025})
        self.assertEqual(set(r.band), {"all", "2-6", "2-3", "4-6", "7-9", "joker", "1"})
        a = r.query("year == 2024 and band == '2-3' and variant == 'joint_30'").iloc[0]
        self.assertEqual((a.n, a.games), (2, 1))
        self.assertAlmostEqual(a.brier_low, a.brier_high)
        self.assertAlmostEqual(a.brier_low, a.brier_delta)
        d = r.query("year == 'all' and band == 'all'")
        for m in ["brier", "logloss"]:
            scores = d.drop_duplicates("variant").set_index("variant")[m]
            for _, row in d.iterrows():
                self.assertAlmostEqual(row[m+"_delta"], scores[row.variant]-scores[row.reference])
