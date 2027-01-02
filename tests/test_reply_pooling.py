import unittest

import numpy as np
import pandas as pd

from pesisresearch import reply_pooling as rp
from pesisresearch import role_kernel_trace as rt
from test_role_kernel_trace import training


def example():
    h = training().assign(game_id=1, period=0, inning=3, turn=1,
                          batting_before=0, fielding_before=2)
    h["appearance"] = np.arange(1, len(h)+1)
    q = pd.DataFrame(dict(year=2023, game_id=[2, 2, 3, 4, 5, 6, 7, 8],
                          period=0, inning=3, turn=1, appearance=[5, 6, 8, 1, 3, 9, 7, 4],
                          slot=[2, 3, 2, 1, 5, 7, 12, 2], s=[17]*7+[23],
                          batting_before=0, fielding_before=[2, 2, 4, 0, 0, 1, 2, 2],
                          runs=[0]*7+[1], t=[16, 19, 19, 16, 19, 16, 24, 16]))
    return h, q


class Pooling(unittest.TestCase):
    def test_parent(self):
        h, q = example()
        for model in rp.MODELS:
            fit = rt.fit(h, 2023, model)
            x = rp.predict(h, q, model)
            for row in x.itertuples():
                _, z = rt.trace(fit, year=2023, s=row.s, slot=row.slot)
                self.assertAlmostEqual(row.baseline, z.iloc[1].empty_given_live, places=14)
            self.assertEqual(x.rotation_excluded.iloc[0], int(model == "CleanClock"))
            self.assertEqual(x.rotation_excluded.iloc[-1], 0)

    def test_timing(self):
        h, q = example()
        a = rp.predict(h, q, "CleanClock", margin=True)
        future = h.assign(year=2024, game_id=3, t=16)
        current = h.assign(year=2023, game_id=4, t=24)
        changed = q.assign(t=24, runs=3, final_score=100, success=0)
        b = rp.predict(pd.concat([future, h, current]), changed, "CleanClock", margin=True)
        pd.testing.assert_frame_equal(a, b)
        self.assertFalse({"t", "runs", "success", "final_score"} & set(a))
        self.assertEqual(set(a.band), {"1", "2-3", "4-6", "7-9", "joker"})
        self.assertEqual(set(a.phase), {"1-4", "5-8", "9+"})

    def test_shrinkage_and_margin(self):
        h, q = example()
        x = rp.predict(h, q, "FourthOpen", margin=True)
        a = x.iloc[0]
        self.assertEqual((a.reply_n, a.reply_empty, a.tier_n), (1, 0, 1))
        self.assertEqual(a.tier, "down1-2")
        self.assertAlmostEqual(a.reply_30, 30*a.baseline/31)
        self.assertAlmostEqual(a.margin_30, 30*a.reply_30/31)
        self.assertLess(a.reply_10, a.reply_30)
        self.assertLess(a.reply_30, a.reply_100)
        self.assertEqual(x.iloc[2].margin_30, x.iloc[2].reply_30)
        self.assertEqual(x.iloc[2].level, "reply")
        self.assertEqual(x.iloc[3].reply_30, x.iloc[3].baseline)
        self.assertEqual(x.iloc[3].level, "role")
        self.assertEqual(x.iloc[6].level, "common")
        y = rp.predict(h, q.assign(batting_before=4), "FourthOpen", margin=True)
        self.assertEqual(y.tier.iloc[0], "ahead")
        self.assertEqual(y.tier_n.iloc[0], 0)
        z = rp.predict(h, q.drop(columns="fielding_before"), "FourthOpen", margin=True)
        np.testing.assert_array_equal(z.margin_30, z.reply_30)

    def test_no_phase_filter_and_censoring(self):
        h, q = example()
        extra = h[h.s.eq(17) & h.t.eq(19)].assign(game_id=99, appearance=1, t=16)
        history = pd.concat([h, extra, extra.assign(game_id=100, usable=False),
                             extra.assign(game_id=101, inning=1)])
        a = rp.predict(history, q, "CleanClock")
        self.assertEqual((a.reply_n.iloc[0], a.reply_empty.iloc[0]), (2, 1))
        self.assertEqual(a.role_live.iloc[0], 3)

    def test_unsupported(self):
        h, q = example()
        for d in [h.iloc[:0], h.assign(t=24)]:
            x = rp.predict(d, q, "CleanClock")
            self.assertTrue(x.baseline.isna().all())
            self.assertTrue(x.level.eq("unsupported").all())
            self.assertTrue(rp.evaluate(x, q).brier.isna().all())

    def test_reject_duplicates(self):
        h, q = example()
        with self.assertRaises(ValueError):
            rp.predict(h, pd.concat([q, q]), "CleanClock")
        with self.assertRaises(ValueError):
            rp.predict(pd.concat([h, h]), q, "CleanClock")
        with self.assertRaises(ValueError):
            rp.evaluate(rp.predict(h, q, "CleanClock"), q.iloc[:-1])

    def test_paired(self):
        h, q = example()
        q = pd.concat([q, q.assign(year=2024, game_id=q.game_id+20)])
        x = rp.predict(h, q, "CleanClock", margin=True)
        table = rp.evaluate(x, q, repeats=100)
        pd.testing.assert_frame_equal(table, rp.evaluate(x.sample(frac=1, random_state=2),
                                                       q, repeats=100))
        self.assertEqual(set(table.year), {"all", 2023, 2024})
        self.assertFalse({"game_id", "appearance", "player"} & set(table))
        cell = table.query("year == 'all' and band == '2-3' and phase == '5-8'")
        self.assertTrue(cell.n.eq(6).all() and cell.games.eq(4).all())
        base = cell[cell.variant == "baseline"].iloc[0]
        reply = cell[cell.variant == "reply_30"].iloc[0]
        self.assertEqual(base.brier_delta, 0)
        self.assertAlmostEqual(reply.brier_delta, reply.brier-base.brier)
        self.assertAlmostEqual(reply.logloss_delta, reply.logloss-base.logloss)
        self.assertLess(reply.brier_low, reply.brier_high)

    def test_paired_game_weights(self):
        # Game A has two rows and game B has one. The paired resamples
        # can only have means 0, 1/3 and 1 for the first contrast.
        x = pd.DataFrame(dict(year=[2023]*3, game_id=[1, 1, 2]))
        d = np.array([0., 0., 1.])
        ci = rp._intervals(x, {"a": d, "b": -d}, 2000, 270037)
        np.testing.assert_array_equal(ci["a"], [0., 1.])
        np.testing.assert_array_equal(ci["b"], [-1., 0.])
        x.loc[2, "year"] = 2024
        ci = rp._intervals(x, {"a": d}, 100, 270037)
        np.testing.assert_allclose(ci["a"], [1/3, 1/3])

    def test_controls_and_combined(self):
        h, q = example()
        q["appearance"] += 1
        q.loc[4, "appearance"] = 7
        q.loc[6, "t"] = 16
        z = rp.evaluate(rp.predict(h, q, "FourthOpen"), q, repeats=10)
        z = z[(z.year == "all") & (z.variant == "reply_30") & (z.s == 17)]
        by = z[z.phase == "all"].set_index("band")
        self.assertEqual(by.loc["all", "n"], 7)
        self.assertEqual(by.loc["2-6", "n"], 4)
        self.assertEqual(by.loc["joker", "n"], 1)
        self.assertEqual(by.loc["7-9", "n"], 1)

    def test_exact_run_band(self):
        h, q = example()
        q.loc[q.s.eq(23), "runs"] = 2
        q.loc[0, "runs"] = 1
        z = rp.evaluate(rp.predict(h, q, "CleanClock"), q, repeats=5)
        self.assertEqual(set(z.s), {17})
        self.assertEqual(z.n.max(), 5)
