import unittest
import numpy as np
import pandas as pd
from pesisresearch.slot_reference import predict, report


def small(d):
    return predict(d, full_panel=False)


def panel():
    return pd.DataFrame(dict(event=range(8), player=[1]*7+[2], game_id=[1]*3+[2,2,3,3,3],
                             mask=1, year=[2022]*3+[2023]*5, trained_through=2021,
                             slot=[1, 10, 11, 1, 12, 4, 1, 1], success=[1, 0, 0, 1, 0, 1, 0, 1],
                             execution=.4, count_only=.5, role_aware=.45))


class Reference(unittest.TestCase):
    def test_pool_and_center(self):
        x = small(panel())
        self.assertAlmostEqual(x.delta.iloc[0] + 2*x.delta.iloc[1], 0)
        # n*w weights are 1/31 and 4/32, with errors .6 and -.4.
        center = (.6/31 - .4*4/32) / (1/31 + 4/32)
        self.assertAlmostEqual(x.delta.iloc[0], 4/31*(.6-center))
        self.assertAlmostEqual(x.delta.iloc[1], 4*2/32*(-.4-center))
        self.assertAlmostEqual(x.calibration.iloc[0], 4*(-.2)/33)
        self.assertAlmostEqual(x.fisher_delta.iloc[0], 2/3*(.6/7.74 + .8/7.98))
        self.assertEqual(x.support.tolist(), ["seen", "seen", "new_role", "seen", "new_base"])
        for model in ["residual", "fisher"]:
            self.assertEqual(x[model].iloc[[2, 4]].tolist(), [.4, .4])

    def test_single_role(self):
        d = panel()
        d.loc[:2, "slot"] = 1
        self.assertTrue(small(d)[["fisher", "residual"]].eq(.4).all().all())

    def test_temporal(self):
        d = panel()
        x = small(d)
        d.loc[3:, "success"] = 0
        pd.testing.assert_series_equal(x.residual, small(d).residual)
        d.loc[0, "trained_through"] = 2022
        with self.assertRaises(ValueError):
            small(d)

    def test_pairs(self):
        a = report(small(panel())).iloc[0]
        self.assertEqual((a.n, a.games), (5, 2))
        self.assertLess(a.delta, 0)
        self.assertLess(a.low, a.high)

    def test_invalid(self):
        for k, v in [("event", 1), ("success", -1), ("execution", 1), ("slot", 0)]:
            d = panel()
            d.loc[0, k] = v
            with self.assertRaises(ValueError):
                small(d)

    def test_expanding_folds(self):
        d = panel()
        later = d.iloc[[3]].assign(year=2024, event=9, game_id=4)
        d = pd.concat([d, later])
        a = small(d)
        d.loc[d.year == 2023, "success"] = 1
        b = small(d)
        self.assertNotEqual(a.residual.iloc[-1], b.residual.iloc[-1])
        self.assertEqual(a.residual.iloc[0], b.residual.iloc[0])
        with self.assertRaises(ValueError):
            small(d[d.year != 2023])

    def test_order_and_leakage(self):
        d = panel()
        future = d.iloc[[3]].assign(year=2024, event=9, game_id=4)
        together = pd.concat([d, future])
        cols = ["residual", "blind", "fisher", "support"]
        expected = small(together).set_index("event")[cols].sort_index()
        shuffled = small(together.sample(frac=1, random_state=5)).set_index("event")
        pd.testing.assert_frame_equal(expected, shuffled[cols].sort_index())
        together.loc[together.year >= 2023, "success"] = 0
        together.loc[together.year == 2024, "execution"] = .9
        actual = small(together).set_index("event")[cols]
        pd.testing.assert_frame_equal(expected.drop(9), actual.drop(9))

    def test_mask_isolation(self):
        d = panel()
        d.loc[3, "mask"] = 2
        x = small(d).iloc[0]
        self.assertEqual(x.support, "new_base")
        self.assertEqual((x.residual, x.blind, x.fisher), (.4, .4, .4))

    def test_paired_report(self):
        a = report(small(panel()))
        self.assertFalse({"game_id", "player", "event", "slot", "mask"} & set(a))
        all_rows = a[(a.year == "all") & (a.support == "all")]
        for method in ["residual", "fisher"]:
            rows = all_rows[all_rows.method == method].set_index("model")
            self.assertEqual(set(rows.index), {"residual", "fisher", "execution",
                                               "blind", "count_only", "role_aware"})
            np.testing.assert_allclose(rows.delta, rows.log_loss[method] - rows.log_loss,
                                       atol=1e-14)
        self.assertTrue(a.loc[a.games.eq(1), "low"].isna().all())


def synthetic_panel():
    pieces = [panel().iloc[:3]]
    for year, size, games in [(2023, 22717, 225), (2024, 23934, 225),
                              (2025, 23617, 226), (2026, 23368, 222)]:
        i = np.arange(size)
        pieces.append(pd.DataFrame(dict(
            year=year, game_id=year*1000 + i % games, event=year*100000 + i,
            trained_through=year-1, success=i % 2, execution=.4, count_only=.5,
            role_aware=.45, slot=1 + i % 12, player=1, mask=1)))
    return pd.concat(pieces, ignore_index=True)


class FullPanel(unittest.TestCase):
    def test_complete(self):
        x = predict(synthetic_panel())
        self.assertEqual((len(x), x.game_id.nunique()), (93636, 898))
        self.assertEqual(set(x.year), {2023, 2024, 2025, 2026})

    def test_reject_incomplete(self):
        for d in [panel(), synthetic_panel().iloc[:-1]]:
            with self.assertRaisesRegex(ValueError, "93,636"):
                predict(d)

    def test_wrong_game_count(self):
        d = synthetic_panel()
        d.loc[3, "game_id"] = 99
        with self.assertRaisesRegex(ValueError, "898"):
            predict(d)

    def test_annual_mismatch_same_total_and_games(self):
        d = synthetic_panel()
        d.loc[3, ["year", "game_id"]] = [2024, 2024000]
        with self.assertRaisesRegex(ValueError, "annual"):
            predict(d)
