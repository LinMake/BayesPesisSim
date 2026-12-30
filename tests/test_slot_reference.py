import unittest
import pandas as pd
from pesisresearch.slot_reference import predict, report


def panel():
    return pd.DataFrame(dict(event=range(8), player=[1]*7+[2], game_id=[1]*3+[2,2,3,3,3],
                             mask=1, year=[2022]*3+[2023]*5, trained_through=2021,
                             slot=[1, 10, 11, 1, 12, 4, 1, 1], success=[1, 0, 0, 1, 0, 1, 0, 1],
                             execution=.4, count_only=.5, role_aware=.45))


class Reference(unittest.TestCase):
    def test_pool_and_center(self):
        x = predict(panel())
        self.assertAlmostEqual(x.delta.iloc[0] + 2*x.delta.iloc[1], 0)
        self.assertAlmostEqual(x.delta.iloc[0], 2/3*(.6/7.74 + .8/7.98))
        self.assertEqual(x.support.tolist(), ["seen", "seen", "new_role", "seen", "new_base"])
        self.assertEqual(x.residual.iloc[[2, 4]].tolist(), [.4, .4])

    def test_single_role(self):
        d = panel()
        d.loc[:2, "slot"] = 1
        self.assertTrue(predict(d).residual.eq(.4).all())

    def test_temporal(self):
        d = panel()
        x = predict(d)
        d.loc[3:, "success"] = 0
        pd.testing.assert_series_equal(x.residual, predict(d).residual)
        d.loc[0, "trained_through"] = 2022
        with self.assertRaises(ValueError):
            predict(d)

    def test_pairs(self):
        a = report(predict(panel())).iloc[0]
        self.assertEqual((a.n, a.games), (5, 2))
        self.assertLess(a.delta, 0)
        self.assertLess(a.low, a.high)

    def test_invalid(self):
        for k, v in [("event", 1), ("success", -1), ("execution", 1), ("slot", 0)]:
            d = panel()
            d.loc[0, k] = v
            with self.assertRaises(ValueError):
                predict(d)

    def test_expanding_folds(self):
        d = panel()
        later = d.iloc[[3]].assign(year=2024, event=9, game_id=4)
        d = pd.concat([d, later])
        a = predict(d)
        d.loc[d.year == 2023, "success"] = 1
        b = predict(d)
        self.assertNotEqual(a.residual.iloc[-1], b.residual.iloc[-1])
        self.assertEqual(a.residual.iloc[0], b.residual.iloc[0])
        with self.assertRaises(ValueError):
            predict(d[d.year != 2023])
