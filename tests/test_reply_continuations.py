import unittest

import numpy as np
import pandas as pd

from pesisresearch.reply_continuations import entries, standardized, followup
from test_rotation_exposure import half


def reply(game=1, source="observed", draw=0, mask=3, later=0, margin=-2, n=5,
          complete=True):
    # At the target appearance there are two outs and only first occupied.
    d = half(list(range(1, n + 2)), made=[1, 1] + [0] * (n - 2) + [int(complete)],
             runs=[0] * n + [later], mask=[0] * (n - 1) + [1, mask],
             end="three_outs" if complete else "", game=game,
             inning=3, turn=1, source=source, draw=draw)
    d["margin"] = margin
    return d


class ReplyTests(unittest.TestCase):
    def test_successor_and_later_runs(self):
        d = pd.concat([reply(later=1), reply(game=2, mask=0), reply(game=3, mask=4)])
        x = entries(d.sample(frac=1, random_state=8))
        self.assertEqual(x.category.tolist(), ["first_second", "empty", "other_scoreless"])
        self.assertEqual(x.following_runs.tolist(), [1, 0, 0])
        self.assertEqual(x.following_appearances.tolist(), [1, 1, 1])
        self.assertEqual(x.next_outs.tolist(), [2, 2, 2])

    def test_truncation_not_zero_followup(self):
        x = entries(reply(complete=False))
        self.assertEqual(x.category.iloc[0], "first_second")
        self.assertTrue(np.isnan(x.following_runs.iloc[0]))
        self.assertTrue(np.isnan(x.following_appearances.iloc[0]))

    def test_quarantined_successor_not_inferred(self):
        d = reply()
        d.loc[d.appearance.eq(6), "slot"] = 1  # rotation overrun
        x = entries(d)
        self.assertEqual(x.category.iloc[0], "quarantined")
        self.assertTrue(pd.isna(x.next_mask.iloc[0]))
        self.assertTrue(pd.isna(x.following_runs.iloc[0]))

    def test_terminal_not_double_clearance(self):
        d = reply().iloc[:-1].copy()
        d.loc[d.appearance.eq(5), ["made", "end"]] = [1, "three_outs"]
        x = entries(d)
        self.assertEqual(x.category.iloc[0], "third_out")
        self.assertTrue(pd.isna(x.next_mask.iloc[0]))
        self.assertEqual(x.following_runs.iloc[0], 0)

    def test_shared_support_and_weights(self):
        rows = [reply(), reply(game=2), reply(game=3, margin=0, mask=0),
                reply(game=4, margin=1),  # no simulated support
                reply(game=5, source="M", mask=0),
                reply(game=6, source="M", margin=0, mask=3),
                reply(game=7, source="M", margin=0, mask=3),
                reply(game=8, source="M", margin=3)]
        r, support = standardized(entries(pd.concat(rows)))
        a = r[(r.window == "5") & (r.source == "M")].set_index("category")
        self.assertEqual(a.reference_total.iloc[0], 4)
        self.assertEqual(a.reference_matched.iloc[0], 3)
        self.assertEqual(a.source_matched.iloc[0], 3)
        self.assertAlmostEqual(a.loc["empty", "rate"], 2/3)
        self.assertAlmostEqual(a.loc["first_second", "rate"], 1/3)
        self.assertAlmostEqual(a.rate.sum(), 1)
        self.assertEqual(support.shared.sum(), 2)

    def test_missing_source_and_appearance_not_pooled(self):
        d = pd.concat([reply(n=6), reply(game=2, source="M", n=7)])
        r, support = standardized(entries(d))
        self.assertFalse(support.shared.any())
        self.assertTrue(r.rate.isna().all())
        r, _ = standardized(entries(d), sources=["observed", "M", "absent"])
        self.assertTrue(r.rate.isna().all())
        self.assertEqual(r.loc[r.source.eq("absent"), "source_total"].sum(), 0)

    def test_invalid_margin_and_strata(self):
        d = reply()
        d["margin"] = float("inf")
        with self.assertRaises(ValueError):
            entries(d)
        with self.assertRaises(ValueError):
            standardized(entries(reply()), strata=["slot"])

    def test_followup_complete_only_and_common_support(self):
        rows = [reply(later=1), reply(game=2, later=0, complete=False),
                reply(game=3, margin=0, mask=0),
                reply(game=4, source="M", later=2),
                reply(game=5, source="M", margin=0, mask=0, complete=False)]
        r, s = followup(entries(pd.concat(rows)))
        first = r[(r.window == "5") & (r.category == "first_second")].set_index("source")
        self.assertEqual(first.loc["observed", "source_total"], 2)
        self.assertEqual(first.loc["observed", "source_complete"], 1)
        self.assertEqual(first.loc["observed", "following_runs"], 1)
        self.assertEqual(first.loc["M", "following_runs"], 2)
        self.assertEqual(first.reference_matched.tolist(), [2, 2])
        empty = r[r.category.eq("empty")]
        self.assertTrue(empty.following_runs.isna().all())
        self.assertEqual(s.shared.sum(), 1)
