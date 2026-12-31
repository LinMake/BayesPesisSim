import unittest

import pandas as pd

from pesisresearch.reply_destinations import PANEL, prepare, destinations
from test_rotation_exposure import half


def example():
    x = half(range(1, 8), made=[1, 1, 0, 0, 0, 0, 0], mask=[0, 0, 1, 3, 7, 7, 7],
             runs=[0, 0, 0, 0, 1, 0, 1], inning=3, turn=1, end="winning_turn")
    x["margin"] = [-1]*5 + [0, 0]
    x.loc[6, "verified_win"] = 1
    d = pd.concat([x, x.assign(source="sim", draw=1)], ignore_index=True)
    fixtures = d[PANEL].drop_duplicates()
    return d, pd.concat([fixtures, fixtures.assign(game_id=2)], ignore_index=True)


class Audit(unittest.TestCase):
    def test_accounting(self):
        d, f = example()
        a, panel = prepare(d, f)
        t, ledger = destinations(a, panel)
        self.assertTrue(ledger.no_reply.eq(1).all())
        total = t[(t.level == "total") & (t.year == "all") & (t.source == "observed")]
        full = total[(total["mode"] == "eligible") & (total["sample"] == "full")]
        self.assertEqual(full["count"].sum(), 5)
        self.assertEqual(full[full.destination.eq("state_23")]["count"].sum(), 3)
        self.assertEqual(full.confirmed.sum(), 1)
        self.assertTrue((t.nonwinning + t.confirmed + t.unknown + t.conflict).eq(t["count"]).all())
        keys = ["source", "year", "mode", "sample", "s"]
        for _, x in t[t.level.eq("total")].groupby(keys):
            self.assertEqual(x["count"].sum(), x.origins.iloc[0])
            self.assertAlmostEqual(x.rate.sum(), 1.)

    def test_winning_overlap(self):
        d, f = example()
        d.loc[d.appearance.eq(7), ["made", "end"]] = [1, "three_outs"]
        x = prepare(d, f)[0].iloc[-1]
        self.assertTrue(x.confirmed and x.terminal_code and x.out_threshold)
        self.assertEqual(x.destination, "winning")
        d["verified_win"] = None
        x = prepare(d, f)[0].iloc[-1]
        self.assertTrue(x.unknown)
        self.assertEqual(x.destination, "terminal_code_only")

    def test_unknown_conflict_and_negative(self):
        d, f = example()
        d["verified_win"] = None
        self.assertTrue(prepare(d, f)[0].iloc[-1].unknown)
        d["verified_win"] = 0
        self.assertTrue(prepare(d, f)[0].iloc[-1].conflict)
        d["end"] = ""
        self.assertTrue(prepare(d, f)[0].iloc[-1].nonwinning)

    def test_excluded_successor(self):
        d, f = example()
        d.loc[d.appearance.isin([5, 6]), "slot"] = 10
        t, _ = destinations(*prepare(d, f))
        a = t[(t.level == "total") & (t.year == "all") & (t["sample"] == "full")]
        self.assertEqual(a[a.destination == "excluded"]["count"].sum(), 2)
        self.assertEqual(a[a["mode"] == "raw"].quarantined.sum(), 4)

    def test_exhaustion(self):
        x = half(range(1, 13), made=[1, 1]+[0]*10, mask=[0]*11+[7],
                 inning=3, turn=1).assign(margin=-2)
        _, f = example()
        a, _ = prepare(x, f)
        self.assertEqual(a.destination.tolist(), ["exhaustion"])
        self.assertTrue(a.joker.all())

    def test_boundaries_and_shuffle(self):
        d, f = example()
        x = d[d.appearance.le(5)]
        d = pd.concat([x, x.assign(period=1), x.assign(game_id=2)])
        a, _ = prepare(d, f)
        b, _ = prepare(d.sample(frac=1, random_state=5), f)
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(a.stop.sum(), 6)

    def test_manifest(self):
        d, f = example()
        for bad in [f.iloc[:-1], pd.concat([f, f]), f.assign(draw=.5),
                    f.assign(year=2024), f.assign(source="observed")]:
            with self.assertRaises(ValueError):
                prepare(d, bad)
        with self.assertRaises(ValueError):
            prepare(d.drop(index=2), f)

    def test_empty(self):
        d, f = example()
        a, p = prepare(d.iloc[:0], f)
        t, ledger = destinations(a, p)
        self.assertTrue(t.rate.isna().all())
        self.assertTrue(ledger.no_reply.eq(2).all())

    def test_multiple_runs_and_live_state(self):
        d, f = example()
        d.loc[d.appearance.eq(5), "runs"] = 2
        d.loc[d.appearance.le(5), "margin"] = -2
        d.loc[d.appearance.eq(6), "s"] = 21
        a, p = prepare(d, f)
        t, _ = destinations(a, p)
        cell = t[(t.level == "context") & t.run_band.eq(2)].iloc[0]
        self.assertEqual((cell.next_mask, cell.next_outs), (5, 2))

    def test_invalid_evidence_or_margin(self):
        d, f = example()
        with self.assertRaises(ValueError):
            prepare(d.assign(verified_win=2), f)
        d.loc[3, "margin"] = 0
        with self.assertRaises(ValueError):
            prepare(d, f)
