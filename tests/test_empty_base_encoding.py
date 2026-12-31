import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pesisresearch import reply_destinations as parent
from pesisresearch.empty_base_encoding import KEY, PANEL, prepare, summarize
from test_rotation_exposure import half


def example():
    # 17 -> 16 scoreless, 23 -> 16 scoring, then a terminal 17.
    x = half([1, 2, 3, 4, 5, 6, 10, 7, 8, 9], inning=3, turn=1,
             mask=[0, 0, 1, 0, 1, 3, 7, 0, 1, 1],
             runs=[0]*6+[1, 0, 0, 1], made=[1, 1]+[0]*8, end="winning_turn")
    x["margin"] = [-1]*7 + [0]*3
    d = pd.concat([x, x.assign(source="sim", draw=1)], ignore_index=True)
    f = d[PANEL].drop_duplicates()
    e = d.loc[d.source.eq("observed") & d.appearance.isin([3, 7]), KEY].copy()
    e["before_mask"], e["after_mask"] = [1, 7], 0
    e["before_outs"] = e["after_outs"] = 2
    e["event_runs"], e["event_made"], e["ambiguous"] = [0, 1], 0, 0
    i = d.loc[d.source.eq("sim") & d.appearance.isin([3, 7, 10]), KEY].copy()
    i["item"] = [16, 41, 49]
    return d, f, e, i


class Encoding(unittest.TestCase):
    def test_alignment(self):
        d, f, e, i = example()
        a, _ = prepare(d, f, e, i)
        b, _ = prepare(d.sample(frac=1, random_state=4), f, e.iloc[::-1], i.iloc[::-1])
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
        empty = a[a.next_state.eq(16)]
        self.assertEqual((len(empty), empty.joker.sum(), empty.scoring.sum()), (4, 2, 2))
        self.assertTrue(empty.aligned.all())
        self.assertEqual((a.stop.sum(), a.winning_code.sum(), a.item_terminal.sum()), (2, 2, 1))

    def test_parent_parity_and_rotation(self):
        d, f, e, i = example()
        d.loc[d.appearance.eq(8), "slot"] = 10
        t = summarize(*prepare(d, f, e, i))
        other = parent.destinations(*parent.prepare(d, f))[0]
        for mode, expected in [("raw", 4), ("eligible", 2)]:
            x = t[t.year.eq("all") & t["mode"].eq(mode)]
            y = other[other.year.eq("all") & other["mode"].eq(mode) &
                      other["sample"].eq("full") & other.level.eq("total") & other.s.isin([17, 23])]
            self.assertEqual(x["count"].sum(), y["count"].sum())
            for z in [x, y]:
                self.assertEqual(z.loc[z.destination.eq("state_16"), "count"].sum(), expected)
        self.assertEqual(x.loc[x.destination.eq("excluded"), "count"].sum(), 2)

    def test_ambiguity_and_conflicts(self):
        d, f, e, i = example()
        e.iloc[0, e.columns.get_loc("ambiguous")] = 1
        e.iloc[1, e.columns.get_loc("after_mask")] = 1
        i["item"] = [24, 16, 41]
        a, _ = prepare(d, f, e, i)
        self.assertEqual(a.event_status.eq("ambiguous").sum(), 1)
        self.assertEqual(a.conflict.sum(), 3)
        self.assertEqual(a.item_status.eq("censored_live").sum(), 1)
        self.assertTrue(prepare(d, f)[0].event_status.eq("unknown").all())

    def test_boundaries(self):
        d, f, e, i = example()
        x = d[d.appearance.le(3)].assign(end="three_outs")
        a, _ = prepare(pd.concat([x, x.assign(period=1)]), f)
        self.assertEqual(a.terminal_code.sum(), 4)
        self.assertTrue(a.next_state.isna().all())

    def test_bad_keys(self):
        d, f, e, i = example()
        for bad in [pd.concat([e, e]), e.assign(draw=7), e.assign(period=None),
                    e.assign(before_mask=8)]:
            with self.assertRaises(ValueError):
                prepare(d, f, bad)
        for bad in [d.drop(index=2), pd.concat([d, d.iloc[:1]])]:
            with self.assertRaises(ValueError):
                prepare(bad, f)
        with self.assertRaises(ValueError):
            prepare(d, f, e, i.assign(item=125))

    def test_zero_and_cli(self):
        d, f, e, i = example()
        self.assertEqual(summarize(*prepare(d.iloc[:0], f))["count"].sum(), 0)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, frame in zip("dfei", [d, f, e, i]):
                frame.to_csv(root/name, index=False)
            result = subprocess.check_output([sys.executable, "-m",
                "pesisresearch.empty_base_encoding", root/"d", root/"f",
                "--events", root/"e", "--items", root/"i"], text=True)
            out = pd.read_csv(io.StringIO(result))
            self.assertFalse({"game_id", "draw", "appearance", "player"} & set(out))

    def test_scoring_denominators_and_mismatch(self):
        d, f, e, i = example()
        e["event_made"] = 1
        a, p = prepare(d, f, e, i)
        self.assertEqual(a.event_made_error.sum(), 2)
        out = summarize(a, p)
        cells = out[out.s.eq(17) & out.scoring.eq(False)]
        self.assertTrue(cells.live.eq(3).all())
        self.assertTrue(cells.empty_given_live.eq(1/3).all())
        self.assertTrue(out[out.s.eq(23)].empty_given_live.eq(1).all())

    def test_item_stop_and_duplicate(self):
        d, f, e, i = example()
        with self.assertRaises(ValueError):
            prepare(d, f, e, pd.concat([i, i]))
        a, _ = prepare(d, f, e, i)
        self.assertTrue((a.winning_code & a.item_terminal).any())
        self.assertFalse(a.loc[a.stop, "next_state"].notna().any())
