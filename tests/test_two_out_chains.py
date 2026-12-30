import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pesisresearch.two_out_chains import PANEL, summarize
from test_rotation_exposure import half


def sequence(**kwargs):
    x = half([1, 2, 3, 4, 5, 6, 7], mask=[0, 0, 1, 3, 7, 7, 7],
             made=[1, 1, 0, 0, 0, 0, 0], runs=[0, 0, 0, 0, 1, 0, 1],
             inning=3, turn=1, end="winning_turn", **kwargs)
    x["margin"] = [-1]*5 + [0, 0]
    return x


def panel():
    x = sequence()
    return pd.concat([x, x.assign(source="sim", draw=1)], ignore_index=True)


def observed(out, mode="eligible"):
    return out[(out.source == "observed") & (out.year == "all") & (out["mode"] == mode)]


class Chains(unittest.TestCase):
    def test_overlap_scoring_and_partitions(self):
        out = summarize(panel())
        a = observed(out).set_index("entry")
        self.assertEqual(a.anchors.sum(), 4)
        self.assertEqual(a.loc["from17", "repeat_link"], 1)
        self.assertEqual(a.loc["from17", "repeat_scoring_link"], 1)
        self.assertEqual(a.loc["from17", "repeat_scored"], 0)
        self.assertEqual(a.loc["from19", "first_scoring_link"], 1)
        self.assertEqual(a.loc["from23", "first_scoring_link"], 0)
        self.assertEqual(a.loc["from23", "first_scored"], 1)
        self.assertEqual(a.loc["from23", "first_stop"], 1)
        self.assertEqual(a.loc["from23", "first_link_rate"], .5)
        for prefix, total in [("first", "anchors"), ("repeat", "first_link")]:
            x = out if prefix == "first" else out[out.s == 19]
            cols = [prefix + "_" + k for k in ("stop", "excluded", "other", "link")]
            self.assertTrue(x[cols].sum(axis=1).eq(x[total]).all())

    def test_shuffle_and_draw_weight(self):
        x = panel()
        a = summarize(x)
        pd.testing.assert_frame_equal(a, summarize(x.sample(frac=1, random_state=27)))
        b = summarize(pd.concat([x, x[x.source == "sim"].assign(draw=2)]))
        cols = [c for c in a if c.endswith(("_rate", "_per_draw"))]
        pd.testing.assert_frame_equal(a[cols], b[cols])
        self.assertEqual(observed(b).anchors.sum(), 4)

    def test_invalid_key_or_panel(self):
        x = panel()
        for d in [x.drop(index=2), pd.concat([x, x.iloc[:1]]),
                  pd.concat([x, sequence(game=2)])]:
            with self.assertRaises(ValueError):
                summarize(d)

    def test_quarantined_next(self):
        x = panel()
        x.loc[x.appearance == 5, "outs"] = 1
        x.loc[x.appearance == 5, "s"] = 15
        out = summarize(x)
        self.assertEqual(observed(out).first_excluded.sum(), 1)
        self.assertEqual(observed(out, "raw").first_other.sum(), 1)
        self.assertEqual(observed(out).anchors.sum(), 1)

    def test_exhaustion(self):
        x = half(list(range(1, 10)) + [10, 11, 12, 1], inning=3, turn=1,
                 made=[1, 1]+[0]*11, mask=[0]*11+[3, 7]).assign(margin=-2)
        out = summarize(pd.concat([x, x.assign(source="sim")]))
        self.assertEqual(observed(out, "raw").first_link.sum(), 1)
        self.assertEqual(observed(out).first_excluded.sum(), 1)

    def test_boundaries(self):
        d = panel()
        left = d[d.appearance <= 4]
        right = d[d.appearance >= 5].copy()
        right["appearance"] -= 4
        for changes in [dict(period=1), dict(game_id=2), dict(turn=0), dict(inning=2)]:
            out = observed(summarize(pd.concat([left, right.assign(**changes)])))
            self.assertEqual(out[out.s == 19].first_stop.sum(), 1)
        out = observed(summarize(pd.concat([left, right.assign(period=1)])))
        self.assertEqual(out.loc[out.entry == "other_unknown", "anchors"].sum(), 1)

    def test_missing_replies(self):
        d = panel()
        manifest = d[PANEL].drop_duplicates()
        a = summarize(d[d.source == "observed"], manifest)
        self.assertEqual(a[a.source == "sim"].anchors.sum(), 0)
        b = summarize(d.iloc[:0], manifest)
        self.assertTrue(b.anchors.eq(0).all())
        self.assertTrue(b.first_link_rate.isna().all())

    def test_missing_predecessor_and_terminal_code(self):
        x = panel()
        x = x[x.appearance >= 4].copy()
        x["appearance"] -= 3
        x.loc[x.appearance == 1, "end"] = "three_outs"
        a = observed(summarize(x))
        self.assertEqual(a.loc[a.entry == "unknown", "first_link"].sum(), 1)

    def test_seasons_and_strata(self):
        x = pd.concat([panel(), panel().assign(game_id=2, year=2026)])
        a = summarize(x, stratify=True)
        self.assertEqual(set(a.year), {2025, 2026, "all"})
        self.assertEqual(observed(a).anchors.sum(), 8)
        self.assertEqual(observed(a).query("margin == 0").anchors.sum(), 4)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.csv"
            panel().to_csv(path, index=False)
            result = subprocess.check_output(
                [sys.executable, "-m", "pesisresearch.two_out_chains", str(path)], text=True)
        table = pd.read_csv(io.StringIO(result))
        self.assertFalse({"game_id", "draw", "appearance", "player"} & set(table))
        self.assertEqual(observed(table).anchors.sum(), 4)

    def test_joint_matches_single_links(self):
        x = panel()
        # A repeated joker after the first loaded play excludes only the suffix.
        x.loc[x.appearance.isin([5, 6]), "slot"] = 10
        x = pd.concat([x, panel().assign(game_id=2)])
        out = summarize(x)
        for mode in ("raw", "eligible"):
            a = observed(out, mode)
            starts = a[a.s == 19]
            loaded = a[a.entry == "from19"].iloc[0]
            self.assertEqual(starts.first_link.sum(), loaded.anchors)
            for suffix in ("link", "stop", "other", "excluded", "scoring_link"):
                self.assertEqual(starts["repeat_" + suffix].sum(), loaded["first_" + suffix])
        self.assertEqual(observed(out).repeat_excluded.sum(), 1)
        self.assertEqual(observed(out, "raw").repeat_link.sum(), 2)

    def test_no_anchor_strata(self):
        x = panel()
        out = summarize(x[x.appearance <= 2], stratify=True)
        self.assertTrue(len(out) > 0 and out.anchors.eq(0).all())

    def test_draw_and_source_boundaries(self):
        x = panel()
        start = x[x.appearance <= 4]
        tail = x[(x.appearance >= 5) & x.source.eq("sim")].copy()
        tail["appearance"] -= 4
        d = pd.concat([start, tail.assign(draw=2)])
        out = summarize(d)
        self.assertEqual(out[out.s.eq(19)].first_link.sum(), 0)
        self.assertEqual(out[out.entry.eq("from19")].anchors.sum(), 0)
