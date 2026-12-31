import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pesisresearch.stop_sensitivity import prepare, summarize
from test_stop_evidence import fixture


def loaded(t):
    return t[(t.s == 23) & (t.entry == "all") & (t.departure == "all") &
             (t.period == "all") & (t["mode"] == "eligible") & (t.stream == "all")]


class Sensitivity(unittest.TestCase):
    def test_paired_and_control_once(self):
        d, f, e = fixture()
        a, b, coverage = summarize(*prepare(d, f, e), repeats=40)
        self.assertTrue(coverage.zero_reply.eq(1).all())
        row = loaded(b).iloc[0]
        self.assertAlmostEqual(row.lower, -1/3)
        self.assertEqual(row.upper, 0)
        self.assertGreater(row.lower_valid, 0)
        self.assertLess(row.lower_valid, 40)
        self.assertAlmostEqual(row.lower_p025, row.lower)
        self.assertEqual(loaded(a).origins.tolist(), [3]*4)
        self.assertEqual(set(a.period), {"all", "2024-26", "2025"})

    def test_draw_invariance_and_seed(self):
        d, f, e = fixture()
        first = summarize(*prepare(d, f, e), repeats=20)
        d = pd.concat([d, d[d.source == "sim"].assign(draw=2)])
        f = pd.concat([f.assign(stream=0), f[f.source == "sim"].assign(draw=2, stream=1)])
        second = summarize(*prepare(d, f, e), repeats=20)
        self.assertEqual(set(second[1].stream), {"all", 0, 1})
        pd.testing.assert_frame_equal(first[1], second[1][second[1].stream == "all"]
                                      .reset_index(drop=True))
        self.assertEqual(len(first[0].query("source == 'observed'")),
                         len(second[0].query("source == 'observed'")))

    def test_conflict_sensitivity(self):
        d, f, e = fixture()
        a, _, _ = summarize(*prepare(d, f, e.assign(certificate="conflict")), repeats=0)
        obs = loaded(a).query("source == 'observed'").set_index("conflicts")
        self.assertEqual(obs.loc["exclude", "lower"], 1.)
        self.assertAlmostEqual(obs.loc["unresolved", "lower"], 2/3)
        self.assertTrue(obs.full_rate.eq(2/3).all())

    def test_empty_manifest_coverage(self):
        d, f, _ = fixture()
        a, b, c = summarize(*prepare(d.iloc[:0], f), repeats=2)
        self.assertTrue(a.lower.isna().all() and b.upper.isna().all())
        self.assertTrue(c.zero_reply.eq(2).all())

    def test_cli(self):
        d, f, e = fixture()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for x, name in [(d, "rows"), (f, "fixtures"), (e, "cert")]:
                x.to_csv(root / name, index=False)
            subprocess.run([sys.executable, "-m", "pesisresearch.stop_sensitivity", root/"rows",
                            root/"fixtures", root/"out", "--evidence", root/"cert",
                            "--repeats", "10", "--drop-game", "1"], check=True)
            for name in ["rates", "differences", "coverage"]:
                table = pd.read_csv(root/"out"/(name+".csv"))
                self.assertFalse({"game_id", "draw", "appearance", "player"} & set(table))
                dropped = table[table.sensitivity == "excluded"]
                if name == "coverage":
                    self.assertTrue(dropped.games.eq(1).all())
                else:
                    self.assertTrue(dropped.lower.isna().all())

    def test_pooling_and_loaded_splits(self):
        d, f, e = fixture()
        older = d.assign(year=2023, game_id=3)
        f = pd.concat([f, f[f.game_id == 1].assign(year=2023, game_id=3)])
        a, _, _ = summarize(*prepare(pd.concat([d, older]), f, e), repeats=5)
        obs = a[(a.source == "observed") & (a["mode"] == "raw") &
                (a.conflicts == "exclude") & (a.s == 23)]
        total = obs[(obs.entry == "all") & (obs.departure == "all")].set_index("period")
        self.assertEqual(total.loc["all", "origins"], 6)
        self.assertEqual(total.loc["2024-26", "origins"], 3)
        self.assertAlmostEqual(total.loc["all", "lower"], 4/5)
        subset = obs[(obs.period == "all") & (obs.entry == "from19") &
                     (obs.departure == "scoring")]
        self.assertEqual(subset.link.item(), 2)
