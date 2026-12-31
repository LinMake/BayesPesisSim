import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pesisresearch.destination_comparison import compare, _rates, _weights
from pesisresearch.reply_destinations import prepare
from test_reply_destinations import example


def select(out):
    return out[(out.s == 23) & (out.year == "all") & (out.stream == "all") &
               (out["mode"] == "eligible") & (out["sample"] == "full") &
               (out.runs == "all") & (out.destination == "state_23")].iloc[0]


class Comparison(unittest.TestCase):
    def test_direct_and_paired(self):
        # Observed mix 2:1, model mix 1:2. Model success only in the first cell.
        obs = pd.DataFrame(dict(game=[0, 0, 1], cell=[0, 0, 1], outcome=[0, 0, 0]))
        mod = pd.DataFrame(dict(game=[0, 1, 1], cell=[0, 1, 1], outcome=[1, 0, 0]))
        w = np.array([[1, 1], [2, 0], [0, 2]])
        *_, raw, std = _rates(obs, mod, w, 2)
        np.testing.assert_allclose(raw[:, 1], [1/3, 1, 0])
        np.testing.assert_allclose(std[:, 1], [2/3, 1, 0])

    def test_stratified_weights(self):
        games = pd.DataFrame(dict(year=[2023, 2024, 2024, 2025]))
        a = _weights(games, 100, 270037)
        np.testing.assert_array_equal(a, _weights(games, 100, 270037))
        self.assertTrue((a[:, [0, 3]] == 1).all())
        self.assertTrue((a[:, 1:3].sum(axis=1) == 2).all())

    def test_streams_and_draw_invariance(self):
        d, f = example()
        a = select(compare(*prepare(d, f), repeats=25))
        twice = pd.concat([d, d[d.source == "sim"].assign(draw=2)])
        ff = pd.concat([f.assign(stream=0), f[f.source == "sim"].assign(draw=2, stream=1)])
        out = compare(*prepare(twice, ff), repeats=25)
        b = select(out)
        self.assertEqual(set(out.stream), {"all", 0, 1})
        for col in ["model_n", "raw_delta", "std_delta", "std_low", "std_high", "std_valid"]:
            self.assertEqual(a[col], b[col])
        self.assertAlmostEqual(b.std_model, 2/3)
        self.assertEqual(b.std_high, 0)

    def test_empty_support(self):
        d, f = example()
        d.loc[d.source == "sim", "margin"] -= 10
        a = select(compare(*prepare(d, f), repeats=4))
        self.assertTrue(np.isnan(a.std_delta))
        self.assertEqual((a.observed_lost, a.model_lost, a.std_valid), (3, 3, 0))

    def test_season_pooling(self):
        d, f = example()
        rows = pd.concat([d, d.assign(game_id=3, year=2026)])
        fixtures = pd.concat([f, f.assign(game_id=f.game_id + 2, year=2026)])
        out = compare(*prepare(rows, fixtures), repeats=5)
        self.assertEqual(set(out.year), {2025, 2026, "all"})
        self.assertEqual(select(out).observed_n, 6)

    def test_cli(self):
        d, f = example()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            d.to_csv(root / "rows.csv", index=False)
            f.to_csv(root / "fixtures.csv", index=False)
            subprocess.run([sys.executable, "-m", "pesisresearch.destination_comparison",
                            root / "rows.csv", root / "fixtures.csv", root / "out",
                            "--repeats", "10", "--drop-game", "1"], check=True)
            for name in ["destinations", "comparisons", "coverage"]:
                t = pd.read_csv(root / "out" / (name + ".csv"))
                self.assertFalse({"game_id", "draw", "player", "appearance"} & set(t))
                self.assertEqual(set(t.sensitivity), {"full", "excluded"})
                if name == "coverage":
                    self.assertTrue(t[t.sensitivity.eq("excluded")].games.eq(1).all())
                if name == "comparisons":
                    self.assertTrue(t[t.sensitivity.eq("excluded")].std_delta.isna().all())

    def test_partial_support_and_joint_resampling(self):
        o = pd.DataFrame(dict(game=[0, 0, 1], cell=[0, 1, 0], outcome=[1, 0, 0]))
        m = pd.DataFrame(dict(game=[1, 1, 0], cell=[0, 0, 2], outcome=[0, 0, 1]))
        weights = np.array([[1, 1], [2, 0], [0, 2]])
        _, _, so, sm, kept, _, std = _rates(o, m, weights, 2)
        self.assertEqual((so.sum(), sm.sum(), kept), (2, 2, 2))
        self.assertEqual(std[0, 1], -.5)
        self.assertTrue(np.isnan(std[1, 1]))
        self.assertEqual(std[2, 1], 0)
