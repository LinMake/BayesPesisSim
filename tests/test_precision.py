"""Regression checks for matched simulations."""
import unittest
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pesisresearch.stability_mc import overlap
from pesisresearch.precision import FROZEN


class PrecisionTests(unittest.TestCase):
    def test_seed_ranges(self):
        from unittest.mock import patch
        from pesisresearch.matched import synchronized

        with patch("pesisresearch.matched.games") as run:
            for y in range(2023, 2027):
                synchronized(10000, 42 + y, None, None, None, range(240))
            starts = [c.args[1] for c in run.call_args_list]
            self.assertEqual(starts, [100000000, 110000000, 120000000, 130000000])
            with self.assertRaises(ValueError):
                synchronized(10000, 2065, None, None, None, range(1001))

    def test_noise_settlement(self):
        from pesisresearch.noise import paths
        from bayespesissim.betting.bankroll import settle
        import numpy as np

        f = pd.DataFrame(
            dict(day=[1] * 24 + [2], result=[1, 0] * 12 + [1], odds_home=2.0, odds_away=2.0)
        )
        p = np.column_stack([np.full(len(f), x) for x in (0.1, 0.5, 0.9)])
        balances, _ = paths(f, p)
        for i, col in enumerate(p.T):
            _, wealth = settle(f, col, 1 - col, 0.1, 0.05, 0.25, 1000)
            self.assertAlmostEqual(balances[i], wealth.iloc[-1])

    def test_side_reversal(self):
        a = pd.DataFrame(dict(game_id=[1, 2, 3], home=[True, False, True]))
        b = pd.DataFrame(dict(game_id=[1, 2, 4], home=[False, False, False]))
        x = overlap(a, b)
        self.assertEqual(x["shared"], 1)
        self.assertEqual(x["changed"], 4)
        self.assertAlmostEqual(x["overlap"], 0.2)

    def test_control(self):
        self.assertEqual(FROZEN["HB3"], [0.2, 0.1, 0.05, 1.0, 0.0])
        self.assertEqual(FROZEN["HB5"], [0.2, 0.1, 0.05, 0.8, 0.05])
