"""Regression checks for matched simulations."""
import unittest
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pesisresearch.stability_mc import overlap
from pesisresearch.precision import FROZEN


class PrecisionTests(unittest.TestCase):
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
