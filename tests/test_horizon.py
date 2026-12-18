"""Tests for overlap resolution and independent history switches."""
import sys
import unittest
import pandas as pd
import numpy as np
from bayespesissim.config import ROOT

sys.path.insert(0, str(ROOT / "src"))
from pesisresearch.history import distinguish_copies
from pesisresearch.horizon import tables
from bayespesissim.simulation.batting_roles import kernels


class HorizonTests(unittest.TestCase):
    def test_duplicates(self):
        df = pd.DataFrame(
            dict(
                phase=[1, -1, 1, 2, -1],
                season=[1, 1, 2, 2, 3],
                game_id=[4, 4, 5, 5, 6],
                archive=True,
                duplicate=[True, True, True, True, False],
            )
        )
        fixed = distinguish_copies(df)
        self.assertEqual(fixed.duplicate.tolist(), [False, True, True, True, False])
        self.assertEqual(fixed.legacy_overlap.tolist(), [False, True, False, False, False])

    def test_population_and_role_are_separate(self):
        a = pd.DataFrame(
            dict(
                year=2021,
                date=pd.Timestamp("2021-06-01"),
                game_id=42,
                period=0,
                inning=0,
                turn=0,
                s=range(24),
                runs=0,
                t=24,
                slot=1,
                usable=True,
            )
        )
        both = pd.concat([a.assign(year=2019, date=pd.Timestamp("2019-06-01"), runs=1), a])
        control, _ = tables(both, 2023, 2021, "base")
        np.testing.assert_array_equal(control[-1], kernels(a, True))
        _, p = tables(both, 2023, 2019, "population")
        _, q = tables(both, 2023, 2019, "roles")
        self.assertAlmostEqual(p[1, 0, 1, 24], 0.5)
        self.assertAlmostEqual(q[1, 0, 1, 24], 0)
        self.assertAlmostEqual(q[0, 0, 1, 24], 1 / 122)
