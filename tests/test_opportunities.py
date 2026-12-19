"""Tests for temporal information boundaries and the targeted event intervention."""
from unittest.mock import patch
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
from bayespesissim.config import ROOT

sys.path.insert(0, str(ROOT / "src"))
from pesisresearch.rates import frequencies, player_rate
from pesisresearch.conditional import choose, credit_tables
from bayespesissim.simulation.batting_roles import kernels


class OpportunityTests(unittest.TestCase):
    def setUp(self):
        day = pd.Timestamp("2022-01-01")
        self.history = pd.DataFrame(
            dict(
                date=[day, day + pd.Timedelta(days=7), day + pd.Timedelta(days=14)],
                label=[0, 1, 1],
                outs=0,
                role=0,
                year=2022,
                home=True,
                batter=9,
            )
        )

    def test_strict_cutoff(self):
        h = self.history
        with patch("pesisresearch.rates.matches", return_value=h.rename(columns={"date": "day"})):
            q = h.iloc[1:].copy()
            np.testing.assert_allclose(frequencies(h, q, 0), [0, 0.5])
            np.testing.assert_allclose(frequencies(h, q, 0, 7), [0, 2 / 3])
            np.testing.assert_allclose(
                player_rate(h, q, np.full(2, 0.5), 7, 1), [0.5 / 1.5, 1 / 1.75]
            )
            q["batter"] = 123
            np.testing.assert_allclose(player_rate(h, q, np.full(2, 0.5), 7, 0), [0.5, 0.5])

    def test_conditional_reconstruction(self):
        a = pd.DataFrame(
            dict(
                s=list(range(24)) * 3,
                runs=np.repeat([0, 1, 0], 24),
                t=24,
                slot=1,
                label=np.repeat([0, 1, 2], 24),
            )
        )
        a["mask"] = a.s % 8
        a["outs"] = a.s // 8
        baseline = kernels(a, True)
        start, step, c, q = credit_tables(a[a["mask"] == 1], a, baseline)
        np.testing.assert_allclose(c[:, 130, :], 2 / 3)
        np.testing.assert_allclose(q[:, 130, :], 0.5)
        for rate in [0, 0.5, 1]:
            cdf = start[0, 130, 0] + rate * step[0, 130, 0]
            self.assertAlmostEqual(cdf[-1], 1)
            self.assertTrue((np.diff(cdf) >= -1e-12).all())
            self.assertEqual(
                choose(start[0, 130, 0], step[0, 130, 0], rate, 0.85),
                np.searchsorted(cdf, 0.85, side="right"),
            )
