"""Regression tests for the joker timing and scoring-attempt instruments."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pesisresearch.scoring_attempt import leader, conserve, estimates
from pesisresearch.conditional import credit_tables, turn
from bayespesissim.simulation.batting_roles import kernels


class AttemptTests(unittest.TestCase):
    def test_leader_excludes_ties_and_unknowns(self):
        ids = np.array([[5, 7, 9], [7, 9, 10], [11, 12, 13]])
        hist = pd.DataFrame(
            dict(batter=[5, 5, 7, 9, 10], confirmed=[True, True, True, True, False])
        )
        selected = leader(ids, hist)
        np.testing.assert_array_equal(selected, [[1, 0, 0], [0, 0, 0], [0, 0, 0]])
        p = np.full((3, 192, 9, 3), 0.15)
        changed = conserve(p, selected)
        self.assertAlmostEqual(changed[0, 0, 2, 0], 0.075)
        np.testing.assert_equal(changed[:, 4:8], p[:, 4:8])
        np.testing.assert_equal(changed[1:], p[1:])

    def test_interpolation_preserves_conditional_success(self):
        t = pd.DataFrame(
            dict(
                s=list(range(24)) * 4,
                runs=np.repeat([0, 1, 1, 0], 24),
                t=24,
                slot=1,
                label=np.repeat([0, 1, 1, 2], 24),
            )
        )
        t["mask"] = t.s % 8
        t["outs"] = t.s // 8
        base = kernels(t, True)
        start, step, success, attempt = credit_tables(t[t["mask"] == 4], t, base, 4, attempt=True)
        np.testing.assert_allclose(success[:, 130], 2 / 3)
        np.testing.assert_allclose(attempt[:, 130], 0.75)
        for q in [0, 0.2, 1]:
            cdf = start[:, 130] + q * step[:, 130]
            np.testing.assert_allclose(cdf[..., 24], 1 - q * 2 / 3)
            np.testing.assert_allclose(cdf[..., -1], 1)

    def test_timing_precedes_selection(self):
        # Empty -> third -> third -> end. First joker is called on reaching third.
        base = np.ones((4, 261, 24, 125))
        base[:, :, 0, :4] = 0
        base[:, :, 4, :24] = 0
        base[3, :, 4, :] = np.arange(125) >= 12
        base[:, :, 12, :24] = 0
        joker = np.zeros((24, 9, 3))
        joker[4] = 1
        cdf = np.zeros((4, 261, 6, 125))
        rate = np.ones(cdf.shape[:-1])
        totals = np.zeros((12, 9))
        turn(
            base,
            joker,
            np.zeros((3, 9, 9)),
            np.zeros(12),
            0,
            0.0,
            (cdf, cdf, rate, rate),
            np.full((12, 6), -1.0),
            totals,
            4,
        )
        np.testing.assert_array_equal(totals[9, 3:], [1, 1, 1, 2, 1, 1])

    def test_unseen_batter(self):
        h = pd.DataFrame(
            dict(slot=[10] * 4, outs=[0] * 4, confirmed=[1, 0, 0, 1], batter=[1, 2, 2, 1])
        )
        q = pd.DataFrame(dict(slot=[10] * 3, outs=[0] * 3, batter=[1, 2, 3]))
        p = estimates(h, q)
        self.assertAlmostEqual(p["Batter"][2], p["Slot"][2])
        self.assertGreater(p["Batter"][0], p["Batter"][1])
