"""Independent checks for base masks, simultaneous events and matched draws."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pesisresearch import tag_history, second
from pesisresearch.conditional import credit_tables, turn
from bayespesissim.simulation.batting_roles import kernels


class AdvanceTests(unittest.TestCase):
    def test_available_jokers(self):
        from pesisresearch.conditional import available_choice

        cdf = np.array([0.2, 0.5, 0.6])
        # With joker 0 unavailable, masses are 0, .3, .1, .4 divided by .8.
        values = [available_choice(cdf, 1, (i + 0.5) / 800) for i in range(800)]
        self.assertEqual([values.count(i) for i in [0, 1, 2, -1]], [0, 300, 100, 400])
        for used in range(8):
            for u in [0.0, 0.1, 0.5, 0.9999]:
                slot = available_choice(cdf, used, u)
                self.assertTrue(slot < 0 or not used & (1 << slot))

    def test_credit_matches_starting_runner(self):
        for base in [1, 2, 3]:
            row = [0] * len(tag_history.FIELDS)
            field = ["first_before", "second_before", "third_before"][base - 1]
            row[tag_history.FIELDS.index(field)] = 12

            def decode(tags):
                game = ([(tags,)],)
                with patch.object(tag_history, "compact", return_value=game), patch.object(
                    tag_history, "replay", return_value=[None] * 4 + [[row]]
                ):
                    return list(tag_history.identities(None, 2020, 1, base))[0][-1]

            success = (0, {"pointhits": base}, [], [12], 0, 0, 0)
            self.assertEqual(decode([success]), 1)
            self.assertEqual(decode([(0, {"pointhitf": base}, [], [12], 0, 0, 0)]), 0)
            for tags in (
                [],
                [success, success],
                [(0, {"pointhits": base}, [], [11], 0, 0, 0)],
                [(0, {"pointhitf": base}, ["paloi kärpäsenä"], [12], 0, 0, 0)],
            ):
                self.assertEqual(decode(tags), 2)

    def test_only_selected_state_changes(self):
        # Start empty, then force exactly one occupied-base transition.
        joker = np.zeros((24, 9, 3))
        skip = np.zeros((3, 9, 9))
        theta = np.zeros(12)
        probs = np.zeros((12, 6))
        probs[:, 3:] = 1.0
        cdf = np.zeros((4, 261, 6, 125))
        cdf[..., 24:] = 1
        slope = np.zeros_like(cdf)
        slope[..., 24:49] = -1
        rate = np.ones(cdf.shape[:-1])
        extra = (cdf, slope, rate, rate)
        base = np.ones((4, 261, 24, 125))
        base[..., :24] = 0
        for target in [2, 4]:
            for state in [1, 2, 3, 4, 5, 6, 7]:
                base[:, :, 0, :] = np.arange(125) >= state
                totals = np.zeros((12, 3))
                runs, _ = turn(base, joker, skip, theta, 0, 0.0, extra, probs, totals, target)
                self.assertEqual(runs, int(state == target))
                self.assertEqual(totals[:, 0].sum(), int(state == target))

    def test_factorization(self):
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
        base = kernels(a, True)
        for mask in [2, 4]:
            start, slope, _, q = credit_tables(a[a["mask"] == mask], a, base, mask)
            np.testing.assert_allclose(
                start + slope * q[..., None], base[:, :, [mask, mask + 8, mask + 16]], atol=1e-12
            )

    def test_chunk_seeds(self):
        data = np.arange(23)

        def fake(n, seed, *args):
            ids = seed + n * np.arange(len(args[3]))
            return ids, ids

        with patch.object(second, "games", side_effect=fake):
            result, _ = second.synchronized(
                10000, 2065, None, None, None, data, data, data, data, None, data
            )
        np.testing.assert_array_equal(result, 100000000 + data * 10000)
