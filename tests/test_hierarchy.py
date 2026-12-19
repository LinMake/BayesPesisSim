"""Time boundaries, partial pooling and cold starts for the online model."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pesisresearch.hierarchy import prepare, predict


class HierarchyTests(unittest.TestCase):
    def setUp(self):
        dates = pd.to_datetime(["2020-05-01", "2020-05-02", "2020-05-10", "2021-05-01"])
        self.h = pd.DataFrame(
            dict(
                date=dates,
                year=dates.year,
                batter=1,
                pitcher=2,
                opp=3,
                label=[1, 0, 1, 1],
                outs=0,
                role=1,
                home=True,
            )
        )
        self.q = self.h.iloc[2:].drop(columns="label")
        clock = patch(
            "pesisresearch.rates.matches", return_value=self.h.rename(columns={"date": "day"})
        )
        clock.start()
        self.addCleanup(clock.stop)

    def test_no_current_week_or_future(self):
        parameters = [0.2, 0.1, 0.05, 0.8, 0.05]
        before = predict(prepare(self.h, self.q), parameters)
        self.h.loc[2:, "label"] = 0
        after = predict(prepare(self.h, self.q), parameters)
        self.assertEqual(before[0], after[0])
        self.assertGreater(before[1], after[1])

    def test_unknown_batter_and_offseason(self):
        self.h.loc[2, "outs"] = 1
        data = prepare(self.h, self.q)
        keep = predict(data, [0.3, 0, 0, 1, 0])
        reset = predict(data, [0.3, 0, 0, 0, 0])
        self.assertEqual(keep[0], reset[0])
        self.assertGreater(keep[1], reset[1])
        self.assertAlmostEqual(reset[1], 0.5, places=2)
        cold = predict(prepare(self.h, self.q.assign(batter=99)), [0.3, 0, 0, 1, 0])
        np.testing.assert_allclose(cold[1], reset[1])

    def test_sharing_across_out_counts(self):
        self.h.loc[2, "outs"] = 1
        q = self.q.iloc[1:].assign(outs=2)
        data = prepare(self.h, q)
        shared = predict(data, [0.3, 0, 0, 1, 0])
        separate = predict(data, [0, 0, 0, 1, 0.3])
        self.assertGreater(shared[0], separate[0])
