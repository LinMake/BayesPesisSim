"""Private slot-study input bridge, with synthetic folds and no archived data."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.special import expit

from experiments import residual, workflow


class SlotBridgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lab = Path(tmp.name)
        (self.lab / "player_context").mkdir()
        offsets = [dict(year=y, metric="tag", batter=7, mask=2, mean=.15, size=2*(y-2021))
                   for y in range(2023, 2027)]
        pd.DataFrame(offsets).to_csv(self.lab / "player_context/split_effects.csv", index=False)
        self.d = pd.DataFrame([
            dict(year=y, date=y, game_id=y+100, batter=7, mask=2, period=0, inning=1,
                 turn=0, appearance=i, slot=slot, tag=float(i == 1), has_tag=True)
            for y in range(2021, 2027) for i, slot in enumerate([1., 12.])
        ])

    def predict(self, data, export=True):
        def model(frame, outcome, train):
            # Each training fold uses earlier seasons.
            self.assertLess(frame[train].year.max(), frame[~train].year.min())
            return np.full(len(frame), .5), np.full(len(frame), .6)

        return residual.forward_predictions(dict(d=data, model=model), self.lab,
                                            return_private=export)

    def test_unadjusted_probabilities_keys_and_warmup(self):
        frame, private = self.predict(self.d)
        pd.testing.assert_frame_equal(frame, self.predict(self.d, export=False))
        self.assertEqual(private.columns.tolist(), [
            "event", "year", "trained_through", "player", "mask", "slot", "success",
            "game_id", "execution", "count_only", "role_aware"])
        self.assertEqual(private.year.tolist(), list(np.repeat(range(2022, 2027), 2)))
        self.assertTrue((private.trained_through == private.year - 1).all())
        self.assertTrue(private.event.is_unique)
        self.assertEqual(private.event.iloc[0], "2122:0:1:0:0")
        self.assertEqual(set(private.slot), {1, 12})
        for col in ("player", "slot", "mask", "game_id", "success"):
            self.assertTrue(pd.api.types.is_integer_dtype(private[col]))
        np.testing.assert_allclose(private.execution[:2], .6)
        np.testing.assert_allclose(private.execution[2:], expit(.15))
        self.assertTrue((frame.Residual != frame.Execution).any())
        for exported, predictor in [("execution","Execution"), ("count_only","CountOnly"),
                                    ("role_aware","RoleAware")]:
            np.testing.assert_array_equal(private[exported][2:], frame[predictor])
        self.assertEqual(set(workflow.SCHEMAS["residual"]), {"comparison.csv"})

    def test_duplicate_key(self):
        data = self.d.copy()
        data.loc[data.year == 2026, "appearance"] = 0
        with self.assertRaisesRegex(ValueError, "Duplicate appearance key"):
            self.predict(data)

    def test_missing_key(self):
        incomplete = self.d.drop(columns="inning")
        with self.assertRaisesRegex(ValueError, "Missing appearance key"):
            self.predict(incomplete)
        self.assertEqual(len(self.predict(incomplete, export=False)), 8)

    def test_missing_key_value(self):
        self.d.loc[self.d.year == 2022, "turn"] = np.nan
        with self.assertRaisesRegex(ValueError, "turn"):
            self.predict(self.d)

    def test_missing_tag_excluded(self):
        missing = self.d.iloc[:1].assign(year=2026, tag=np.nan, has_tag=False)
        _, private = self.predict(pd.concat([self.d, missing], ignore_index=True))
        self.assertEqual(len(private), 10)
