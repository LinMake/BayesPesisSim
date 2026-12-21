import unittest

import pandas as pd

from pesisresearch.runner_context import seasonal_context


class ContextTest(unittest.TestCase):
    def test_forecast_does_not_read_current_results(self):
        frame = pd.DataFrame(
            [
                dict(
                    year=y,
                    date=f"{y}-05-10",
                    game_id=y,
                    inning=0,
                    period=0,
                    turn=0,
                    appearance=i,
                    runner=i,
                    origin=1,
                    ctx=0,
                    outcome=i % 2,
                )
                for y in range(2021, 2024)
                for i in range(6)
            ]
        )
        events, rates = seasonal_context(frame)
        self.assertEqual(set(events.year), {2022, 2023})
        self.assertTrue((rates.as_of.dt.year < events.year).all())
        frame.loc[frame.year == 2023, "outcome"] = 1
        pd.testing.assert_frame_equal(rates, seasonal_context(frame)[1])
        frame.loc[0, "date"] = "2024-01-01"
        with self.assertRaises(ValueError):
            seasonal_context(frame)
