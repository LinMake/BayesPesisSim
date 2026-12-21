"""Offline checks for the repeated paired forecast report."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pesisresearch.metrics import losses
from pesisresearch.simulation_precision import (
    check_streams,
    decide,
    load_run,
    pool,
    report,
    streams,
    validate,
)


def grid(seeds=(1, 2, 3), n=40, trials=1000, odds=True, rng=0):
    """Reference A, identical control B and candidate C with seed-dependent noise."""
    r = np.random.default_rng(rng)
    truth = r.uniform(0.2, 0.8, n)
    day = pd.Timestamp("2025-05-01") + pd.to_timedelta(np.arange(n) // 4, "D")
    fixtures = pd.DataFrame(dict(game_id=np.arange(n) + 100, day=day,
                                 year=2025, result=(r.uniform(size=n) < truth).astype(int)))
    if odds:
        fixtures["odds_home"], fixtures["odds_away"] = 1.9, 1.9
    rows = []
    for s in seeds:
        noise = r.normal(0, 0.03, n)
        for model, p in [("A", truth + noise), ("B", truth + noise), ("C", truth + noise + 0.02)]:
            p = p.clip(0.01, 0.99)
            rows.append(fixtures.assign(model=model, seed=s, trials=trials, prob=p))
    return pd.concat(rows, ignore_index=True)


class SimulationPrecisionTests(unittest.TestCase):
    def test_identical_control(self):
        out = report(grid(), "A", samples=200)
        b = out["paired"].set_index("model").loc["B"]
        for k in ["log_loss_seed_mean", "log_loss_seed_sd", "pooled_log_loss_delta",
                  "pooled_log_loss_low", "pooled_log_loss_high", "brier_seed_max"]:
            self.assertEqual(b[k], 0.0)
        self.assertEqual(b.fixtures, 40)
        self.assertEqual(b.days, 10)
        self.assertEqual(b.seeds, 3)
        d = out["decision_summary"].set_index("model")
        self.assertEqual(d.loc["A", "changed"], d.loc["B", "changed"])

    def test_repetitions_are_not_fixtures(self):
        f = grid(seeds=range(6))
        out = report(f, "A", samples=100)
        self.assertEqual(out["paired"].fixtures.unique().tolist(), [40])
        self.assertEqual(out["pooled_scores"].n.unique().tolist(), [40])
        self.assertEqual(len(pool(validate(f))), 40)

    def test_opposite_seed_effects(self):
        f = grid(seeds=(1, 2))
        a = f[f.model == "A"].prob.to_numpy()
        c = f.model.eq("C")
        toward = np.where(f.result[c].eq(1), 0.1, -0.1)
        f.loc[c, "prob"] = a + np.where(f.seed[c].eq(1), toward, -toward)
        out = report(f, "A", samples=100)["paired"].set_index("model").loc["C"]
        self.assertGreater(out.log_loss_seed_sd, 0.01)
        self.assertEqual(out.log_loss_seeds_better, 0.5)
        # Pooling cancels the shifts. The date bootstrap then sees no difference at all.
        self.assertAlmostEqual(out.pooled_log_loss_delta, 0.0, places=12)
        self.assertAlmostEqual(out.pooled_log_loss_high, 0.0, places=12)

    def test_pooling_before_scoring(self):
        f = pd.DataFrame(dict(game_id=1, day="2025-06-01", year=2025, result=1, model="A",
                              seed=[1, 2], trials=100, prob=[0.2, 0.8]))
        out = report(f, "A", samples=10)["pooled_scores"].iloc[0]
        self.assertAlmostEqual(out.log_loss, -np.log(0.5))
        self.assertAlmostEqual(out.mean_seed_log_loss, -(np.log(0.2) + np.log(0.8)) / 2)
        self.assertGreater(out.pooling_gain, 0.2)
        self.assertAlmostEqual(out.brier, 0.25)
        self.assertAlmostEqual(out.mean_seed_brier, (0.64 + 0.04) / 2)

    def test_trial_weighted_pool(self):
        f = pd.DataFrame(dict(game_id=1, day="2025-06-01", year=2025, result=1, model="A",
                              seed=[1, 2], trials=[1000, 3000], prob=[0.2, 0.6]))
        self.assertAlmostEqual(pool(validate(f)).A.item(), 0.5)

    def test_prices_around_threshold(self):
        self.assertEqual(decide(0.56, 2.0, 2.0).item(), 1)
        self.assertEqual(decide(0.54, 2.0, 2.0).item(), 0)
        self.assertEqual(decide(0.44, 2.0, 2.0).item(), -1)
        self.assertEqual(decide(0.5, 2.3, 1.5).item(), 1)
        self.assertEqual(decide(0.5, 2.1, 1.5).item(), 0)
        f = grid(seeds=(1, 2), n=4, odds=False)
        f["odds_home"], f["odds_away"] = 2.0, 2.0
        f["prob"] = np.where(f.seed.eq(1), 0.54, 0.56)
        out = report(f, "A", samples=10)
        s = out["decision_summary"].set_index("model")
        self.assertEqual(s.loc["A", "changed"], 1.0)
        self.assertEqual(s.loc["A", "seed_bets_mean"], 2.0)
        self.assertEqual(s.loc["A", "pooled_bets"], 4)  # Pooled 0.55 sits exactly on 10%.
        t = out["decisions"]
        self.assertTrue((t.agree == 0.5).all())
        self.assertFalse(t.reversed.any())

    def test_side_reversal(self):
        f = grid(seeds=(1, 2), n=4, odds=False)
        f["odds_home"], f["odds_away"] = 2.0, 2.0
        f["prob"] = np.where(f.seed.eq(1), 0.3, 0.7)
        t = report(f, "A", samples=10)["decisions"]
        self.assertTrue(t.reversed.all())
        self.assertTrue((t.pooled == 0).all())

    def test_missing_odds(self):
        out = report(grid(odds=False), "A", samples=10)
        self.assertTrue(out["decisions"].empty and out["decision_summary"].empty)
        f = grid()
        f.loc[f.game_id.eq(100), ["odds_home", "odds_away"]] = np.nan
        s = report(f, "A", samples=10)["decision_summary"]
        self.assertEqual(s.priced.unique().tolist(), [39])
        self.assertEqual(s.unpriced.unique().tolist(), [1])
        f.loc[f.game_id.eq(101), "odds_away"] = np.nan
        with self.assertRaisesRegex(ValueError, "one offered price"):
            validate(f)
        with self.assertRaisesRegex(ValueError, "both odds"):
            validate(grid().drop(columns="odds_away"))

    def test_invalid_prices(self):
        for value in (1.0, 0.5, np.inf, -2):
            f = grid()
            f.loc[f.game_id.eq(105), "odds_home"] = value
            with self.assertRaisesRegex(ValueError, "Invalid decimal odds"):
                validate(f)
        f = grid()
        f.loc[f.game_id.eq(105) & f.seed.eq(2), "odds_home"] = 2.5
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            validate(f)

    def test_missing_pairs(self):
        f = grid()
        with self.assertRaisesRegex(ValueError, "Incomplete .* 1 missing"):
            validate(f.drop(index=f.index[(f.model == "C") & (f.seed == 2)][:1]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate(pd.concat([f, f.iloc[:1]]))
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            validate(f.drop(columns="trials"))
        with self.assertRaisesRegex(ValueError, "Unknown reference"):
            report(f, "Z", samples=10)

    def test_conflicting_results(self):
        f = grid()
        f.loc[f.game_id.eq(103) & f.model.eq("C"), "result"] = 1 - f.result
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            validate(f)
        f = grid()
        f.loc[f.game_id.eq(103) & f.seed.eq(3), "day"] = pd.Timestamp("2025-09-01")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            validate(f)

    def test_invalid_inputs(self):
        for column, value, message in [("prob", 1.2, "Probabilities"), ("prob", np.nan, "Missing"),
                                       ("result", 2, "Results"), ("trials", 0, "Trials"),
                                       ("trials", 10.5, "Trials")]:
            f = grid()
            f.loc[f.index[3], column] = value
            with self.assertRaisesRegex(ValueError, message):
                validate(f)
        f = grid()
        f.loc[f.model.eq("C") & f.seed.eq(1), "trials"] = 500
        with self.assertRaisesRegex(ValueError, "matched trials"):
            validate(f)
        f = grid(seeds=(1, 2))
        f.loc[f.seed.eq(2), "prob"] = f.loc[f.seed.eq(1), "prob"].to_numpy()
        with self.assertRaisesRegex(ValueError, "not independent"):
            validate(f)

    def test_scores_match_losses(self):
        f = validate(grid())
        out = report(f, "A", samples=10)
        row = out["seed_scores"].query("model == 'C' and seed == 2").iloc[0]
        x = f[(f.model == "C") & (f.seed == 2)]
        self.assertAlmostEqual(row.log_loss, losses(x.result, x.prob)[0].mean())
        p = out["paired"].set_index("model").loc["C"]
        per = out["seed_scores"].pivot(index="seed", columns="model", values="log_loss")
        self.assertAlmostEqual(p.log_loss_seed_mean, (per.C - per.A).mean())
        self.assertAlmostEqual(p.log_loss_seed_sd, (per.C - per.A).std())
        s = out["spread_summary"].set_index("model")
        self.assertEqual(s.loc["A", "mean_sd"], s.loc["B", "mean_sd"])
        self.assertEqual(s.loc["A", "fixtures"], 40)

    def test_streams(self):
        counts = {2023: 240, 2024: 240, 2025: 240, 2026: 240}
        a = streams(0, counts, 10000)
        self.assertEqual(a["first"].tolist(), [100000000, 110000000, 120000000, 130000000])
        self.assertEqual(a["last"].iloc[0], 100000000 + 2400000 - 1)
        check_streams({0: a, 100_000_000: streams(100_000_000, counts, 10000)})
        # A base seed of 43 shifts 2023 onto the 2024 range. So does offset 10**7.
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            check_streams({0: a, 1: streams(10_000_000, counts, 10000)})
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            check_streams({0: a, 1: streams(1_000_000, counts, 10000)})
        with self.assertRaises(ValueError):
            streams(0, {2027: 10}, 10000)
        with self.assertRaises(ValueError):
            streams(0, {2023: 1001}, 10000)
        with self.assertRaises(ValueError):
            streams(4_200_000_000, {2026: 10}, 10000)

    def test_synchronized_ranges(self):
        from unittest.mock import patch
        from pesisresearch.second import synchronized

        theta = np.zeros((25, 1))
        with patch("pesisresearch.second.games", return_value=(np.zeros(1),)) as run:
            synchronized(1000, 42 + 2024, None, None, None, theta, theta, theta, theta, None,
                         theta, offset=200_000_000)
        starts = sorted(c.args[1] for c in run.call_args_list)
        expected = streams(200_000_000, {2024: 25}, 1000)
        self.assertEqual(starts[0], expected["first"].item())
        self.assertEqual(starts[-1] + 5 * 1000 - 1, expected["last"].item())

    def test_load_run(self):
        f = grid(seeds=(7,), n=6)
        a = f[f.model == "A"].reset_index(drop=True)
        a.loc[3:, "year"] = 2026
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "manifest.json").write_text(
                json.dumps(dict(config=dict(research=dict(trials=1000, simulation_seed=42)))))
            forecasts = a[["game_id", "day", "year", "result"]].assign(A=a.prob)
            forecasts.to_csv(folder / "forecasts.csv", index=False)
            for model in "AC":
                for year, x in a.groupby("year"):
                    x[["game_id"]].assign(prob=x.prob + (model == "C") * 0.01).iloc[::-1].to_csv(
                        folder / f"{year}_{model}.csv", index=False)
            prices = a[["game_id", "day", "result", "odds_home", "odds_away"]].iloc[1:]
            prices.to_csv(folder / "prices.csv", index=False)
            rows = load_run(folder, ["A", "C"], 200_000_000)
            self.assertEqual(len(rows), 12)
            self.assertEqual(rows.seed.unique().tolist(), [200_000_000])
            self.assertEqual(rows.trials.unique().tolist(), [1000])
            self.assertEqual(int(rows.odds_home.isna().sum()), 2)
            got = rows[rows.model == "A"].set_index("game_id").prob
            np.testing.assert_allclose(got.loc[a.game_id], a.prob, rtol=1e-15)
            validate(rows)
            x = a[a.year == 2026][["game_id"]].assign(prob=0.5).iloc[:-1]
            x.to_csv(folder / "2026_C.csv", index=False)
            with self.assertRaisesRegex(ValueError, "differ"):
                load_run(folder, ["C"], 1)
            with self.assertRaisesRegex(ValueError, "Missing annual"):
                load_run(folder, ["D"], 1)
            forecasts.assign(A=forecasts.A + 0.001).to_csv(folder / "forecasts.csv", index=False)
            with self.assertRaisesRegex(ValueError, "differ from forecasts.csv"):
                load_run(folder, ["A"], 1)
            forecasts.to_csv(folder / "forecasts.csv", index=False)
            prices.assign(result=1 - prices.result).to_csv(folder / "prices.csv", index=False)
            with self.assertRaisesRegex(ValueError, "conflict"):
                load_run(folder, ["A"], 1)


if __name__ == "__main__":
    unittest.main()
