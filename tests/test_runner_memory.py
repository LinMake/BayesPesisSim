"""Offline checks for runner memory: timing, decay, retention and normalization."""
import unittest
import numpy as np
import pandas as pd
from pesisresearch.runner_memory import (
    ARMS,
    adapt,
    batch,
    diagnostics,
    forecasts,
    loglik,
    posterior,
    predictive,
    prior,
    simulate,
)


def synthetic(seed=0, years=(2021, 2022, 2023), runners=8, days=12, per_day=10):
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, 0.5, runners)
    rows = []
    for year in years:
        for d in range(days):
            date = pd.Timestamp(f"{year}-05-15") + pd.Timedelta(days=7 * d + int(d > 6) * 10)
            for k in range(per_day):
                r = int(rng.integers(runners))
                c = rng.uniform(0.2, 0.8)
                y = int(rng.random() < 1 / (1 + np.exp(-(np.log(c / (1 - c)) + skill[r]))))
                rows.append(
                    dict(game_id=f"{date:%Y%m%d}-{k // 4}", date=date, year=year,
                         origin=1 + k % 3, runner=f"r{r}", success=y, context=c)
                )
    return pd.DataFrame(rows)


def one(runner, date, success, context=0.5):
    date = pd.Timestamp(date)
    return dict(game_id=f"{runner}{date:%Y%m%d}", date=date, year=date.year, origin=1,
                runner=runner, success=success, context=context)


def prior_predictive(c):
    return predictive(posterior(np.zeros((len(c), len(prior())))), np.asarray(c))


class RunnerMemoryTests(unittest.TestCase):
    def test_same_day_permutation(self):
        frame = synthetic()
        rng = np.random.default_rng(1)
        shuffled = frame.iloc[rng.permutation(len(frame))]
        for arm in ARMS.values():
            a = pd.Series(simulate(frame, **arm), index=frame.index)
            b = pd.Series(simulate(shuffled, **arm), index=shuffled.index)
            np.testing.assert_allclose(a, b[a.index], rtol=0, atol=1e-12)

    def test_future_outcomes_ignored(self):
        frame = synthetic()
        cut = frame.date.sort_values().unique()[20]
        changed = frame.copy()
        later = changed.date >= cut
        changed.loc[later, "success"] = 1 - changed.loc[later, "success"]
        for arm in ARMS.values():
            a, b = simulate(frame, **arm), simulate(changed, **arm)
            np.testing.assert_array_equal(a[~later.to_numpy()], b[~later.to_numpy()])
            # Same-day forecasts precede that day's outcomes.
            same = (frame.date == cut).to_numpy()
            np.testing.assert_array_equal(a[same], b[same])
            self.assertFalse(np.allclose(a, b))

    def test_debut(self):
        frame = pd.DataFrame(
            [one("a", "2021-06-01", 1), one("a", "2021-06-08", 1), one("b", "2021-06-08", 0, 0.3)]
        )
        for arm in ARMS.values():
            p = simulate(frame, **arm)
            self.assertAlmostEqual(p[2], prior_predictive([0.3])[0])
            self.assertAlmostEqual(p[0], prior_predictive([0.5])[0])
        self.assertGreater(simulate(frame)[1], simulate(frame, daily=False)[1])

    def test_two_absent_seasons(self):
        rows = [one("a", f"2021-06-{d:02d}", 1) for d in range(1, 21)]
        rows += [one("b", "2022-06-01", 0), one("b", "2023-06-01", 0), one("a", "2024-06-01", 1)]
        frame = pd.DataFrame(rows)
        ll = loglik(frame.success[:20], frame.context[:20])

        def expected(weights):
            return predictive(posterior(weights @ ll), np.array([0.5]))[0]

        # Evidence from 2021 crosses three boundaries: retention applies exactly three times.
        p = simulate(frame, retention=0.5)[-1]
        self.assertAlmostEqual(p, expected(np.full(20, 0.5**3)))
        # Seasons without any match still count as boundaries.
        gap = pd.DataFrame(rows[:20] + rows[-1:])
        self.assertAlmostEqual(simulate(gap, retention=0.5)[-1], p)
        # The day clock stops at the final 2021 date, so the offseason adds no day decay.
        age = np.arange(19, -1, -1)
        self.assertAlmostEqual(simulate(frame, half_life=30.0)[-1], expected(np.exp2(-age / 30)))

    def test_no_decay_matches_batch(self):
        frame = synthetic(seed=3)
        end = frame.date.max() + pd.Timedelta(days=1)
        probe = pd.DataFrame(
            [dict(one(r, end, 0, 0.4), game_id="probe") for r in sorted(frame.runner.unique())]
        )
        p = simulate(pd.concat([frame, probe], ignore_index=True))[-len(probe):]
        runners, post = batch(frame)
        np.testing.assert_allclose(p, predictive(post, np.full(len(post), 0.4)), atol=1e-12)
        self.assertTrue((runners == probe.runner).all())

    def test_zero_retention_reverts(self):
        frame = synthetic(seed=4)
        new = frame.year == frame.year.max()
        first = (frame.date == frame[new].date.min()).to_numpy()
        p = simulate(frame, retention=0.0)
        np.testing.assert_allclose(p[first], prior_predictive(frame.context[first]), atol=1e-12)
        self.assertFalse(np.allclose(simulate(frame)[first], p[first]))

    def test_long_history_normalized(self):
        rng = np.random.default_rng(5)
        dates = pd.date_range("2021-05-01", periods=150, freq="D")
        rows = [one("a", d, int(rng.random() < 0.7), 0.5) for d in dates for _ in range(200)]
        frame = pd.DataFrame(rows)
        runners, post = batch(frame)
        self.assertTrue(np.isfinite(post).all())
        self.assertAlmostEqual(post.sum(), 1, places=12)
        p = simulate(frame)
        self.assertTrue(np.isfinite(p).all() and ((p > 0) & (p < 1)).all())
        self.assertAlmostEqual(p[-1], 0.7, delta=0.01)

    def test_adapter_requires_as_of(self):
        frame = pd.DataFrame([one("a", "2021-06-01", 1)]).drop(columns="context")
        frame["opportunity"] = 1
        f = pd.DataFrame(dict(game_id=frame.game_id, opportunity=1, context=0.4,
                              as_of=pd.Timestamp("2021-05-31 23:59")))
        keys = ["game_id", "opportunity"]
        self.assertAlmostEqual(adapt(frame, f, keys).context.iloc[0], 0.4)
        for bad in [pd.Timestamp("2021-06-01 00:00"), pd.NaT]:
            with self.assertRaises(ValueError):
                adapt(frame, f.assign(as_of=bad), keys)
        with self.assertRaises(ValueError):
            adapt(frame, f.iloc[:0], keys)

    def test_diagnostics(self):
        out = forecasts(synthetic(seed=6))
        counts, scores, pairs = diagnostics(out)
        self.assertEqual(set(counts.phase), {"early", "late", "all"})
        self.assertNotIn(2021, set(counts.year))
        total = counts.query("year == 'all' and phase == 'all'").n.iloc[0]
        self.assertEqual(total, (out.year > 2021).sum())
        self.assertTrue(np.isfinite(pairs.log_loss_delta).all())
        self.assertEqual(len(pairs), len(counts) * 7)
        self.assertEqual(len(scores), len(counts) * 8)


if __name__ == "__main__":
    unittest.main()
