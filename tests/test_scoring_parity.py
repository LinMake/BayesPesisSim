import unittest

import numpy as np
import pandas as pd

from pesisresearch.scoring_parity import BANDS, fit, predict, prior_runs


def half(runs, game=1, period=0, inning=0, turn=0):
    return pd.DataFrame(dict(game_id=game, period=period, inning=inning, turn=turn,
                             appearance=np.arange(1, len(runs)+1), runs=runs))


def history(odd_y, even_y, p=.4, left=1, year=2024, game=1, start=1):
    """Synthetic third-base decisions with odd prior 1 and even prior 2."""
    y = list(odd_y) + list(even_y)
    n = len(y)
    return pd.DataFrame(dict(
        game_id=game, period=0, inning=0, turn=0,
        appearance=np.arange(start, start+n), origin=3, year=year,
        prior=[1]*len(odd_y) + [2]*len(even_y), left=left,
        attempt_y=y, baseline_p=p))


class PriorRunsTests(unittest.TestCase):
    def test_half_and_reset(self):
        a = pd.concat([half([0, 1, 0, 2, 1]), half([4, 0, 0], inning=1)], ignore_index=True)
        np.testing.assert_array_equal(prior_runs(a), [0, 0, 1, 1, 3, 0, 4, 4])
        self.assertEqual(prior_runs(a)[6] % 2, 0)  # four-run play: even afterward

    def test_shuffle_preserves_values_by_key(self):
        a = pd.concat([half([0, 1, 0, 2, 1]), half([1, 1], turn=1), half([3], game=2)],
                      ignore_index=True)
        expected = prior_runs(a)
        s = a.sample(frac=1, random_state=3)
        before = s.copy()
        got = prior_runs(s)
        pd.testing.assert_frame_equal(s, before)
        np.testing.assert_array_equal(got, expected[s.index.to_numpy()])
        s.index = s.index[::-1]  # the index is never an event key
        np.testing.assert_array_equal(prior_runs(s), got)

    def test_current_outcome_cannot_affect_own_prior(self):
        a = half([0, 1, 0, 2, 1])
        base = prior_runs(a)
        for i in range(len(a)):
            b = a.copy()
            b.loc[i, "runs"] += 3
            self.assertEqual(prior_runs(b)[i], base[i])
            np.testing.assert_array_equal(prior_runs(b)[:i+1], base[:i+1])

    def test_malformed(self):
        a = half([0, 1, 0])
        with self.assertRaises(ValueError):  # missing appearance (turn) in a half
            prior_runs(a.drop(index=1))
        with self.assertRaises(ValueError):  # does not start at 1
            prior_runs(a.assign(appearance=a.appearance+1))
        with self.assertRaises(ValueError):  # repeated origins joined into one turn
            prior_runs(pd.concat([a, a.iloc[[1]]], ignore_index=True))
        with self.assertRaises(ValueError):
            prior_runs(a.assign(runs=[0, -1, 0]))
        with self.assertRaises(ValueError):
            prior_runs(a.assign(runs=[0, .5, 0]))
        with self.assertRaises(ValueError):
            prior_runs(a.assign(runs=[0, np.nan, 0]))
        with self.assertRaises(ValueError):
            prior_runs(a.drop(columns="runs"))
        self.assertEqual(len(prior_runs(a.iloc[:0])), 0)


class FitTests(unittest.TestCase):
    def test_positive_negative_and_balanced(self):
        h = history([1]*10, [0]*10)
        m = fit(h, 2025)
        self.assertGreater(m.beta[0], 0)
        out = predict(m, pd.DataFrame(dict(prior=[1, 2], left=1)), [.4, .4], enabled=True)
        self.assertGreater(out[0], .4)
        self.assertLess(out[1], .4)
        mirrored = fit(history([0]*10, [1]*10), 2025)
        self.assertAlmostEqual(mirrored.beta[0], -m.beta[0], places=12)
        balanced = fit(history([1, 1, 0, 0, 0], [1, 1, 0, 0, 0]), 2025)
        self.assertLess(abs(balanced.beta[0]), 1e-12)
        s = m.support.set_index("band").loc["1"]
        self.assertEqual((s.n_odd, s.n_even, s.attempts_odd, s.attempts_even), (10, 10, 10, 0))
        self.assertTrue(s.converged)
        self.assertEqual(s.status, "fitted")
        self.assertGreater(s.curvature, 4)
        # Shrinkage toward zero by the Normal(0, .5^2) prior.
        self.assertLess(m.beta[0], 3)

    def test_one_parity_fallback_and_unsupported_bands(self):
        h = history([1]*10, [])
        m = fit(h, 2025)
        np.testing.assert_array_equal(m.beta, 0)
        support = m.support.set_index("band")
        self.assertEqual(support.loc["1", "status"], "one_parity")
        self.assertEqual(support.loc["4+", "status"], "empty")
        q = pd.DataFrame(dict(prior=[1, 2, 3], left=[1, 2, 7]))
        base = np.array([.1234567891, .37, .999])
        np.testing.assert_array_equal(predict(m, q, base, enabled=True), base)

    def test_bands_are_separate(self):
        h = pd.concat([history([1]*10, [0]*10, left=2),
                       history([0, 1]*5, [0, 1]*5, left=6, start=21)], ignore_index=True)
        m = fit(h, 2025)
        self.assertGreater(m.beta[1], 0)
        self.assertLess(abs(m.beta[3]), 1e-12)
        self.assertEqual(m.beta[0], 0)
        q = pd.DataFrame(dict(prior=[1, 1, 1], left=[1, 2, 12]))
        out = predict(m, q, [.3, .3, .3], enabled=True)
        self.assertEqual(out[0], .3)
        self.assertGreater(out[1], .3)
        self.assertAlmostEqual(out[2], .3, places=12)

    def test_future_contradictions_cannot_change_estimate(self):
        h = history([1]*10, [0]*10)
        m = fit(h, 2025)
        future = history([0]*30, [1]*30, year=2025)  # same D keys, later season
        future["baseline_p"] = np.nan  # invalid future rows are never inspected
        both = pd.concat([h, future], ignore_index=True)
        m2 = fit(both, 2025)
        np.testing.assert_array_equal(m.beta, m2.beta)
        pd.testing.assert_frame_equal(m.support, m2.support)
        self.assertEqual(m2.counts, dict(rows=80, trained=20, excluded_future=60, fitted_bands=1))

    def test_inputs_not_mutated_and_order_irrelevant(self):
        h = history([1]*7 + [0]*3, [0]*8 + [1]*2)
        h["baseline_p"] = np.linspace(.2, .6, len(h))
        before = h.copy()
        m = fit(h, 2025)
        pd.testing.assert_frame_equal(h, before)
        shuffled = fit(h.sample(frac=1, random_state=1), 2025)
        self.assertAlmostEqual(m.beta[0], shuffled.beta[0], places=12)

    def test_malformed_training(self):
        h = history([1]*3, [0]*3)
        with self.assertRaises(ValueError):  # repeated D
            fit(pd.concat([h, h.iloc[[0]]], ignore_index=True), 2025)
        # Same A with a different origin is a distinct D and is allowed.
        fit(pd.concat([h, h.iloc[[0]].assign(origin=2)], ignore_index=True), 2025)
        for column, value in [("attempt_y", .5), ("attempt_y", np.nan), ("baseline_p", 0.),
                              ("baseline_p", 1.), ("baseline_p", np.nan), ("left", 13),
                              ("left", 0), ("prior", -1), ("prior", 1.5), ("year", np.nan)]:
            bad = h.copy()
            bad[column] = bad[column].astype(float)
            bad.loc[2, column] = value
            with self.assertRaises(ValueError, msg=(column, value)):
                fit(bad, 2025)
        with self.assertRaises(ValueError):
            fit(h.assign(attempt_y=h.attempt_y.astype(str)), 2025)
        with self.assertRaises(ValueError):
            fit(h.drop(columns="baseline_p"), 2025)

    def test_empty_training_is_valid_sparse_fallback(self):
        m = fit(history([1]*3, [0]*3, year=2026), 2025)
        np.testing.assert_array_equal(m.beta, 0)
        self.assertEqual(list(m.support.status), ["empty"]*4)
        self.assertEqual(m.counts["trained"], 0)


class PredictTests(unittest.TestCase):
    def setUp(self):
        self.model = fit(history([1]*10, [0]*10), 2025)

    def test_inactive_path_is_exact(self):
        base = np.array([0., 1e-300, .4, 1-1e-16, 1.], dtype=np.float32).astype(float)
        q = pd.DataFrame(dict(prior=[1]*5, left=[1]*5))
        out = predict(self.model, q, base)
        np.testing.assert_array_equal(out, base)
        self.assertEqual(out.dtype, np.float64)
        self.assertIsNot(out, base)

    def test_endpoints_missing_and_no_mutation(self):
        q = pd.DataFrame(dict(prior=[1, 1, np.nan, 1, 2], left=[1, 1, 1, np.nan, 1]),
                         index=[9, 3, 7, 1, 5])
        before = q.copy()
        base = [0., 1., .4, .4, .4]
        out = predict(self.model, q, base, enabled=True)
        pd.testing.assert_frame_equal(q, before)
        np.testing.assert_array_equal(out[:4], [0., 1., .4, .4])
        self.assertLess(out[4], .4)

    def test_invalid_query(self):
        q = pd.DataFrame(dict(prior=[1], left=[1]))
        for kwargs in [dict(query=q, baseline=[.4, .4]), dict(query=q, baseline=[1.2]),
                       dict(query=q.assign(prior=-1), baseline=[.4]),
                       dict(query=q.assign(left=13), baseline=[.4])]:
            with self.assertRaises(ValueError):
                predict(self.model, enabled=True, **kwargs)
        with self.assertRaises(ValueError):
            predict(self.model, q.drop(columns="left"), [.4], enabled=True)

    def test_bands_exported(self):
        self.assertEqual(BANDS, ("1", "2", "3", "4+"))
        self.assertEqual(self.model.beta.shape, (4,))
        self.assertFalse(self.model.beta.flags.writeable)


if __name__ == "__main__":
    unittest.main()
