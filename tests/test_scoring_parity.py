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
        self.assertEqual(m2.counts, dict(rows=80, trained=20, excluded_future=60,
                                         excluded_origin=0, excluded_state=0,
                                         excluded_period=0, excluded_inning=0, fitted_bands=1))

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


class PopulationTests(unittest.TestCase):
    """Review of eb420ea9: only lone-runner-on-third regulation rows are fitted."""

    def two(self, **columns):
        h = pd.DataFrame(dict(game_id=1, period=0, inning=0, turn=0, appearance=[1, 2],
                              origin=3, year=2024, prior=[1, 0], left=2,
                              attempt_y=[1, 0], baseline_p=.5))
        return h.assign(**columns)

    def test_reported_case_fits_inside_population(self):
        m = fit(self.two(), 2025)
        self.assertAlmostEqual(m.beta[1], .121213, places=5)
        self.assertEqual(fit(self.two(mask=4, outs=[0, 1], s=[4, 12]), 2025).beta[1], m.beta[1])
        # Missing state values are unknown, not out of population.
        self.assertEqual(fit(self.two(mask=[4, np.nan], s=[np.nan, 12]), 2025).beta[1], m.beta[1])

    def test_out_of_population_rows_are_excluded(self):
        for columns, reason in [(dict(origin=1, mask=1), "origin"), (dict(origin=1), "origin"),
                                (dict(origin=2, s=[2, 10]), "origin"),
                                (dict(mask=5), "state"), (dict(s=[13, 21]), "state"),
                                (dict(period=2), "period"), (dict(inning=4), "inning")]:
            m = fit(self.two(**columns), 2025)
            np.testing.assert_array_equal(m.beta, 0, err_msg=str(columns))
            self.assertEqual(m.counts["trained"], 0)
            self.assertEqual(m.counts[f"excluded_{reason}"], 2, msg=str(columns))
            self.assertEqual(list(m.support.status), ["empty"]*4)

    def test_mixed_population_matches_population_only_fit(self):
        inside = history([1]*6 + [0]*4, [0]*7 + [1]*3)
        outside = pd.concat([history([0]*10, [1]*10, game=2).assign(origin=1),
                             history([0]*10, [1]*10, game=3).assign(period=2),
                             history([0]*10, [1]*10, game=4).assign(inning=5)],
                            ignore_index=True)
        m = fit(pd.concat([outside, inside], ignore_index=True), 2025)
        np.testing.assert_array_equal(m.beta, fit(inside, 2025).beta)
        self.assertEqual((m.counts["trained"], m.counts["excluded_origin"],
                          m.counts["excluded_period"], m.counts["excluded_inning"]),
                         (20, 20, 20, 20))

    def test_contradictory_or_malformed_states_rejected(self):
        for columns in [dict(mask=1), dict(mask=8), dict(mask=-1), dict(outs=3),
                        dict(s=24), dict(mask=4, s=[5, 5]), dict(outs=1, s=[4, 4]),
                        dict(origin=0), dict(origin=4), dict(period=-1), dict(mask=[4., .5]),
                        dict(origin=[3., np.nan])]:
            with self.assertRaises(ValueError, msg=str(columns)):
                fit(self.two(**columns), 2025)

    def test_population_checked_after_time_split(self):
        h = self.two()
        future = self.two(year=2025, origin=9, mask=1, period=-1, appearance=[3, 4])
        m = fit(pd.concat([h, future], ignore_index=True), 2025)
        self.assertEqual(m.beta[1], fit(h, 2025).beta[1])
        self.assertEqual(m.counts["excluded_future"], 2)

    def test_fractional_cutoff_rejected(self):
        h = self.two()
        for cutoff in [2024.5, 2025.0001, np.nan, np.inf, "2025", True, None]:
            with self.assertRaises(ValueError, msg=repr(cutoff)):
                fit(h, cutoff)
        self.assertEqual(fit(h, 2025.0).beta[1], fit(h, np.int64(2025)).beta[1])
        self.assertEqual(fit(h, 2025.0).cutoff_year, 2025)


class OneOutcomeTests(unittest.TestCase):
    def test_all_attempts_with_imbalanced_parity_is_neutral(self):
        h = history([1]*9, [1]*3, left=3)
        m = fit(h, 2026)
        np.testing.assert_array_equal(m.beta, 0)
        s = m.support.set_index("band").loc["3"]
        self.assertEqual((s.status, s.n_odd, s.n_even, s.attempts_odd, s.attempts_even),
                         ("one_outcome", 9, 3, 9, 3))
        self.assertEqual(m.counts["fitted_bands"], 0)
        # A non-attempt added only after the cutoff cannot make the band identifiable.
        late = history([], [0], left=3, year=2026, start=13)
        m2 = fit(pd.concat([h, late], ignore_index=True), 2026)
        np.testing.assert_array_equal(m2.beta, 0)
        pd.testing.assert_frame_equal(m.support, m2.support)
        self.assertEqual(m2.counts["excluded_future"], 1)
        q = pd.DataFrame(dict(prior=[1, 2], left=[3, 3]))
        base = np.array([.123456789, .87654321])
        np.testing.assert_array_equal(predict(m2, q, base, enabled=True), base)
        # Once the same non-attempt is in the past the band is fitted.
        self.assertEqual(fit(pd.concat([h, late], ignore_index=True), 2027)
                         .support.set_index("band").loc["3", "status"], "fitted")

    def test_no_attempts_is_neutral(self):
        m = fit(history([0]*2, [0]*8, left=1), 2025)
        np.testing.assert_array_equal(m.beta, 0)
        self.assertEqual(m.support.set_index("band").loc["1", "status"], "one_outcome")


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

    def test_reported_mixed_batch_only_moves_population_row(self):
        """Follow-up on 0d8bbb7e: explicit query context outside the population is ignored."""
        x = pd.DataFrame([dict(
            game_id=1, period=0, inning=0, turn=0, appearance=1, origin=3, year=2024, outs=0,
            slot=1, mask=4, s=4, isolated=True, linked=True, usable=True, quarantined=False,
            unaligned=False, evidence='none', batter=101, state_batter=101, runner=202,
            opp=401, pitcher=301, attempt='confirmed', resolution='score', attempt_y=1,
            success_y=1, baseline_p=.5, prior=1, left=2)])
        q = pd.concat([x, x.assign(appearance=2, attempt_y=0, success_y=np.nan, prior=0)],
                      ignore_index=True)
        test = pd.concat([x, x.assign(origin=1, mask=1, s=1), x.assign(period=2),
                          x.assign(inning=4)], ignore_index=True)
        before = test.copy()
        out = predict(fit(q, 2025), test, np.full(4, .4), True)
        pd.testing.assert_frame_equal(test, before)
        self.assertAlmostEqual(out[0], .41462978, places=7)
        self.assertEqual(out[1:].tolist(), [.4, .4, .4])
        # Moving the population row to the end changes nothing for the others.
        out2 = predict(fit(q, 2025), test.iloc[[1, 2, 3, 0]], np.full(4, .4), True)
        np.testing.assert_array_equal(out2, out[[1, 2, 3, 0]])

    def test_query_context_is_optional_and_partial(self):
        base = np.full(7, .4)
        q = pd.DataFrame(dict(prior=1, left=1, origin=[3, 3, 2, np.nan, 3, 3, 3],
                              mask=[4, np.nan, 2, np.nan, 6, np.nan, 4],
                              s=[12, 4, np.nan, np.nan, np.nan, 13, np.nan],
                              period=[1, 0, 0, 0, 0, 0, np.nan],
                              inning=[3, np.nan, 0, 0, 0, 0, 5]))
        out = predict(self.model, q, base, enabled=True)
        ref = predict(self.model, q[["prior", "left"]], base, enabled=True)
        # Rows 0, 1, 3 are in population or unknown; 2 origin, 4 mask, 5 s, 6 inning are not.
        np.testing.assert_array_equal(out[[0, 1, 3]], ref[[0, 1, 3]])
        self.assertGreater(ref[0], .4)
        self.assertEqual(out[[2, 4, 5, 6]].tolist(), [.4]*4)
        for column in ["origin", "mask", "s", "period", "inning"]:
            single = q[["prior", "left", column]].iloc[[0]]
            self.assertEqual(predict(self.model, single, [.4], True)[0], ref[0], msg=column)

    def test_contradictory_query_context_rejected(self):
        q = pd.DataFrame(dict(prior=[1], left=[1]))
        for columns in [dict(origin=4), dict(mask=8), dict(origin=3, mask=1), dict(s=24),
                        dict(mask=4, s=5), dict(outs=1, s=4), dict(period=-1),
                        dict(inning=.5), dict(origin=True)]:
            with self.assertRaises(ValueError, msg=str(columns)):
                predict(self.model, q.assign(**columns), [.4], enabled=True)
        # The inactive path stays a pure copy and never inspects the query.
        self.assertEqual(predict(self.model, q.assign(origin=4), [.4]).tolist(), [.4])

    def test_bands_exported(self):
        self.assertEqual(BANDS, ("1", "2", "3", "4+"))
        self.assertEqual(self.model.beta.shape, (4,))
        self.assertFalse(self.model.beta.flags.writeable)


if __name__ == "__main__":
    unittest.main()
