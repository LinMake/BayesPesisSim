import unittest

import numpy as np
import pandas as pd

from pesisresearch.scoring_finish import BINS, explain, fit, mix, predict

NAN = np.nan


def history(attempt, success, outs=0, slot=1, year=2023, start=1):
    n = len(attempt)
    return pd.DataFrame(
        dict(
            game_id=np.arange(start, start + n),
            period=0,
            inning=0,
            turn=0,
            appearance=1,
            origin=3,
            year=year,
            outs=outs,
            slot=slot,
            attempt_y=np.asarray(attempt, dtype=float),
            success_y=np.asarray(success, dtype=float),
        )
    )


def acceptance():
    # One score, one wound, one ordinary out and ten holds.
    return history([1, 1, 1] + [0] * 10, [1, 0, 0] + [NAN] * 10)


def atoms(n, where):
    cdf = np.zeros((n, BINS))
    cdf[:, where:] = 1.0
    return cdf


def random_cdf(rng, n):
    p = rng.random((n, BINS)) * (rng.random((n, BINS)) < 0.3)
    p[:, 0] += 1e-3
    return np.cumsum(p / p.sum(1, keepdims=True), axis=1)


class FitTests(unittest.TestCase):
    def test_acceptance_global_rate(self):
        model = fit(acceptance(), 2024)
        self.assertAlmostEqual(model["global"]["mean"], 0.375)
        self.assertEqual((model["global"]["alpha"], model["global"]["beta"]), (1.5, 2.5))
        c = model["counts"]
        self.assertEqual((c["attempts"], c["successes"], c["failures"], c["holds"]), (3, 1, 2, 10))

    def test_hierarchical_posteriors(self):
        model = fit(acceptance(), 2024)
        outs = model["outs"].loc[0]
        self.assertAlmostEqual(outs["alpha"], 1 + 30 * 0.375)
        self.assertAlmostEqual(outs["beta"], 2 + 30 * 0.625)
        self.assertEqual(outs["support"], 3)
        m0 = (1 + 30 * 0.375) / 33
        role = model["role"].loc[(0, 0)]
        self.assertAlmostEqual(role["mean"], (1 + 50 * m0) / 53)
        strong = fit(acceptance(), 2024, outs_strength=1, role_strength=2)
        self.assertEqual(strong["strengths"], dict(outs=1.0, role=2.0))
        self.assertAlmostEqual(strong["outs"].loc[0, "mean"], (1 + 0.375) / 4)

    def test_positive_and_negative_cases(self):
        hi = fit(history([1] * 20, [1] * 20), 2024)
        lo = fit(history([1] * 20, [0] * 20), 2024)
        q = pd.DataFrame(dict(outs=[0], slot=[1]))
        self.assertGreater(predict(hi, q, 0.5, True)[0], 0.9)
        self.assertLess(predict(lo, q, 0.5, True)[0], 0.1)

    def test_exclusions_counted(self):
        d = history([1, 1, 0, NAN, 1], [1, 0, NAN, NAN, NAN])
        model = fit(d, 2024)
        c = model["counts"]
        self.assertEqual(
            (c["attempts"], c["holds"], c["unclassified"], c["unresolved"]), (2, 1, 1, 1)
        )

    def test_role_grouping(self):
        d = history([1] * 6, [1, 1, 1, 0, 0, 0], slot=[1, 2, 3, 4, 5, 6])
        model = fit(d, 2024)
        self.assertEqual(list(model["role"].index), [(0, 0), (0, 1)])
        self.assertEqual(model["role"].support.tolist(), [3, 3])

    def test_runs_not_used_as_label(self):
        d = acceptance().assign(runs=0)
        e = acceptance().assign(runs=3)
        pd.testing.assert_frame_equal(fit(d, 2024)["role"], fit(e, 2024)["role"])

    def test_future_contradictions_do_not_change_estimates(self):
        base = fit(acceptance(), 2024)
        future = history([1] * 50, [0] * 50, year=2024, start=100)
        # A malformed future row (success label on a hold) is also ignored.
        bad = history([0], [1], year=2025, start=500)
        later = fit(pd.concat([acceptance(), future, bad], ignore_index=True), 2024)
        self.assertEqual(base["global"], later["global"])
        pd.testing.assert_frame_equal(base["outs"], later["outs"])
        pd.testing.assert_frame_equal(base["role"], later["role"])
        self.assertEqual(later["counts"]["future"], 51)

    def test_input_not_mutated(self):
        d = acceptance().sample(frac=1, random_state=0)
        copy = d.copy()
        fit(d, 2024)
        pd.testing.assert_frame_equal(d, copy)

    def test_malformed_inputs(self):
        cases = {
            "hold label": history([0], [0]),
            "unclassified label": history([NAN], [1]),
            "nonbinary attempt": history([2], [NAN]),
            "nonbinary success": history([1], [0.5]),
            "outs": history([1], [1], outs=3),
            "slot": history([1], [1], slot=0),
            "origin": history([1], [1]).assign(origin=2),
            "mask": history([1], [1]).assign(mask=6),
            "duplicate": pd.concat([history([1], [1])] * 2, ignore_index=True),
            "game id": history([1], [1]).assign(game_id=0),
            "string label": history([1], [1]).assign(success_y=["1"]),
        }
        for name, d in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                fit(d, 2024)
        with self.assertRaises(ValueError):
            fit(acceptance().drop(columns="success_y"), 2024)
        with self.assertRaises(ValueError):
            fit(acceptance(), 2024, outs_strength=0)

    def test_nullable_and_boolean_labels(self):
        d = acceptance()
        e = d.assign(
            attempt_y=d.attempt_y.astype("Int64"), success_y=d.success_y.astype("boolean")
        )
        self.assertEqual(fit(d, 2024)["global"], fit(e, 2024)["global"])


class PredictTests(unittest.TestCase):
    def setUp(self):
        self.model = fit(acceptance(), 2024)
        self.query = pd.DataFrame(dict(outs=[0, 0, 1], slot=[2, 7, 1]))

    def test_disabled_preserves_baseline_exactly(self):
        baseline = np.array([0.1234567890123, 0.2, 0.3])
        for model in (self.model, None):
            out = predict(model, self.query, baseline)
            self.assertEqual(out.dtype, np.float64)
            self.assertEqual(out.tobytes(), baseline.tobytes())
        self.assertIsNot(predict(None, self.query, baseline), baseline)

    def test_fallback_paths(self):
        table = explain(self.model, self.query)
        self.assertEqual(table.path.tolist(), ["role", "outs", "global"])
        out = predict(self.model, self.query, [0.9, 0.9, 0.9], enabled=True)
        self.assertAlmostEqual(out[0], self.model["role"].loc[(0, 0), "mean"])
        self.assertAlmostEqual(out[1], self.model["outs"].loc[0, "mean"])
        self.assertAlmostEqual(out[2], 0.375)

    def test_no_history_keeps_baseline(self):
        empty = fit(history([0, NAN], [NAN, NAN]), 2024)
        self.assertEqual(empty["counts"]["attempts"], 0)
        baseline = np.array([0.31, 0.32, 0.33])
        out = predict(empty, self.query, baseline, enabled=True)
        self.assertEqual(out.tobytes(), baseline.tobytes())
        self.assertEqual(set(explain(empty, self.query).path), {"baseline"})
        future_only = fit(acceptance(), 2023)
        self.assertEqual(future_only["counts"]["train"], 0)

    def test_query_labels_ignored_and_not_mutated(self):
        q = self.query.assign(attempt_y=[1, 0, 1], success_y=[0, NAN, 1])
        copy = q.copy()
        a = predict(self.model, q, 0.5, enabled=True)
        np.testing.assert_array_equal(a, predict(self.model, self.query, 0.5, enabled=True))
        pd.testing.assert_frame_equal(q, copy)

    def test_query_order_and_index_ignored(self):
        q = self.query.iloc[::-1].set_axis([7, 7, 7])
        a = predict(self.model, q, 0.5, enabled=True)
        b = predict(self.model, self.query, 0.5, enabled=True)
        np.testing.assert_array_equal(a, b[::-1])

    def test_invalid_queries(self):
        with self.assertRaises(ValueError):
            predict(self.model, self.query.assign(outs=[0, NAN, 1]), 0.5, True)
        with self.assertRaises(ValueError):
            predict(self.model, self.query, [0.5, 0.5], True)
        with self.assertRaises(ValueError):
            predict(self.model, self.query, 1.5)
        with self.assertRaises(ValueError):
            predict(None, self.query, 0.5, enabled=True)


class MixTests(unittest.TestCase):
    def test_point_mass_weights(self):
        masses = np.array([[0.2, 0.3, 0.3, 0.2]])
        cdf = mix(masses, atoms(1, 50), atoms(1, 100), atoms(1, 10), 0.8)
        p = np.diff(cdf, axis=1, prepend=0)[0]
        np.testing.assert_allclose(p[[10, 50, 100]], [0.5, 0.1, 0.4])
        self.assertAlmostEqual(p.sum(), 1.0)
        self.assertEqual(np.count_nonzero(p), 3)

    def test_q_bounds(self):
        masses = np.array([[0.2, 0.3, 0.3, 0.2]])
        f, s, u = atoms(1, 50), atoms(1, 100), atoms(1, 10)
        np.testing.assert_allclose(mix(masses, f, s, u, 0.0), 0.5 * u + 0.5 * f)
        np.testing.assert_allclose(mix(masses, f, s, u, 1.0), 0.5 * u + 0.5 * s)

    def test_zero_attempted_mass(self):
        rng = np.random.default_rng(0)
        u = random_cdf(rng, 2)
        masses = np.array([[0.4, 0.6, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
        with np.errstate(all="raise"):
            out = mix(masses, random_cdf(rng, 2), random_cdf(rng, 2), u, [0.0, 1.0])
        np.testing.assert_allclose(out, u)

    def test_original_q_restores_parent_and_archived_formula(self):
        rng = np.random.default_rng(1)
        n = 6
        pdfs = [np.diff(random_cdf(rng, n), axis=1, prepend=0) for _ in range(4)]
        masses = rng.dirichlet(np.ones(4), size=n)
        parent = sum(masses[:, [k]] * pdfs[k] for k in range(4)).cumsum(axis=1)
        kept = masses[:, :2].sum(1, keepdims=True)
        unchanged = ((masses[:, [0]] * pdfs[0] + masses[:, [1]] * pdfs[1]) / kept).cumsum(1)
        failure, success = pdfs[2].cumsum(1), pdfs[3].cumsum(1)
        attempted = masses[:, 2:].sum(1)
        rate = masses[:, 3] / attempted
        np.testing.assert_allclose(mix(masses, failure, success, unchanged, rate), parent, atol=1e-12)
        # Archived non-attempt credit_tables parametrization: intercept + q * slope.
        intercept = (kept * np.diff(unchanged, axis=1, prepend=0)
                     + attempted[:, None] * pdfs[2]).cumsum(1)
        slope = (attempted[:, None] * (pdfs[3] - pdfs[2])).cumsum(1)
        q = rng.random(n)
        out = mix(masses, failure, success, unchanged, q)
        np.testing.assert_allclose(out, intercept + q[:, None] * slope, atol=1e-12)
        np.testing.assert_allclose(intercept + rate[:, None] * slope, parent, atol=1e-12)
        from pesisresearch.conditional import choose

        for u in rng.random(20):
            for i in range(n):
                self.assertEqual(
                    choose(out[i], np.zeros(BINS), 0.0, u), choose(intercept[i], slope[i], q[i], u)
                )

    def test_inputs_not_mutated(self):
        masses = np.array([[0.2, 0.3, 0.3, 0.2]])
        f, s, u = atoms(1, 50), atoms(1, 100), atoms(1, 10)
        copies = [a.copy() for a in (masses, f, s, u)]
        mix(masses, f, s, u, 0.8)
        for a, b in zip((masses, f, s, u), copies):
            np.testing.assert_array_equal(a, b)

    def test_invalid_mix(self):
        masses = np.array([[0.2, 0.3, 0.3, 0.2]])
        f, s, u = atoms(1, 50), atoms(1, 100), atoms(1, 10)
        decreasing = f.copy()
        decreasing[0, 60] = 0.5
        short = f[:, :-1]
        partial = f * 0.9
        bad = {
            "masses sum": (masses * 0.9, f, s, u, 0.5),
            "negative mass": (np.array([[0.5, 0.6, -0.1, 0.0]]), f, s, u, 0.5),
            "mass shape": (masses[:, :3], f, s, u, 0.5),
            "monotone": (masses, decreasing, s, u, 0.5),
            "bins": (masses, short, s, u, 0.5),
            "unit": (masses, f, partial, u, 0.5),
            "finite": (masses, f, s, u * np.nan, 0.5),
            "q range": (masses, f, s, u, 1.2),
            "q nan": (masses, f, s, u, np.nan),
            "q shape": (masses, f, s, u, [0.5, 0.5]),
        }
        for name, args in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                mix(*args)


if __name__ == "__main__":
    unittest.main()
