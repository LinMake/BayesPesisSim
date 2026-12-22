import unittest
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from pesisresearch import scoring_runner as sr


def rows(spec, year=2024, game=1, batter=900, base=0.5, start=1):
    """Deterministic lone-runner-on-third attempts with distinct D keys.

    spec: list of (runner, hits, misses). Every row is a confirmed attempt inside regulation
    (period 0-1, inning 0-3, appearance 1-10).
    """
    out, k = [], start
    for runner, hits, misses in spec:
        for y in [1] * hits + [0] * misses:
            out.append(
                dict(game_id=game + k // 400, period=(k // 200) % 2, inning=(k // 50) % 4,
                     turn=(k // 10) % 5,
                     appearance=1 + k % 10, origin=3, mask=4, year=year,
                     attempt_y=1.0, success_y=float(y), baseline_p=base,
                     runner=runner, batter=batter)
            )
            k += 1
    return pd.DataFrame(out)


def history():
    """Acceptance history: 301 9/10, 302 1/10, same batter, at .5."""
    return rows([(301, 9, 1), (302, 1, 9)])


class FitTest(unittest.TestCase):
    def test_opposite_signs_and_effect_table(self):
        model = sr.fit(history(), 2025)
        e = sr.effects(model)
        self.assertEqual(list(e.columns), sr.EFFECTS)
        self.assertEqual(e.entity_id.tolist(), [301, 302])
        self.assertEqual(e.entity_id.dtype, np.int64)
        self.assertEqual(e.n.tolist(), [10, 10])
        self.assertEqual(e.hits.tolist(), [9, 1])
        a, b = e.delta
        self.assertGreater(a, 0)
        self.assertLess(b, 0)
        self.assertAlmostEqual(a, -b, places=10)
        self.assertTrue((e.field == "runner").all())
        self.assertTrue((e.prior_sd == 0.35).all())
        self.assertTrue(model["converged"])
        self.assertLess(model["gradient"], 1e-9)
        self.assertEqual(model["status"], "fit")
        # Shrunk toward zero relative to the raw logit log(9).
        self.assertLess(a, np.log(9))

    def test_gradient_and_independent_optimizer(self):
        h = pd.concat([rows([(301, 9, 1), (302, 1, 9)], base=0.3),
                       rows([(303, 2, 0), (301, 0, 3)], base=0.8, start=100)])
        model = sr.fit(h, 2025)
        levels = model["ids"]
        offset = sr.logit(h.baseline_p.to_numpy())
        index = np.searchsorted(levels, h.runner.to_numpy())
        y = h.success_y.to_numpy()
        f = lambda d: sr.objective(d, offset, y, index, 0.35)
        rng = np.random.default_rng(5)
        d0 = rng.normal(size=len(levels))
        eps = 1e-6
        numeric = [(f(d0 + eps * e)[0] - f(d0 - eps * e)[0]) / (2 * eps)
                   for e in np.eye(len(levels))]
        np.testing.assert_allclose(f(d0)[1], numeric, rtol=1e-6, atol=1e-6)
        # Independent L-BFGS-B on a hand-written objective.
        def own(d):
            eta = offset + d[index]
            return -(y * eta - np.logaddexp(0, eta)).sum() + (d**2).sum() / (2 * 0.35**2)
        ref = minimize(own, np.zeros(len(levels)), method="L-BFGS-B",
                       options=dict(gtol=1e-12, ftol=1e-15))
        np.testing.assert_allclose(model["delta"], ref.x, atol=1e-6)
        self.assertAlmostEqual(model["objective"], own(model["delta"]), places=10)
        self.assertLessEqual(model["objective"], ref.fun + 1e-12)
        # Exact curvature at the MAP.
        p = expit(offset + model["delta"][index])
        curv = np.bincount(index, weights=p * (1 - p)) + 0.35**-2
        np.testing.assert_allclose(model["sd"], 1 / np.sqrt(curv))

    def test_shrinkage_and_uncertainty(self):
        model = sr.fit(rows([(1, 1, 0), (2, 40, 0)]), 2025)
        e = sr.effects(model).set_index("entity_id")
        self.assertGreater(e.delta[1], 0)
        self.assertGreater(e.delta[2], e.delta[1])
        self.assertLess(e.sd[2], e.sd[1])
        self.assertLess(e.sd[1], 0.35)
        self.assertTrue(np.isfinite(e.delta).all())

    def test_all_success_and_all_failure_are_finite(self):
        for hits, misses in [(30, 0), (0, 30)]:
            model = sr.fit(rows([(7, hits, misses)], base=0.9 if hits else 0.1), 2025)
            d = model["delta"][0]
            self.assertTrue(np.isfinite(d))
            self.assertEqual(np.sign(d), 1 if hits else -1)
            self.assertTrue(model["converged"])

    def test_rare_and_common(self):
        h = pd.concat([rows([(11, 1, 0)]), rows([(12, 200, 200)], start=10)])
        e = sr.effects(sr.fit(h, 2025)).set_index("entity_id")
        self.assertLess(abs(e.delta[12]), 1e-12)
        self.assertGreater(e.sd[11], e.sd[12])

    def test_no_history_fallback(self):
        h = history()
        for cutoff in [2024, 2000]:
            model = sr.fit(h, cutoff)
            self.assertEqual(model["status"], "no_history")
            self.assertTrue(sr.effects(model).empty)
            self.assertEqual(list(sr.effects(model).columns), sr.EFFECTS)
            q = h[["runner"]].assign(origin=3)
            base = np.linspace(0.1, 0.9, len(q))
            np.testing.assert_array_equal(sr.predict(model, q, base, enabled=True), base)
        model = sr.fit(history().iloc[:0], 2025)
        self.assertEqual(model["kept"], 0)

    def test_post_cutoff_invariance(self):
        h = history()
        future = rows([(301, 0, 50), (302, 50, 0)], year=2025, start=200)
        dup = h.assign(year=2026, success_y=1 - h.success_y)  # same keys, later season
        a = sr.effects(sr.fit(h, 2025))
        b = sr.effects(sr.fit(pd.concat([h, future, dup], ignore_index=True), 2025))
        pd.testing.assert_frame_equal(a, b)

    def test_input_and_row_order_invariance(self):
        h = history()
        before = h.copy(deep=True)
        a = sr.effects(sr.fit(h, 2025))
        pd.testing.assert_frame_equal(h, before)
        shuffled = h.sample(frac=1, random_state=3).set_index(np.arange(len(h))[::-1])
        pd.testing.assert_frame_equal(a, sr.effects(sr.fit(shuffled, 2025)))

    def test_hold_unknown_and_exclusion_counts(self):
        h = history()
        extra = rows([(301, 0, 4)], start=300)
        extra.loc[0, ["attempt_y", "success_y"]] = [0.0, np.nan]  # hold, no success label
        extra.loc[1, ["attempt_y", "success_y"]] = [np.nan, np.nan]  # unknown attempt
        extra.loc[2, "success_y"] = np.nan  # attempt with an unknown result
        extra.loc[3, "origin"] = 2  # not the third-alone state
        model = sr.fit(pd.concat([h, extra], ignore_index=True), 2025)
        counts = model["exclusions"].set_index("reason").n
        self.assertEqual(counts["hold"], 1)
        self.assertEqual(counts["unknown_attempt"], 1)
        self.assertEqual(counts["unknown_success"], 1)
        self.assertEqual(counts["not_third_alone"], 1)
        self.assertEqual(counts["kept"], 20)
        self.assertEqual(counts.sum(), model["rows"])
        pd.testing.assert_frame_equal(sr.effects(model), sr.effects(sr.fit(h, 2025)))

    def test_homerun_without_runner_and_mismatch(self):
        h = history()
        extra = rows([(301, 3, 0)], start=400)
        # Batter home run: no starting-runner attribution upstream, so runner is missing.
        extra["runner"] = extra.runner.astype(object)
        extra.loc[0, "runner"] = None
        # A runner equal to the batter is a substituted batter ID.
        extra.loc[1, "runner"] = 900
        extra.loc[2, "runner_check"] = 555
        model = sr.fit(pd.concat([h, extra], ignore_index=True), 2025)
        counts = model["exclusions"].set_index("reason").n
        self.assertEqual(counts["missing_runner"], 1)
        self.assertEqual(counts["runner_mismatch"], 2)
        e = sr.effects(model)
        self.assertNotIn(900, e.entity_id.tolist())
        pd.testing.assert_frame_equal(e, sr.effects(sr.fit(h, 2025)))

    def test_invalid_inputs(self):
        h = history()
        bad = [
            h.drop(columns="baseline_p"),
            pd.concat([h, h.iloc[:1]]),  # duplicate D
            h.assign(baseline_p=1.0),
            h.assign(baseline_p=0.0),
            h.assign(success_y=2.0),
            h.assign(attempt_y=0.0),  # success label on a hold
            h.assign(runner=-4),
            h.assign(runner=301.5),
            h.assign(runner="301"),
            h.assign(runner=np.float32(301)),
            h.assign(year=2024.5),
        ]
        for frame in bad:
            with self.assertRaises(ValueError):
                sr.fit(frame, 2025)
        for sd in [0, -1, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                sr.fit(h, 2025, prior_sd=sd)

    def test_large_ids_are_exact(self):
        big = 2**40 + 1
        h = rows([(big, 9, 1), (big + 1, 1, 9)])
        e = sr.effects(sr.fit(h, 2025))
        self.assertEqual(e.entity_id.tolist(), [big, big + 1])
        self.assertNotEqual(e.delta[0], e.delta[1])
        with self.assertRaises(ValueError):
            sr.ids(np.array([2.0**53 + 2]))
        with self.assertRaises(ValueError):
            sr.ids(np.array([big], np.float32))
        v, missing = sr.ids(pd.array([big, None], dtype="Int64"))
        self.assertEqual(v[0], big)
        self.assertEqual(missing.tolist(), [False, True])

    def test_nullable_float_ids(self):
        """Float64, pandas Float64, Int64 and object missing values next to valid IDs."""
        big = 2**40 + 1
        cases = [
            np.array([301.0, np.nan, big]),
            pd.array([301.0, pd.NA, big], dtype="Float64"),
            pd.array([301, pd.NA, big], dtype="Int64"),
            np.array([301, None, big], dtype=object),
            np.array([301.0, np.nan, big], dtype=object),
            np.array([301, pd.NA, big], dtype=object),
        ]
        for values in cases:
            v, missing = sr.ids(values)
            self.assertEqual(v.dtype, np.int64)
            self.assertEqual(v.tolist(), [301, 0, big])
            self.assertEqual(missing.tolist(), [False, True, False])
            v, missing = sr.ids(pd.Series(values))
            self.assertEqual(v.tolist(), [301, 0, big])
        v, missing = sr.ids(pd.array([pd.NA, pd.NA], dtype="Float64"))
        self.assertEqual(missing.tolist(), [True, True])
        # Exact integer and malformed-ID checks still apply to nullable floats.
        for bad in [pd.array([301.5, pd.NA], dtype="Float64"),
                    pd.array([0.0, pd.NA], dtype="Float64"),
                    pd.array([-3.0], dtype="Float64"),
                    pd.array([2.0**53 + 2], dtype="Float64"),
                    pd.array([np.inf], dtype="Float64"),
                    pd.array([301.0], dtype="Float32")]:
            with self.assertRaises(ValueError):
                sr.ids(bad)

    def test_nullable_float_runner_in_fit(self):
        h = history()
        h["runner"] = pd.array(h.runner, dtype="Float64")
        h.loc[0, "runner"] = pd.NA
        model = sr.fit(h, 2025)
        counts = model["exclusions"].set_index("reason").n
        self.assertEqual(counts["missing_runner"], 1)
        self.assertEqual(model["ids"].tolist(), [301, 302])
        self.assertEqual(model["n"].tolist(), [9, 10])

    def test_regulation_scope(self):
        """Extra periods/innings are excluded before fitting; appearances must be positive."""
        h = history()
        a = sr.fit(h, 2025)
        extra = rows([(202, 1, 0), (301, 0, 3)], start=500)
        extra.loc[0, "period"] = 2  # the reported extra-period success
        extra.loc[1, "period"] = 3
        extra.loc[2, "inning"] = 4
        extra.loc[3, "inning"] = 9
        b = sr.fit(pd.concat([h, extra], ignore_index=True), 2025)
        counts = b["exclusions"].set_index("reason").n
        self.assertEqual(counts["not_regulation"], 4)
        self.assertEqual(counts["kept"], 20)
        self.assertEqual(counts.sum(), b["rows"])
        pd.testing.assert_frame_equal(sr.effects(a), sr.effects(b))
        q = pd.DataFrame(dict(runner=[202], origin=3, mask=4))
        self.assertEqual(sr.predict(b, q, [0.5], True)[0], 0.5)
        # Regulation screening comes before the state check.
        both = rows([(301, 1, 0)], start=600).assign(period=2, origin=2)
        c = sr.fit(pd.concat([h, both], ignore_index=True), 2025)
        self.assertEqual(c["exclusions"].set_index("reason").n["not_regulation"], 1)
        for col, value in [("appearance", 0), ("appearance", -1), ("appearance", 1.5),
                           ("period", -1), ("inning", -1), ("inning", 0.5)]:
            bad = h.copy()
            bad.loc[3, col] = value
            with self.assertRaises(ValueError, msg=(col, value)):
                sr.fit(bad, 2025)

    def test_post_cutoff_invariance_of_new_validations(self):
        """Malformed or extra-period later seasons cannot change or break an earlier fit."""
        h = history()
        a = sr.effects(sr.fit(h, 2025))
        future = rows([(202, 5, 0), (301, 0, 6), (302, 6, 0)], year=2025, start=700)
        future["runner"] = pd.array(future.runner, dtype="Float64")
        future.loc[0, "runner"] = pd.NA
        future.loc[1, "runner"] = 301.5  # malformed ID
        future.loc[2:4, "period"] = 2
        future.loc[5, "inning"] = 6
        future.loc[6, "appearance"] = 0
        future.loc[7, "appearance"] = -2
        future.loc[8, "period"] = -1
        h2 = h.assign(runner=pd.array(h.runner, dtype="Float64"))
        b = sr.effects(sr.fit(pd.concat([h2, future], ignore_index=True), 2025))
        pd.testing.assert_frame_equal(a, b)


class PredictTest(unittest.TestCase):
    def setUp(self):
        self.model = sr.fit(history(), 2025)
        self.d = dict(zip(self.model["ids"], self.model["delta"]))

    def test_inactive_and_boundaries_are_exact(self):
        q = pd.DataFrame(dict(runner=[301, 302, 301, 999], origin=3, mask=4))
        base = np.array([0.3, 0.6, 0.0, 0.2])
        np.testing.assert_array_equal(sr.predict(self.model, q, base), base)
        out = sr.predict(self.model, q, base, enabled=True)
        self.assertEqual(out.dtype, np.float64)
        self.assertAlmostEqual(out[0], expit(sr.logit(0.3) + self.d[301]))
        self.assertAlmostEqual(out[1], expit(sr.logit(0.6) + self.d[302]))
        self.assertEqual(out[2], 0.0)  # boundary preserved
        self.assertEqual(out[3], 0.2)  # unseen runner exact
        out = sr.predict(self.model, q, np.array([1.0, 0.0, 1.0, 1.0]), enabled=True)
        np.testing.assert_array_equal(out, [1.0, 0.0, 1.0, 1.0])

    def test_missing_unsupported_and_query_order(self):
        q = pd.DataFrame(dict(runner=pd.array([301, None, 302, 302], dtype="Int64"),
                              origin=[3, 3, 3, 1], mask=[4, 4, 4, 1]))
        base = np.array([0.4, 0.4, 0.4, 0.4])
        before = q.copy(deep=True)
        out = sr.predict(self.model, q, base, enabled=True)
        pd.testing.assert_frame_equal(q, before)
        self.assertEqual(out[1], 0.4)
        self.assertEqual(out[3], 0.4)
        self.assertGreater(out[0], 0.4)
        self.assertLess(out[2], 0.4)
        order = [2, 0, 3, 1]
        again = sr.predict(self.model, q.iloc[order].reset_index(drop=True), base[order], True)
        np.testing.assert_array_equal(again, out[order])

    def test_zero_effect_and_malformed_query(self):
        model = sr.fit(rows([(5, 10, 10)]), 2025)
        self.assertEqual(model["delta"][0], 0.0)
        q = pd.DataFrame(dict(runner=[5]))
        self.assertEqual(sr.predict(model, q, np.array([0.123456789]), True)[0], 0.123456789)
        for runner in [[0], ["x"], [1.5]]:
            with self.assertRaises(ValueError):
                sr.predict(self.model, pd.DataFrame(dict(runner=runner)), [0.5], True)
        with self.assertRaises(ValueError):
            sr.predict(self.model, q, [0.5, 0.5])
        with self.assertRaises(ValueError):
            sr.predict(self.model, q, [1.5])

    def test_nullable_float_query(self):
        """The reported TypeError: an enabled query with a pandas Float64 runner column."""
        q = pd.DataFrame(dict(runner=pd.array([pd.NA], dtype="Float64"), origin=3))
        np.testing.assert_array_equal(sr.predict(self.model, q, [0.5], True), [0.5])
        q = pd.DataFrame(dict(runner=pd.array([301, pd.NA, 302, 777], dtype="Float64"),
                              origin=3, mask=4))
        base = np.array([0.4, 0.4, 0.4, 0.4])
        out = sr.predict(self.model, q, base, enabled=True)
        self.assertEqual(out[0], expit(sr.logit(0.4) + self.d[301]))
        self.assertEqual(out[1], 0.4)  # missing
        self.assertEqual(out[2], expit(sr.logit(0.4) + self.d[302]))
        self.assertEqual(out[3], 0.4)  # unknown runner contributes zero
        for dtype in ["Int64", object, np.float64]:
            values = [301, None, 302, 777] if dtype is object else [301, np.nan, 302, 777]
            if dtype == "Int64":
                values = pd.array([301, pd.NA, 302, 777], dtype="Int64")
            other = q.assign(runner=pd.Series(values, dtype=None if dtype == "Int64" else dtype))
            np.testing.assert_array_equal(sr.predict(self.model, other, base, True), out)

    def test_non_regulation_query_keeps_baseline(self):
        q = pd.DataFrame(dict(runner=[301, 301, 301, 301, 302], origin=3, mask=4,
                              period=[0, 2, 1, 0, 1], inning=[3, 0, 4, 0, 0],
                              appearance=[1, 1, 1, 0, 7]))
        base = np.array([0.4, 0.4, 0.4, 0.4, 0.4])
        out = sr.predict(self.model, q, base, enabled=True)
        self.assertEqual(out[0], expit(sr.logit(0.4) + self.d[301]))
        np.testing.assert_array_equal(out[1:4], 0.4)  # extra period, extra inning, appearance 0
        self.assertEqual(out[4], expit(sr.logit(0.4) + self.d[302]))
        # Without the columns the scope is not explicit and the effect applies.
        plain = sr.predict(self.model, q.drop(columns=["period", "inning", "appearance"]),
                           base, True)
        np.testing.assert_array_equal(plain[1:4], expit(sr.logit(0.4) + self.d[301]))
        np.testing.assert_array_equal(sr.predict(self.model, q, base), base)


class OwnerTest(unittest.TestCase):
    def setUp(self):
        # Runner 301 starts in slot 3 of game 0 and slot 7 of game 1; joker 302 in slot 12.
        self.model = sr.fit(history(), 2025)
        self.d = dict(zip(self.model["ids"], self.model["delta"]))
        lineup = np.full((2, 2, 12), np.nan)
        lineup[:, :, :] = 1000 + np.arange(48).reshape(2, 2, 12)
        lineup[0, 0, 2] = 301
        lineup[1, 1, 6] = 301
        lineup[0, 1, 11] = 302  # joker, owner index 11
        lineup[1, 0, 4] = np.nan  # missing announced ID
        self.lineup = lineup

    def test_mapping(self):
        before = self.lineup.copy()
        o = sr.owner_offsets(self.model, self.lineup)
        np.testing.assert_array_equal(self.lineup, before)
        self.assertEqual(o.shape, (2, 2, 13))
        self.assertEqual(o.dtype, np.float64)
        self.assertEqual(o[0, 0, 2], self.d[301])
        self.assertEqual(o[1, 1, 6], self.d[301])
        self.assertEqual(o[0, 1, 11], self.d[302])
        self.assertEqual(o[1, 0, 4], 0.0)
        np.testing.assert_array_equal(o[..., 12], 0.0)
        self.assertEqual(np.count_nonzero(o), 3)

    def test_permutation_follows(self):
        o = sr.owner_offsets(self.model, self.lineup)
        perm = np.array([11, 0, 5, 3, 2, 1, 4, 6, 10, 9, 8, 7])
        p = sr.owner_offsets(self.model, self.lineup[..., perm])
        np.testing.assert_array_equal(p[..., :12], o[..., perm])
        swapped = sr.owner_offsets(self.model, self.lineup[::-1, ::-1])
        np.testing.assert_array_equal(swapped, o[::-1, ::-1])

    def test_integer_lineups_and_shape(self):
        ints = np.nan_to_num(self.lineup, nan=5000).astype(np.int64)
        o = sr.owner_offsets(self.model, ints)
        self.assertEqual(o[0, 0, 2], self.d[301])
        for bad in [np.zeros((2, 12)), np.zeros((1, 2, 13)), np.zeros((1, 3, 12))]:
            with self.assertRaises(ValueError):
                sr.owner_offsets(self.model, bad)
        with self.assertRaises(ValueError):
            sr.owner_offsets(self.model, self.lineup.astype(np.float32))

    def test_third_alone_array_lookup(self):
        """Simulated state s = 8*outs + 4 with only third occupied: a pure array lookup."""
        offsets = sr.owner_offsets(self.model, self.lineup)
        parent = 0.42
        game, side, outs = 0, 0, 1
        s = 8 * outs + sr.MASK
        self.assertEqual(s % 8, 4)
        for owners, expected in [((12, 12, 2), self.d[301]), ((12, 12, 12), 0.0)]:
            delta = offsets[game, side, owners[2]]
            self.assertEqual(delta, expected)
            p = parent if delta == 0 else expit(sr.logit(parent) + delta)
            if expected == 0.0:
                self.assertEqual(p, parent)
            else:
                self.assertGreater(p, parent)


if __name__ == "__main__":
    unittest.main()
