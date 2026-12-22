"""Synthetic checks for hierarchical batter effects on conditional scoring success (task 04)."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pesisresearch import scoring_batter as sb


def events(spec, year=2024, baseline=0.5, start=1):
    """One confirmed attempt per row. spec: list of (batter, successes, attempts)."""
    rows = []
    for batter, hits, n in spec:
        for k in range(n):
            rows.append(dict(batter=batter, success_y=int(k < hits)))
    frame = pd.DataFrame(rows)
    m = len(frame)
    i = np.arange(m)
    frame = frame.assign(
        game_id=start + i // 8,
        period=(i // 4) % 2,
        inning=i % 4,
        turn=0,
        appearance=1,
        origin=3,
        mask=4,
        year=year,
        attempt_y=1,
        baseline_p=baseline,
        slot=1 + i % 12,
    )
    return frame[sb.REQUIRED + ["mask", "slot"]]


def acceptance():
    return events([(101, 8, 10), (102, 2, 10), (103, 80, 100)])


def scalar_map(y, offset, sd):
    """Independent single-batter MAP via bounded scalar minimisation."""

    def f(b):
        eta = offset + b
        return float(np.sum(np.logaddexp(0, eta) - y * eta) + b * b / (2 * sd * sd))

    return minimize_scalar(f, bounds=(-20, 20), method="bounded", options=dict(xatol=1e-12)).x


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.model = sb.fit(acceptance(), 2025)
        self.table = sb.effects(self.model).set_index("entity_id")

    def test_columns_and_counts(self):
        e = sb.effects(self.model)
        self.assertEqual(list(e.columns), sb.COLUMNS)
        self.assertEqual(e.entity_id.dtype, np.int64)
        self.assertEqual(list(e.entity_id), [101, 102, 103])
        self.assertEqual(list(e.n), [10, 10, 100])
        self.assertEqual(list(e.hits), [8, 2, 80])
        self.assertTrue((e.field == "batter").all())
        self.assertTrue((e.prior_sd == 0.25).all())
        self.assertTrue(self.model["converged"])
        self.assertLess(self.model["gradient"], 1e-8)
        self.assertTrue(np.isfinite(self.model["objective"]))
        self.assertEqual(self.model["counts"]["used"], 120)

    def test_symmetric_and_rare_common(self):
        d, s = self.table.delta, self.table.sd
        self.assertGreater(d[101], 0)
        self.assertAlmostEqual(d[101], -d[102], places=12)
        self.assertAlmostEqual(s[101], s[102], places=12)
        self.assertGreater(d[103], d[101])
        self.assertLess(s[103], s[101])
        # Shrinkage: below the unpooled logit(.8).
        self.assertLess(d[103], logit(0.8))
        self.assertTrue((s < 0.25).all())

    def test_unseen_batter_inherits_baseline(self):
        q = pd.DataFrame(dict(batter=[999, 101]))
        p = sb.predict(self.model, q, [0.5, 0.5], enabled=True)
        self.assertEqual(p[0], 0.5)
        self.assertAlmostEqual(p[1], expit(self.table.delta[101]), places=15)

    def test_same_player_two_slots(self):
        q = pd.DataFrame(dict(batter=[103, 103], slot=[3, 11]))
        p = sb.predict(self.model, q, np.array([0.4, 0.4]), enabled=True)
        self.assertEqual(p[0], p[1])
        self.assertEqual(logit(p[0]) - logit(0.4), logit(p[1]) - logit(0.4))
        self.assertAlmostEqual(logit(p[0]) - logit(0.4), self.table.delta[103], places=12)

    def test_expected_equals_actual_gives_zero(self):
        model = sb.fit(events([(7, 8, 10)], baseline=0.8), 2025)
        e = sb.effects(model)
        self.assertAlmostEqual(e.delta[0], 0.0, places=12)
        p = sb.predict(model, pd.DataFrame(dict(batter=[7])), [0.8], enabled=True)
        self.assertAlmostEqual(p[0], 0.8, places=12)

    def test_missing_training_batter_counted(self):
        h = acceptance()
        h["batter"] = h.batter.astype(object)
        h.loc[[0, 1, 2], "batter"] = None
        model = sb.fit(h, 2025)
        self.assertEqual(model["counts"]["missing_batter"], 3)
        self.assertEqual(model["counts"]["used"], 117)
        self.assertEqual(list(sb.effects(model).n), [7, 10, 100])


class EstimationTests(unittest.TestCase):
    def test_independent_objective_check(self):
        rng = np.random.default_rng(4)
        h = events([(11, 3, 9), (12, 12, 13), (13, 0, 4), (14, 25, 40)])
        h["baseline_p"] = rng.uniform(0.2, 0.9, len(h))
        model = sb.fit(h, 2025, prior_sd=0.4)
        for row in sb.effects(model).itertuples():
            part = h[h.batter == row.entity_id]
            ref = scalar_map(part.success_y.to_numpy(float), logit(part.baseline_p.to_numpy()), 0.4)
            self.assertAlmostEqual(row.delta, ref, places=7)

    def test_numerical_gradient_and_curvature(self):
        rng = np.random.default_rng(5)
        index = rng.integers(3, size=50)
        offset = rng.normal(size=50)
        y = (rng.random(50) < 0.6).astype(float)
        precision = np.full(3, 16.0)
        b = rng.normal(size=3)
        value, grad, curvature = sb._objective(b, index, offset, y, precision)
        eps = 1e-6
        for j in range(3):
            e = np.zeros(3)
            e[j] = eps
            hi = sb._objective(b + e, index, offset, y, precision)
            lo = sb._objective(b - e, index, offset, y, precision)
            self.assertAlmostEqual((hi[0].sum() - lo[0].sum()) / (2 * eps), grad[j], places=6)
            self.assertAlmostEqual((hi[1][j] - lo[1][j]) / (2 * eps), curvature[j], places=5)
        # Direct formula for the summed objective.
        eta = offset + b[index]
        direct = np.sum(np.log1p(np.exp(eta)) - y * eta) + 8.0 * np.sum(b * b)
        self.assertAlmostEqual(value.sum(), direct, places=10)

    def test_all_success_and_all_failure_are_finite(self):
        model = sb.fit(events([(1, 30, 30), (2, 0, 30)], baseline=0.6), 2025)
        e = sb.effects(model).set_index("entity_id")
        self.assertTrue(model["converged"])
        self.assertTrue(np.isfinite(e.delta).all() and np.isfinite(e.sd).all())
        self.assertGreater(e.delta[1], 0)
        self.assertLess(e.delta[2], 0)
        self.assertLess(abs(e.delta).max(), 1.0)  # The prior bounds the shift.

    def test_extreme_baseline_and_sparse(self):
        model = sb.fit(events([(1, 1, 1)], baseline=1e-12), 2025)
        self.assertTrue(model["converged"])
        self.assertTrue(np.isfinite(sb.effects(model).delta).all())

    def test_no_history(self):
        h = acceptance()
        model = sb.fit(h, 2024)
        self.assertEqual(model["counts"]["future"], len(h))
        self.assertEqual(model["counts"]["used"], 0)
        e = sb.effects(model)
        self.assertEqual(list(e.columns), sb.COLUMNS)
        self.assertEqual(len(e), 0)
        base = np.array([0.0, 0.3, 1.0])
        p = sb.predict(model, pd.DataFrame(dict(batter=[101, 2, None])), base, enabled=True)
        np.testing.assert_array_equal(p, base)
        empty = sb.fit(acceptance().iloc[:0], 2025)
        self.assertEqual(len(sb.effects(empty)), 0)

    def test_post_cutoff_invariance(self):
        h = acceptance()
        base = sb.effects(sb.fit(h, 2025))
        future = acceptance()
        future["year"] = 2025
        future["success_y"] = 1 - future.success_y  # Contradictory labels.
        future["batter"] = future.batter.replace({101: 102, 102: 101})
        future.loc[0, "baseline_p"] = 0.0  # Would be invalid inside the window.
        both = pd.concat([h, future], ignore_index=True)
        model = sb.fit(both, 2025)
        pd.testing.assert_frame_equal(sb.effects(model), base)
        self.assertEqual(model["counts"]["future"], len(future))
        # Duplicate keys only across the cutoff do not matter either.
        dup = pd.concat([h, h.assign(year=2026)], ignore_index=True)
        pd.testing.assert_frame_equal(sb.effects(sb.fit(dup, 2025)), base)

    def test_separable_and_row_order(self):
        h = acceptance()
        base = sb.effects(sb.fit(h, 2025))
        other = events([(500, 1, 9)], start=1000)
        more = sb.effects(sb.fit(pd.concat([h, other], ignore_index=True), 2025))
        pd.testing.assert_frame_equal(more[more.entity_id != 500].reset_index(drop=True), base)
        shuffled = h.sample(frac=1, random_state=3)
        shuffled.index = np.arange(len(h))[::-1]
        np.testing.assert_allclose(sb.effects(sb.fit(shuffled, 2025)).delta, base.delta, atol=1e-12)

    def test_does_not_mutate(self):
        h = acceptance()
        copy = h.copy()
        model = sb.fit(h, 2025)
        pd.testing.assert_frame_equal(h, copy)
        q = pd.DataFrame(dict(batter=[103, 101]), index=[7, 3])
        qc = q.copy()
        b = np.array([0.2, 0.7])
        sb.predict(model, q, b, enabled=True)
        pd.testing.assert_frame_equal(q, qc)
        np.testing.assert_array_equal(b, [0.2, 0.7])

    def test_exclusion_counts(self):
        h = acceptance()
        extra = events([(101, 0, 6)], start=500)
        extra["attempt_y"] = [0, 0, np.nan, 1, 1, 1]
        extra["success_y"] = [np.nan, np.nan, np.nan, np.nan, 1, 0]
        extra.loc[5, "origin"] = 2
        extra["baseline_p"] = [np.nan, np.nan, np.nan, np.nan, 0.5, np.nan]
        h = pd.concat([h, extra], ignore_index=True)
        h.loc[0, "mask"] = 5
        model = sb.fit(h, 2025)
        c = model["counts"]
        self.assertEqual(
            c,
            dict(rows=126, future=0, not_lone_third=2, hold=2, unknown_attempt=1,
                 unknown_success=1, missing_batter=0, used=120),
        )
        self.assertEqual(sum(v for k, v in c.items() if k not in ("rows", "used")) + c["used"], 126)


class PredictTests(unittest.TestCase):
    def setUp(self):
        self.model = sb.fit(acceptance(), 2025)

    def test_inactive_is_exact(self):
        q = pd.DataFrame(dict(batter=[101, 102, 103]))
        base = np.array([0.0, 0.123456789012345, 1.0])
        p = sb.predict(self.model, q, base, enabled=False)
        self.assertEqual(p.dtype, np.float64)
        np.testing.assert_array_equal(p, base)
        self.assertIsNot(p, base)
        np.testing.assert_array_equal(sb.predict(None, q, base), base)

    def test_boundaries_and_zero_effects_preserved(self):
        q = pd.DataFrame(dict(batter=[101, 101, None, 555]))
        base = np.array([0.0, 1.0, 0.3, 0.7])
        np.testing.assert_array_equal(sb.predict(self.model, q, base, enabled=True), base)

    def test_query_order(self):
        q = pd.DataFrame(dict(batter=[101, 102, 103, 104, 101]))
        base = np.array([0.1, 0.5, 0.6, 0.9, 0.95])
        p = sb.predict(self.model, q, base, enabled=True)
        order = np.array([4, 2, 0, 3, 1])
        r = sb.predict(self.model, q.iloc[order], base[order], enabled=True)
        np.testing.assert_array_equal(r, p[order])
        # The pandas index is not a key.
        q2 = q.set_axis([9, 9, 9, 9, 9])
        np.testing.assert_array_equal(sb.predict(self.model, q2, base, enabled=True), p)

    def test_enters_once_on_logit_scale(self):
        q = pd.DataFrame(dict(batter=[103, 103]))
        base = np.array([0.2, 0.9])
        p = sb.predict(self.model, q, base, enabled=True)
        delta = sb.effects(self.model).set_index("entity_id").delta[103]
        np.testing.assert_allclose(logit(p) - logit(base), delta, atol=1e-12)
        self.assertGreater(p[1], 0.9)
        self.assertLess(p[1], 1.0)

    def test_labels_in_query_ignored(self):
        q = pd.DataFrame(dict(batter=[101, 102]))
        base = [0.5, 0.5]
        a = sb.predict(self.model, q, base, enabled=True)
        b = sb.predict(self.model, q.assign(success_y=[0, 1], attempt_y=1), base, enabled=True)
        np.testing.assert_array_equal(a, b)

    def test_large_ids_are_exact(self):
        big = 2**53 + 1
        h = events([(big, 9, 10), (big + 1, 1, 10)])
        self.assertEqual(h.batter.dtype, np.int64)
        e = sb.effects(sb.fit(h, 2025))
        self.assertEqual(list(e.entity_id), [big, big + 1])
        self.assertGreater(e.delta[0], 0)
        self.assertLess(e.delta[1], 0)
        model = sb.fit(h, 2025)
        p = sb.predict(model, pd.DataFrame(dict(batter=[big + 2, big])), [0.5, 0.5], enabled=True)
        self.assertEqual(p[0], 0.5)
        self.assertGreater(p[1], 0.5)
        obj = sb.predict(
            model, pd.DataFrame(dict(batter=pd.Series([big, None], dtype=object))), [0.5, 0.5], True
        )
        self.assertEqual(obj[0], p[1])
        self.assertEqual(obj[1], 0.5)


class ContextScopeTests(unittest.TestCase):
    """Inference scope matches training: only regulation lone-third rows are shifted when the
    context columns are supplied; batter-only queries shift every row as documented."""

    def setUp(self):
        self.model = sb.fit(events([(101, 1, 1)]), 2025)
        self.delta = sb.effects(self.model).set_index("entity_id").delta[101]
        self.assertGreater(self.delta, 0)
        self.shifted = float(expit(self.delta))

    def predict(self, **columns):
        q = pd.DataFrame(dict(batter=[101] * len(next(iter(columns.values()))), **columns))
        return sb.predict(self.model, q, np.full(len(q), 0.5), enabled=True)

    def test_reported_non_third_rows_keep_parent(self):
        # Review repro: origin=1, mask=1 returned .50769171 instead of .5.
        self.assertEqual(self.predict(origin=[1], mask=[1])[0], 0.5)
        self.assertEqual(self.predict(mask=[1])[0], 0.5)
        self.assertEqual(self.predict(origin=[1])[0], 0.5)

    def test_mixed_state_same_batter(self):
        # Same batter on mask 4 and mask 1, with and without origin: only the eligible row changes.
        with_origin = self.predict(origin=[3, 1], mask=[4, 1])
        without_origin = self.predict(mask=[4, 1])
        for p in (with_origin, without_origin):
            self.assertEqual(p[0], self.shifted)
            self.assertEqual(p[1], 0.5)
        np.testing.assert_array_equal(with_origin, without_origin)

    def test_origin_three_without_lone_mask_keeps_parent(self):
        p = self.predict(origin=[3, 3, 3], mask=[4, 5, 7])
        np.testing.assert_array_equal(p, [self.shifted, 0.5, 0.5])

    def test_non_regulation_period_keeps_parent(self):
        p = self.predict(origin=[3, 3, 3], mask=[4, 4, 4], period=[0, 1, 2])
        np.testing.assert_array_equal(p, [self.shifted, self.shifted, 0.5])

    def test_missing_context_keeps_parent(self):
        p = self.predict(
            origin=pd.Series([3, None, 3, 3], dtype=object),
            mask=pd.Series([4, 4, np.nan, 4], dtype=object),
            period=pd.Series([0, 0, 0, None], dtype=object),
        )
        np.testing.assert_array_equal(p, [self.shifted, 0.5, 0.5, 0.5])

    def test_batter_only_query_shifts_every_row(self):
        q = pd.DataFrame(dict(batter=[101, 101]))
        p = sb.predict(self.model, q, [0.5, 0.2], enabled=True)
        self.assertEqual(p[0], self.shifted)
        np.testing.assert_allclose(logit(p[1]) - logit(0.2), self.delta, atol=1e-12)

    def test_full_state_grid(self):
        grid = pd.DataFrame(
            [(o, m, per) for o in range(1, 5) for m in range(8) for per in range(3)],
            columns=["origin", "mask", "period"],
        )
        q = grid.assign(batter=101)
        base = np.linspace(0.05, 0.95, len(q))
        p = sb.predict(self.model, q, base, enabled=True)
        eligible = ((grid.origin == 3) & (grid["mask"] == 4) & (grid.period <= 1)).to_numpy()
        self.assertEqual(int(eligible.sum()), 2)
        np.testing.assert_array_equal(p[~eligible], base[~eligible])
        np.testing.assert_allclose(logit(p[eligible]) - logit(base[eligible]), self.delta, atol=1e-12)

    def test_malformed_context_rejected(self):
        for col, bad in [("origin", [2.5]), ("mask", ["4"]), ("mask", [8]), ("period", [True]),
                         ("period", [-1]), ("inning", [-1]), ("inning", [1.5]), ("s", [24]),
                         ("s", [-1]), ("s", ["12"])]:
            with self.assertRaises(ValueError, msg=(col, bad)):
                self.predict(**{col: bad})

    def test_inning_outside_fit_keeps_parent(self):
        # Fit accepts innings 0-3 only, so an explicit inning 4 (or a missing inning) is outside
        # the fitted scope.
        p = self.predict(inning=pd.Series([0, 1, 2, 3, 4, 7, None], dtype=object))
        np.testing.assert_array_equal(p, [self.shifted] * 4 + [0.5] * 3)

    def test_state_index_scope(self):
        # s = 8 * outs + mask: only lone-third states 4, 12 and 20 shift.
        s = np.arange(24)
        p = self.predict(s=s)
        eligible = s % 8 == 4
        np.testing.assert_array_equal(p[~eligible], 0.5)
        np.testing.assert_array_equal(p[eligible], self.shifted)
        self.assertEqual(self.predict(s=pd.Series([None], dtype=object))[0], 0.5)

    def test_state_index_consistency(self):
        # Consistent s, mask and outs are accepted; contradictions raise.
        p = self.predict(s=[12, 9], mask=[4, 1], outs=[1, 1])
        np.testing.assert_array_equal(p, [self.shifted, 0.5])
        for extra in [dict(mask=[1]), dict(outs=[0]), dict(mask=[4], outs=[2])]:
            with self.assertRaises(ValueError, msg=extra):
                self.predict(s=[12], **extra)
        # A missing partner value is not a contradiction; the row is just ineligible or unchecked.
        p = self.predict(s=[12, 12], mask=pd.Series([None, 4], dtype=object))
        np.testing.assert_array_equal(p, [0.5, self.shifted])

    def test_owner_mixed_batch(self):
        # Owner's synthetic follow-up fixture on 4e05216b: rows 2-4 (origin 1/mask 1/s 1,
        # period 2, inning 4) previously returned .40740683 for the inning-4 row.
        x = pd.DataFrame([dict(
            game_id=1, period=0, inning=0, turn=0, appearance=1, origin=3, year=2024, outs=0,
            slot=1, mask=4, s=4, isolated=True, linked=True, usable=True, quarantined=False,
            unaligned=False, evidence="none", batter=101, state_batter=101, runner=202, opp=401,
            pitcher=301, attempt="confirmed", resolution="score", attempt_y=1, success_y=1,
            baseline_p=.5, prior=1, left=2)])
        q = pd.concat([x, x.assign(appearance=2, attempt_y=0, success_y=np.nan, prior=0)],
                      ignore_index=True)
        test = pd.concat([x, x.assign(origin=1, mask=1, s=1), x.assign(period=2),
                          x.assign(inning=4)], ignore_index=True)
        model = sb.fit(q, 2025)
        p = sb.predict(model, test, np.full(4, .4), True)
        delta = sb.effects(model).set_index("entity_id").delta[101]
        self.assertGreater(p[0], 0.4)
        np.testing.assert_allclose(logit(p[0]) - logit(0.4), delta, atol=1e-12)
        self.assertEqual(p[1], 0.4)
        self.assertEqual(p[2], 0.4)
        self.assertEqual(p[3], 0.4)

    def test_minimal_queries_still_shift(self):
        # Batter-only and partial-context queries keep working without inning, s or outs.
        for extra in [{}, dict(origin=[3]), dict(mask=[4]), dict(period=[1]), dict(inning=[3]),
                      dict(outs=[2])]:
            q = pd.DataFrame(dict(batter=[101], **extra))
            p = sb.predict(self.model, q, [0.5], enabled=True)
            self.assertEqual(p[0], self.shifted, msg=extra)


class MalformedTests(unittest.TestCase):
    def assertRejects(self, frame, *args, **kw):
        with self.assertRaises(ValueError):
            sb.fit(frame, 2025, *args, **kw)

    def test_malformed_ids(self):
        q = pd.DataFrame
        m = sb.fit(acceptance(), 2025)
        for bad in [
            pd.Series([0], dtype=np.int64),
            pd.Series([-3], dtype=np.int64),
            pd.Series([1.5]),
            pd.Series(["101"], dtype=object),
            pd.Series([True]),
            pd.Series([101], dtype=np.float32),
            pd.Series([float(2**53)]),
            pd.Series([np.inf]),
            pd.Series([np.uint64(2**63)]),
        ]:
            with self.assertRaises(ValueError, msg=repr(bad.tolist())):
                sb.predict(m, q(dict(batter=bad)), [0.5], enabled=True)
        h = acceptance()
        h["batter"] = h.batter.astype(object)
        h.loc[4, "batter"] = "x"
        self.assertRejects(h)
        h = acceptance()
        h["batter"] = h.batter.astype(np.float32)
        self.assertRejects(h)

    def test_malformed_history(self):
        h = acceptance()
        self.assertRejects(pd.concat([h, h.iloc[[0]]], ignore_index=True))  # Duplicate D.
        self.assertRejects(h.drop(columns="baseline_p"))
        for column, value in [
            ("success_y", 2),
            ("attempt_y", 0.5),
            ("baseline_p", 0.0),
            ("baseline_p", 1.0),
            ("baseline_p", np.nan),
            ("period", 2),
            ("inning", 4),
            ("appearance", 0),
            ("game_id", 0),
        ]:
            bad = h.copy()
            bad[column] = bad[column].astype(float)
            bad.loc[0, column] = value
            self.assertRejects(bad)
        hold = h.copy()
        hold.loc[0, "attempt_y"] = 0  # A hold with a success label is inconsistent.
        self.assertRejects(hold)
        unknown = h.copy()
        unknown["attempt_y"] = unknown.attempt_y.astype(float)
        unknown.loc[0, "attempt_y"] = np.nan
        self.assertRejects(unknown)
        self.assertRejects(h, prior_sd=0.0)
        self.assertRejects(h, prior_sd=np.inf)
        with self.assertRaises(ValueError):
            sb.fit(h, 2025.0)

    def test_malformed_predict(self):
        m = sb.fit(acceptance(), 2025)
        q = pd.DataFrame(dict(batter=[101, 102]))
        for base in [[0.5], [0.5, 1.2], [0.5, np.nan], ["0.5", "0.5"], [[0.5, 0.5]]]:
            with self.assertRaises(ValueError):
                sb.predict(m, q, base, enabled=True)
        with self.assertRaises(ValueError):
            sb.predict(m, q.rename(columns=dict(batter="runner")), [0.5, 0.5], enabled=True)
        with self.assertRaises(ValueError):
            sb.predict(None, q, [0.5, 0.5], enabled=True)


class LineupTests(unittest.TestCase):
    def setUp(self):
        self.model = sb.fit(acceptance(), 2025)
        self.delta = sb.effects(self.model).set_index("entity_id").delta

    def table(self):
        # Two games; columns "1".."12" are positions, values are IDs (jokers in "10".."12").
        rows = []
        for game, teams in [(70, ("H", "A")), (71, ("B", "C"))]:
            for team in teams:
                rows.append(dict(game_id=game, team=team, **{s: 900 + int(s) for s in sb.SLOTS}))
        line = pd.DataFrame(rows)
        line.loc[(line.game_id == 70) & (line.team == "A"), "3"] = 101
        line.loc[(line.game_id == 71) & (line.team == "B"), "11"] = 103  # Joker position.
        line.loc[(line.game_id == 71) & (line.team == "C"), "1"] = 102
        line.loc[(line.game_id == 71) & (line.team == "C"), "12"] = 103
        line.loc[(line.game_id == 70) & (line.team == "H"), "10"] = np.nan  # Unused joker slot.
        # Rows stored in a different order than the requested keys.
        return line.iloc[[3, 1, 0, 2]].set_index(["game_id", "team"], verify_integrity=True)

    def test_gather_order(self):
        keys = [(70, "H"), (70, "A"), (71, "B"), (71, "C")]
        d = sb.lineup(self.model, self.table(), keys)
        self.assertEqual(d.shape, (2, 2, 12))
        self.assertEqual(d.dtype, np.float64)
        expected = np.zeros((2, 2, 12))
        expected[0, 1, 2] = self.delta[101]
        expected[1, 0, 10] = self.delta[103]
        expected[1, 1, 0] = self.delta[102]
        expected[1, 1, 11] = self.delta[103]
        np.testing.assert_array_equal(d, expected)
        # Slot numbers (including 10-12) are never IDs: an ID equal to a slot number is just an ID.
        swapped = sb.lineup(self.model, self.table(), [(71, "C"), (71, "B"), (70, "A"), (70, "H")])
        np.testing.assert_array_equal(swapped, expected[::-1, ::-1])
        # Simulated conditional success for a batter in [game, side, slot].
        p = sb.shift(0.55, d[1, 1, 11])
        self.assertAlmostEqual(logit(p) - logit(0.55), self.delta[103], places=12)
        self.assertEqual(sb.shift(0.55, d[0, 0, 0]), 0.55)

    def test_gather_errors(self):
        with self.assertRaises(ValueError):
            sb.lineup(self.model, self.table(), [(70, "H")])
        with self.assertRaises(ValueError):
            sb.lineup(self.model, self.table(), [(70, "H"), (99, "Z")])
        with self.assertRaises(ValueError):
            sb.lineup(self.model, self.table().drop(columns="12"), [(70, "H"), (70, "A")])


if __name__ == "__main__":
    unittest.main()
