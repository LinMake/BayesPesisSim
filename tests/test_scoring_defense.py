import io
import re
from contextlib import redirect_stdout
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from pesisresearch import scoring_defense as sd

DOC = Path(__file__).resolve().parents[1] / "docs" / "work-orders" / "06-scoring-defense.md"


def rows(cells, year=2024, baseline=0.5, start=1):
    """Lone-third confirmed attempts. cells: list of (pitcher, opp, attempts, hits)."""
    out, g = [], start
    for pitcher, opp, n, hits in cells:
        for k in range(n):
            out.append(
                dict(
                    game_id=g, period=0, inning=1, turn=1, appearance=1, origin=3, year=year,
                    attempt_y=1, success_y=int(k < hits), baseline_p=baseline,
                    pitcher=pitcher, opp=opp,
                )
            )
            g += 1
    return pd.DataFrame(out)


def crossed():
    """Two pitchers x two teams, 20 attempts per cell, hits [[4, 8], [12, 16]]."""
    hits = [[4, 8], [12, 16]]
    return rows([(p, t, 20, hits[p - 1][t - 1]) for p in (1, 2) for t in (1, 2)])


def delta(model, field, entity):
    e = sd.effects(model)
    return float(e[(e.field == field) & (e.entity_id == entity)].delta.iloc[0])


class AcceptanceTests(unittest.TestCase):
    def test_nullable_history_unchanged_by_future_object_labels(self):
        for col in ("success_y", "attempt_y"):
            with self.subTest(col=col):
                h = rows([(1, 2, 2, 1)])
                h["success_y"] = pd.array([1, pd.NA], dtype="Int64")
                if col == "attempt_y":
                    h[col] = pd.array([1, pd.NA], dtype="Int64")
                expected = sd.fit(h, 2025)
                future = rows([(1, 2, 1, 0)], year=2026, start=3)
                future[col] = "bad"
                actual = sd.fit(pd.concat([h, future], ignore_index=True), 2025)
                self.assertEqual(actual["exclusions"]["unknown"], 1)
                self.assertEqual(actual["exclusions"]["used"], 1)
                pd.testing.assert_frame_equal(
                    sd.effects(actual), sd.effects(expected), check_exact=True
                )

    def test_invalid_turn_and_complex_labels(self):
        h = rows([(1, 2, 1, 1)])
        for col, value in (("turn", -1), ("turn", 2), ("success_y", 1+3j), ("attempt_y", 1+2j)):
            with self.subTest(col=col, value=value), self.assertRaises(ValueError):
                sd.fit(h.assign(**{col: value}), 2025)

    def test_crossed_design_orders_pitchers_and_teams(self):
        h = crossed()
        for mode in sd.MODES:
            m = sd.fit(h, 2025, mode=mode)
            self.assertTrue(m["converged"])
            self.assertLessEqual(m["gradient"], sd.GTOL)
            if "pitcher" in m["fields"]:
                self.assertLess(delta(m, "pitcher", 1), 0)
                self.assertLess(delta(m, "pitcher", 1), delta(m, "pitcher", 2))
            if "opp" in m["fields"]:
                self.assertLess(delta(m, "opp", 1), delta(m, "opp", 2))
        e = sd.effects(sd.fit(h, 2025))
        self.assertEqual(list(e.field), ["pitcher", "pitcher", "opp", "opp"])
        self.assertEqual(list(e.entity_id), [1, 2, 1, 2])
        self.assertEqual(list(e.n), [40] * 4)
        self.assertEqual(list(e.hits), [12, 28, 16, 24])
        self.assertTrue((e.sd_method == "diagonal_laplace").all())
        self.assertTrue((e.partners == 2).all())
        self.assertTrue(np.isfinite(e[["delta", "sd", "prior_sd"]].to_numpy()).all())

    def test_shared_integer_in_two_namespaces_does_not_collide(self):
        # ID 1 is both a pitcher and a team, with opposite signs.
        h = rows([(1, 2, 30, 25), (2, 1, 30, 5), (2, 2, 30, 15), (1, 1, 30, 15)])
        m = sd.fit(h, 2025)
        self.assertGreater(delta(m, "pitcher", 1), 0)
        self.assertLess(delta(m, "opp", 1), 0)
        q = pd.DataFrame(dict(pitcher=[1, None], opp=[None, 1]))
        p = sd.predict(m, q, [0.5, 0.5], enabled=True)
        self.assertAlmostEqual(p[0], expit(delta(m, "pitcher", 1)), places=12)
        self.assertAlmostEqual(p[1], expit(delta(m, "opp", 1)), places=12)

    def check_split(self, ps, ts):
        h = rows([(5, 5, 20, 15)])
        m = sd.fit(h, 2025, pitcher_sd=ps, team_sd=ts)
        dp, dt = delta(m, "pitcher", 5), delta(m, "opp", 5)
        self.assertGreater(dp, 0)
        self.assertGreater(dt, 0)
        self.assertAlmostEqual(dp / dt, ps**2 / ts**2, places=6)
        self.assertEqual(m["single_partner"], dict(pitcher=1, opp=1))
        self.assertEqual(list(sd.effects(m).partners), [1, 1])
        return dp, dt

    def test_confounded_pair_splits_by_prior_variance(self):
        dp, dt = self.check_split(0.2, 0.2)
        self.assertAlmostEqual(dp, dt, places=8)
        dp, dt = self.check_split(0.2, 0.4)
        self.assertAlmostEqual(dt / dp, 4.0, places=6)
        self.check_split(0.3, 0.1)

    def test_known_team_unseen_pitcher_and_both_unknown(self):
        m = sd.fit(crossed(), 2025)
        q = pd.DataFrame(dict(pitcher=[99, 99, None, 2], opp=[1, 99, None, 2]))
        b = np.array([0.3, 0.3, 0.3, 0.3])
        p = sd.predict(m, q, b, enabled=True)
        self.assertAlmostEqual(p[0], expit(logit(0.3) + delta(m, "opp", 1)), places=12)
        self.assertEqual(p[1], 0.3)
        self.assertEqual(p[2], 0.3)
        both = delta(m, "pitcher", 2) + delta(m, "opp", 2)
        self.assertAlmostEqual(p[3], expit(logit(0.3) + both), places=12)

    def test_single_field_modes_ignore_other_field(self):
        h = crossed()
        mp = sd.fit(h, 2025, mode="pitcher")
        mt = sd.fit(h, 2025, mode="team")
        self.assertEqual(mp["fields"], ["pitcher"])
        self.assertEqual(mt["fields"], ["opp"])
        self.assertEqual(set(sd.effects(mt).field), {"opp"})
        # Pitcher mode needs no opp column at fit or predict time.
        mp2 = sd.fit(h.drop(columns="opp"), 2025, mode="pitcher")
        pd.testing.assert_frame_equal(
            sd.effects(mp).drop(columns="partners"), sd.effects(mp2).drop(columns="partners")
        )
        q = pd.DataFrame(dict(pitcher=[1]))
        p = sd.predict(mp, q, [0.5], enabled=True)
        self.assertAlmostEqual(p[0], expit(delta(mp, "pitcher", 1)), places=12)
        with self.assertRaises(ValueError):
            sd.predict(mt, q, [0.5], enabled=True)
        # Single-field curvature is diagonal: sd is the exact Laplace value.
        e = sd.effects(mp)
        for _, r in e.iterrows():
            pr = expit(r.delta)
            self.assertAlmostEqual(r.sd, (r.n * pr * (1 - pr) + 0.2**-2) ** -0.5, places=12)

    def test_row_permutation_and_query_order(self):
        h = crossed()
        base = sd.effects(sd.fit(h, 2025))
        perm = h.sample(frac=1, random_state=3)
        perm.index = np.arange(len(perm))[::-1] + 1000
        pd.testing.assert_frame_equal(base, sd.effects(sd.fit(perm, 2025)), rtol=0, atol=1e-12)
        m = sd.fit(h, 2025)
        q = pd.DataFrame(dict(pitcher=[1, 2, 1, 7], opp=[2, 1, 1, None]))
        b = np.array([0.2, 0.4, 0.6, 0.8])
        p = sd.predict(m, q, b, enabled=True)
        order = [3, 1, 0, 2]
        qp = q.iloc[order]
        np.testing.assert_array_equal(sd.predict(m, qp, b[order], enabled=True), p[order])

    def test_home_away_inversion(self):
        # Home team 7 bats against visiting team 9: the defensive ID is 9, never 7.
        good = rows([(3, 9, 10, 8)]).assign(team=7, home=True)
        m = sd.fit(good, 2025)
        self.assertEqual(list(sd.effects(m).query("field == 'opp'").entity_id), [9])
        bad = good.assign(opp=7)
        with self.assertRaisesRegex(ValueError, "inversion"):
            sd.fit(bad, 2025)
        with self.assertRaisesRegex(ValueError, "inversion"):
            sd.predict(m, pd.DataFrame(dict(pitcher=[3], opp=[7], offense=[7])), [0.5], enabled=True)
        p = sd.predict(m, pd.DataFrame(dict(pitcher=[3], opp=[9], offense=[7])), [0.5], enabled=True)
        self.assertGreater(p[0], 0.5)


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        h = rows([(1, 1, 7, 2), (1, 2, 5, 4), (2, 1, 6, 5), (3, 2, 4, 1)], baseline=0.4)
        h.loc[h.index % 3 == 0, "baseline_p"] = 0.7
        self.h = h
        self.m = sd.fit(h, 2025, pitcher_sd=0.3, team_sd=0.15)
        pitcher, opp = h.pitcher.to_numpy(), h.opp.to_numpy()
        p_ix = np.searchsorted(self.m["levels"]["pitcher"], pitcher)
        o_ix = np.searchsorted(self.m["levels"]["opp"], opp)
        n, np_, no = len(h), len(self.m["levels"]["pitcher"]), len(self.m["levels"]["opp"])
        x = np.zeros((n, np_ + no))
        x[np.arange(n), p_ix] = 1
        x[np.arange(n), np_ + o_ix] = 1
        self.x = x
        self.y = h.success_y.to_numpy(float)
        self.off = logit(h.baseline_p.to_numpy())
        self.prec = np.r_[np.full(np_, 0.3**-2), np.full(no, 0.15**-2)]
        self.theta = np.r_[self.m["delta"]["pitcher"], self.m["delta"]["opp"]]

    def test_numerical_gradient(self):
        from scipy import sparse

        x = sparse.csr_matrix(self.x)
        point = np.linspace(-0.4, 0.3, x.shape[1])
        _, grad = sd._objective(point, x, self.y, self.off, self.prec)
        eps = 1e-6
        for j in range(len(point)):
            e = np.zeros_like(point)
            e[j] = eps
            hi = sd._objective(point + e, x, self.y, self.off, self.prec)[0]
            lo = sd._objective(point - e, x, self.y, self.off, self.prec)[0]
            self.assertAlmostEqual((hi - lo) / (2 * eps), grad[j], places=6)

    def test_independent_objective(self):
        # Dense, independently written penalised likelihood minimised by L-BFGS-B.
        def f(w):
            p = 1 / (1 + np.exp(-(self.off + self.x @ w)))
            ll = np.sum(self.y * np.log(p) + (1 - self.y) * np.log(1 - p))
            return -(ll - np.sum(w**2 * self.prec) / 2)

        res = minimize(f, np.zeros(len(self.theta)), method="L-BFGS-B", options=dict(gtol=1e-12))
        np.testing.assert_allclose(res.x, self.theta, atol=1e-5)
        self.assertLessEqual(self.m["objective"], f(res.x) + 1e-9)
        p = expit(self.off + self.x @ self.theta)
        hdiag = (self.x * (p * (1 - p))[:, None]).T @ self.x
        sds = 1 / np.sqrt(np.diag(hdiag) + self.prec)
        np.testing.assert_allclose(np.r_[self.m["sd"]["pitcher"], self.m["sd"]["opp"]], sds)

    def test_convergence_failure_raises(self):
        with mock.patch.object(sd, "MAXITER", 0):
            with self.assertRaisesRegex(ValueError, "converge"):
                sd.fit(self.h, 2025)


class FallbackTests(unittest.TestCase):
    def test_no_history(self):
        empty = crossed().iloc[:0]
        for h in [empty, crossed().assign(year=2030)]:
            m = sd.fit(h, 2025)
            self.assertEqual(m["n"], 0)
            self.assertTrue(sd.effects(m).empty)
            self.assertEqual(list(sd.effects(m).columns), sd.COLUMNS)
            b = np.array([0.0, 0.25, 1.0])
            q = pd.DataFrame(dict(pitcher=[1, 2, 3], opp=[1, 2, 3]))
            np.testing.assert_array_equal(sd.predict(m, q, b, enabled=True), b)

    def test_all_success_and_all_failure(self):
        for hits, sign in [(20, 1), (0, -1)]:
            m = sd.fit(rows([(1, 1, 20, hits), (2, 2, 20, hits)]), 2025)
            e = sd.effects(m)
            self.assertTrue(np.isfinite(e.delta).all())
            self.assertTrue((np.sign(e.delta) == sign).all())
            self.assertTrue((e.delta.abs() < 1).all())

    def test_rare_shrinks_more_than_common(self):
        m = sd.fit(rows([(1, 1, 4, 3), (2, 2, 400, 300)]), 2025, mode="pitcher")
        e = sd.effects(m).set_index("entity_id")
        self.assertGreater(e.delta[1], 0)
        self.assertGreater(e.delta[2], e.delta[1])
        self.assertLess(e.delta[2], logit(0.75))  # shrunk towards the baseline
        self.assertGreater(e.sd[1], e.sd[2])

    def test_post_cutoff_invariance(self):
        h = crossed()
        base = sd.fit(h, 2025)
        # Contradictory future labels, reused keys and malformed values beyond the cutoff.
        future = crossed().assign(year=2025, success_y=lambda d: 1 - d.success_y)
        odd = future.head(2).assign(pitcher="bad", baseline_p=1.0, year=2026)
        later = sd.fit(pd.concat([h, future, odd], ignore_index=True), 2025)
        pd.testing.assert_frame_equal(sd.effects(base), sd.effects(later))
        self.assertEqual(later["exclusions"]["post_cutoff"], 82)
        self.assertEqual(later["exclusions"]["used"], base["exclusions"]["used"])
        # Past rows alone define the fit: an earlier cutoff ignores 2024.
        early = sd.fit(pd.concat([rows([(1, 1, 5, 5)], year=2023, start=900), h]), 2024)
        self.assertEqual(list(sd.effects(early).entity_id), [1, 1])

    def test_inactive_paths_return_exact_baseline(self):
        m = sd.fit(crossed(), 2025)
        q = pd.DataFrame(dict(pitcher=[1, 2, 1], opp=[1, 2, 2]))
        b = [0.1234567890123, 0.0, 1.0]
        for out in [sd.predict(m, q, b), sd.predict(None, q, b, enabled=True)]:
            self.assertEqual(out.dtype, np.float64)
            np.testing.assert_array_equal(out, np.array(b))
        p = sd.predict(m, q, b, enabled=True)
        self.assertNotEqual(p[0], b[0])
        self.assertEqual((p[1], p[2]), (0.0, 1.0))
        # Rows outside the lone-third start are unsupported: exact baseline.
        q2 = q.assign(origin=[2, 3, 3], mask=[4, 4, 5])
        p2 = sd.predict(m, q2, b, enabled=True)
        self.assertEqual(p2[0], b[0])

    def test_exclusion_counts(self):
        h = rows([(1, 1, 10, 6), (2, 2, 10, 3)])
        h.loc[0, "attempt_y"], h.loc[0, "success_y"] = 0, np.nan  # hold
        h.loc[1, "success_y"] = np.nan  # unknown outcome
        h.loc[2, ["attempt_y", "success_y"]] = np.nan  # unknown attempt
        h.loc[3, "origin"] = 2  # not from third
        h["mask"] = 4
        h.loc[4, "mask"] = 6  # third not alone
        h["pitcher"] = h.pitcher.astype(object)
        h.loc[5, "pitcher"] = None  # joint needs both IDs
        h.loc[6, "period"] = 2  # extra period
        h.loc[7, "inning"] = 4  # extra inning
        joint = sd.fit(h, 2025)["exclusions"]
        self.assertEqual(
            joint,
            dict(rows=20, post_cutoff=0, past=20, non_regulation=2, not_lone_third=2, hold=1,
                 unknown=2, missing_id=1, used=12),
        )
        self.assertEqual(list(joint), sd.STAGES)
        team = sd.fit(h, 2025, mode="team")
        self.assertEqual(team["exclusions"]["used"], 13)
        self.assertEqual(sd.effects(team).n.sum(), 13)

    def test_no_input_mutation(self):
        h = crossed()
        h.index = h.index * 7 + 3
        before = h.copy()
        m = sd.fit(h, 2025)
        q = pd.DataFrame(dict(pitcher=[2, 1], opp=[1, None]), index=[10, 5])
        qb = q.copy()
        b = np.array([0.3, 0.6])
        sd.predict(m, q, b, enabled=True)
        pd.testing.assert_frame_equal(h, before)
        pd.testing.assert_frame_equal(q, qb)
        np.testing.assert_array_equal(b, [0.3, 0.6])


class ValidationTests(unittest.TestCase):
    def test_large_ids_stay_exact(self):
        big = 2**62
        h = rows([(big + 1, big + 1, 20, 18), (big + 2, big + 2, 20, 2)])
        m = sd.fit(h, 2025)
        e = sd.effects(m)
        self.assertEqual(e.entity_id.dtype, np.int64)
        self.assertEqual(list(e.entity_id), [big + 1, big + 2] * 2)
        q = pd.DataFrame(dict(pitcher=pd.array([big + 2, None], dtype="Int64"), opp=[None, None]))
        p = sd.predict(m, q, [0.5, 0.5], enabled=True)
        self.assertAlmostEqual(p[0], expit(delta(m, "pitcher", big + 2)), places=12)
        self.assertEqual(p[1], 0.5)
        with self.assertRaises(ValueError):
            sd.predict(m, pd.DataFrame(dict(pitcher=[float(big + 2)], opp=[1])), [0.5], True)
        with self.assertRaises(ValueError):
            sd.predict(m, q.assign(pitcher=q.pitcher.astype("float32")), [0.5, 0.5], True)

    def test_malformed_inputs(self):
        h = crossed()
        bad = {
            "string id": h.assign(pitcher="7"),
            "zero id": h.assign(opp=0),
            "negative id": h.assign(pitcher=-3),
            "fractional id": h.assign(pitcher=1.5),
            "bool id": h.assign(opp=True),
            "duplicate D": pd.concat([h, h.head(1)]),
            "success on hold": h.assign(attempt_y=0),
            "label 2": h.assign(success_y=2),
            "string label": h.assign(attempt_y="1"),
            "baseline 1": h.assign(baseline_p=1.0),
            "baseline 0": h.assign(baseline_p=0.0),
            "baseline nan": h.assign(baseline_p=np.nan),
            "missing year": h.assign(year=np.nan),
            "missing key": h.assign(turn=np.nan),
            "missing column": h.drop(columns="baseline_p"),
        }
        for name, frame in bad.items():
            with self.assertRaises(ValueError, msg=name):
                sd.fit(frame, 2025)
        for kwargs in [dict(mode="both"), dict(pitcher_sd=0), dict(team_sd=np.inf),
                       dict(team_sd=np.nan), dict(pitcher_sd=True)]:
            with self.assertRaises(ValueError, msg=str(kwargs)):
                sd.fit(h, 2025, **kwargs)
        with self.assertRaises(ValueError):
            sd.fit(h, 2025.0)
        m = sd.fit(h, 2025)
        q = pd.DataFrame(dict(pitcher=[1], opp=[1]))
        for b in [[0.5, 0.5], [np.nan], [1.5]]:
            with self.assertRaises(ValueError, msg=str(b)):
                sd.predict(m, q, b, enabled=True)
        with self.assertRaises(ValueError):
            sd.predict(m, q.assign(opp=["X"]), [0.5], enabled=True)

    def test_baseline_on_excluded_rows_is_not_required(self):
        h = crossed()
        h.loc[0, ["attempt_y", "success_y", "baseline_p"]] = [0, np.nan, np.nan]
        m = sd.fit(h, 2025)
        self.assertEqual(m["exclusions"]["hold"], 1)


def one(**changes):
    """One 2024 confirmed lone-third success at baseline .5 for pitcher 301 and opp 401."""
    r = dict(game_id=1, period=0, inning=1, turn=1, appearance=1, origin=3, mask=4, year=2024,
             attempt_y=1, success_y=1, baseline_p=0.5, pitcher=301, opp=401)
    r.update(changes)
    return pd.DataFrame([r])


class ScopeRegressionTests(unittest.TestCase):
    """Round-2 review: defense must apply only inside the regulation lone-third population."""

    Q = pd.DataFrame(dict(pitcher=[301], opp=[401]))

    def test_extra_period_success_is_not_used(self):
        # Reported: period=2 success shifted the prediction to .50980269.
        for change in [dict(period=2), dict(inning=4), dict(period=3, inning=5)]:
            m = sd.fit(one(**change), 2025)
            self.assertEqual(m["n"], 0)
            self.assertEqual(m["exclusions"]["non_regulation"], 1)
            self.assertEqual(sd.effects(m).shape[0], 0)
            np.testing.assert_array_equal(sd.predict(m, self.Q, [0.5], enabled=True), [0.5])
        # The same row in regulation is used (the reported .50980269).
        m = sd.fit(one(), 2025)
        self.assertAlmostEqual(sd.predict(m, self.Q, [0.5], enabled=True)[0], 0.50980269, 8)

    def test_extra_period_history_cannot_change_levels_or_support(self):
        h = crossed().assign(mask=4)
        base = sd.fit(h, 2025)
        # Contradictory labels on extra periods/innings, with new and existing IDs.
        extra = pd.concat(
            [
                crossed().assign(mask=4, period=2, success_y=lambda d: 1 - d.success_y),
                rows([(7, 8, 30, 30)], start=5000).assign(mask=4, inning=4),
                rows([(1, 9, 30, 0)], start=6000).assign(mask=4, period=3, inning=6),
            ],
            ignore_index=True,
        )
        both = sd.fit(pd.concat([h, extra], ignore_index=True), 2025)
        pd.testing.assert_frame_equal(sd.effects(base), sd.effects(both))
        for c in sd.FIELDS:
            np.testing.assert_array_equal(base["levels"][c], both["levels"][c])
            np.testing.assert_array_equal(base["partners"][c], both["partners"][c])
        self.assertEqual(both["single_partner"], base["single_partner"])
        self.assertEqual(both["n"], base["n"])
        self.assertEqual(both["exclusions"]["non_regulation"], len(extra))

    def test_mixed_query_with_and_without_origin(self):
        # Reported: mask=1 without origin returned .50980269 instead of .5.
        m = sd.fit(one(), 2025)
        shifted = sd.predict(m, self.Q, [0.5], enabled=True)[0]
        self.assertNotEqual(shifted, 0.5)
        q = pd.DataFrame(dict(pitcher=[301] * 6, opp=[401] * 6, mask=[4, 1, 4, 4, 4, 0],
                              period=[0, 0, 2, 1, 0, 0], inning=[1, 1, 1, 3, 4, 0]))
        b = np.array([0.5] * 6)
        eligible = [True, False, False, True, False, False]
        expected = np.where(eligible, shifted, 0.5)
        np.testing.assert_array_equal(sd.predict(m, q, b, enabled=True), expected)
        with_origin = q.assign(origin=[3, 3, 3, 1, 3, 3])
        expected[3] = 0.5  # origin 1 is unsupported on its own
        np.testing.assert_array_equal(sd.predict(m, with_origin, b, enabled=True), expected)
        # Each column gates independently; origin alone, mask alone, period alone.
        for col, good, bad in [("origin", 3, 2), ("mask", 4, 5), ("period", 1, 2), ("inning", 3, 4)]:
            out = sd.predict(m, self.Q.assign(**{col: [good]}), [0.5], enabled=True)
            self.assertEqual(out[0], shifted)
            out = sd.predict(m, self.Q.assign(**{col: [bad]}), [0.5], enabled=True)
            self.assertEqual(out[0], 0.5)
        # Pitcher/opp-only queries stay valid, as do single-component ones.
        q = pd.DataFrame(dict(pitcher=[301, None, 999], opp=[401, 401, None]))
        out = sd.predict(m, q, [0.3, 0.3, 0.3], enabled=True)
        self.assertGreater(out[0], out[1])
        self.assertGreater(out[1], 0.3)
        self.assertEqual(out[2], 0.3)

    def test_success_with_unknown_attempt_raises(self):
        for success in [1, 0]:
            with self.assertRaisesRegex(ValueError, "attempt_y is unknown"):
                sd.fit(one(attempt_y=np.nan, success_y=success), 2025)
        # Both unknown is a valid sparse case, counted as unknown.
        m = sd.fit(one(attempt_y=np.nan, success_y=np.nan), 2025)
        self.assertEqual(m["exclusions"]["unknown"], 1)
        # The contradiction is ignored beyond the cutoff.
        later = sd.fit(pd.concat([one(), one(year=2025, attempt_y=np.nan)]), 2025)
        self.assertEqual(later["n"], 1)

    def test_regulation_and_appearance_validation(self):
        for change, pattern in [
            (dict(appearance=0), "appearance numbers must be positive"),
            (dict(appearance=-1), "appearance numbers must be positive"),
            (dict(appearance=1.5), "appearance: non-integer"),
            (dict(period=-1), "period: negative"),
            (dict(inning=-1), "inning: negative"),
            (dict(period=0.5), "period: non-integer"),
        ]:
            with self.assertRaisesRegex(ValueError, pattern):
                sd.fit(one(**change), 2025)
            # The same malformed values after the cutoff cannot affect the fit.
            m = sd.fit(pd.concat([one(), one(game_id=2, year=2025, **change)]), 2025)
            self.assertEqual(m["n"], 1)
        m = sd.fit(one(), 2025)
        with self.assertRaisesRegex(ValueError, "period: negative"):
            sd.predict(m, self.Q.assign(period=[-1]), [0.5], enabled=True)
        # Disabled prediction never inspects context.
        np.testing.assert_array_equal(sd.predict(m, self.Q.assign(period=[-1]), [0.5]), [0.5])


class DefenseReviewTests(unittest.TestCase):
    def test_common_rows_and_missing_partner(self):
        h = crossed()
        h["pitcher"] = h.pitcher.astype("Int64")
        h["opp"] = h.opp.astype("Int64")
        h.loc[0, "pitcher"] = pd.NA
        h.loc[1, "opp"] = pd.NA
        common = h.dropna(subset=["pitcher", "opp"])
        self.assertEqual([sd.fit(h, 2025, mode=m)["n"] for m in sd.MODES], [79, 79, 78])
        for mode in sd.MODES:
            fit = sd.fit(common, 2025, mode=mode)
            self.assertEqual(fit["n"], 78)
            q = common.iloc[:3]
            base = np.array([.31, .49, .73])
            shift = sum(np.array([delta(fit, field, entity) for entity in q[field]])
                        for field in fit["fields"])
            np.testing.assert_allclose(sd.predict(fit, q, base, True),
                                       expit(logit(base) + shift), atol=1e-14)
            np.testing.assert_array_equal(sd.predict(fit, q, base), base)

    def test_nested_pitchers_prior_anchor(self):
        h = rows([(1, 7, 20, 15), (2, 7, 20, 12), (3, 8, 20, 4)])
        m = sd.fit(h, 2025, pitcher_sd=.2, team_sd=.4)
        self.assertEqual(m["single_partner"], {"pitcher": 3, "opp": 1})
        self.assertAlmostEqual(delta(m, "opp", 7) / .4**2,
                               (delta(m, "pitcher", 1) + delta(m, "pitcher", 2)) / .2**2,
                               places=7)
        self.assertAlmostEqual(delta(m, "opp", 8) / .4**2,
                               delta(m, "pitcher", 3) / .2**2, places=7)

    def test_exact_key_validation(self):
        h = crossed()
        for field, value in [("game_id", 0), ("game_id", -1), ("game_id", "1"),
                             ("game_id", True), ("game_id", 1.5),
                             ("turn", "1"), ("origin", True), ("period", "0")]:
            with self.subTest(field=field, value=value):
                bad = h.assign(**{field: h[field].astype(object)})
                bad.loc[0, field] = value
                with self.assertRaises(ValueError):
                    sd.fit(bad, 2025)
        duplicate = pd.concat([h, h.iloc[:1].assign(period="0")])
        with self.assertRaises(ValueError):
            sd.fit(duplicate, 2025)
        large = h.iloc[:2].assign(game_id=[2**62 + 1, 2**62 + 2])
        self.assertEqual(sd.fit(large, 2025)["n"], 2)

    def test_future_dtype_promotion_preserves_valid_float_ids(self):
        h = crossed().assign(pitcher=lambda d: d.pitcher.astype(float))
        future = h.iloc[:1].assign(year=2025, pitcher="malformed", success_y=0)
        pd.testing.assert_frame_equal(sd.effects(sd.fit(h, 2025)),
                                      sd.effects(sd.fit(pd.concat([h, future]), 2025)))

    def test_invalid_query_appearance_keeps_parent(self):
        m = sd.fit(crossed(), 2025)
        q = pd.DataFrame(dict(pitcher=[1, 1, 1], opp=[1, 1, 1], appearance=[0, -1, 1]))
        base = np.array([.5, .5, .5])
        p = sd.predict(m, q, base, True)
        np.testing.assert_array_equal(p[:2], base[:2])
        self.assertNotEqual(p[2], base[2])

    def test_extreme_prior_precision_rejected(self):
        for value in [1e-200, 1e200, "0.2", float("inf")]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                sd.fit(crossed(), 2025, pitcher_sd=value)


class DocumentationTests(unittest.TestCase):
    def test_usage_example_runs(self):
        text = DOC.read_text(encoding="utf-8")
        blocks = re.findall(r"```python\n(.*?)```", text, re.S)
        self.assertTrue(blocks)
        namespace = {}
        with redirect_stdout(io.StringIO()) as out:
            exec(compile(blocks[0], str(DOC), "exec"), namespace)
        expected = re.findall(r"Output:\n\n```text\n(.*?)```", text, re.S)[0]
        self.assertEqual(out.getvalue(), expected)
        self.assertIn("probabilities", namespace)


if __name__ == "__main__":
    unittest.main()
