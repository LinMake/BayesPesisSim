"""Scoring attempts from a lone runner on third, separated from holds, on synthetic fixtures."""
import unittest
import numpy as np
import pandas as pd
from pesisresearch.runner_outcomes import PLAYS, link, outcomes
from pesisresearch.scoring_gate import (
    AUDIT, CLASSIFIED, D, REASONS, classify, counts, fit, predict, redistribute,
)

N = None


def record(app, resolution="hold", attempt="non-attempt", **kw):
    """One runner_outcomes.link()-shaped row with a lone runner on third."""
    row = dict(game_id=1, period=0, inning=0, turn=0, appearance=app, origin=3, year=2024,
               outs=1, s=12, slot=4, mask=4, isolated=True, linked=True, usable=True,
               quarantined=False, unaligned=False, evidence="none", batter=20 + app,
               state_batter=20 + app, runner=7, attempt=attempt, resolution=resolution,
               reason="")
    row.update(kw)
    return row


def frame(*rows):
    return pd.DataFrame(list(rows))


SIX = [
    record(1, "score", "confirmed"),
    record(2, "wound", "confirmed"),
    record(3, "out", "confirmed"),
    record(4, "hold", "non-attempt"),
    record(5, "out", "unknown"),          # pickoff: an out but not an attempt
    record(6, "unresolved", "unknown", reason="disappeared"),
]


def play(app, after, actions="", actors="", made=0, runs=0, batter=None, game=1):
    """Raw replay play with runner 7 alone on third at the start."""
    row = dict(game_id=game, period=0, inning=0, turn=0, appearance=app, sequence=app,
               batter=batter or 20 + app, actions=actions, actors=actors, runs_added=runs,
               outs_before=0, outs_added=made, outs_after=made)
    for j, b in enumerate(["first", "second", "third"]):
        row[b + "_before"] = 7 if b == "third" else N
        row[b + "_after"] = after[j]
    return row


def plays(*rows):
    p = pd.DataFrame(list(rows))
    for c in [c for c in p if c.endswith(("_before", "_after"))]:
        p[c] = p[c].astype("float64")
    return p[PLAYS]


def states(apps, game=1, year=2024, outs=0, slot=2):
    keys = dict(game_id=game, period=0, inning=0, turn=0)
    return pd.DataFrame([dict(keys, appearance=a, year=year, outs=outs, slot=slot,
                              s=8 * outs + 4, mask=4, usable=True, batter=20 + a)
                         for a in apps])


class ClassifyTests(unittest.TestCase):
    def test_six_keys(self):
        c, audit = classify(frame(*SIX))
        self.assertEqual(list(audit.reason),
                         ["attempt", "attempt", "attempt", "hold", "unknown_attempt", "unresolved"])
        self.assertEqual(len(c), 4)
        self.assertEqual(int(c.attempt_y.sum()), 3)
        self.assertEqual(int(c.success_y.sum()), 1)
        self.assertEqual(list(c.attempt_y), [1, 1, 1, 0])
        self.assertEqual(c.success_y.tolist()[:3], [1.0, 0.0, 0.0])
        self.assertTrue(pd.isna(c.success_y.iloc[3]))
        self.assertEqual(list(c.columns), CLASSIFIED)
        self.assertEqual(list(audit.columns), AUDIT)

    def test_reason_flags_only_resolved_rows(self):
        _, audit = classify(frame(record(1, "score", "confirmed", reason="other_actor_out"),
                                  record(2, "unresolved", "unknown")))
        self.assertEqual(audit.reason.tolist(), ["flagged", "unresolved"])

    def test_raw_records_end_to_end(self):
        p = plays(
            play(1, (N, N, N), "eteni", "7", runs=1),
            play(2, (N, N, N), "haavoittui", "7"),
            play(3, (N, N, N), "paloi", "7", made=1),
            play(4, (N, N, 7), ""),
            play(5, (N, N, N), "paloi kärpäsenä", "7", made=1),
            play(6, (N, N, N), ""),
        )
        linked = link(outcomes(p), states(range(1, 7)))
        c, audit = classify(linked)
        self.assertEqual(len(c), 4)
        self.assertEqual((int(c.attempt_y.sum()), int(c.success_y.sum())), (3, 1))
        self.assertEqual(audit.reason.tolist()[4:], ["unknown_attempt", "unresolved"])

    def test_kunnari(self):
        p = plays(
            # Verified kunnari and the runner's own move: one run each.
            play(1, (N, N, 21), "löi kunnarin!|eteni", "21,7", runs=2),
            # Kunnari alone: the starting runner has no own label and is never credited.
            play(2, (N, N, 22), "löi kunnarin!", "22", runs=2),
            # Contradicted kunnari: the marker belongs to someone other than the batter.
            play(3, (N, N, 23), "löi kunnarin!|eteni", "99,7", runs=2),
        )
        linked = link(outcomes(p), states([1, 2, 3]))
        self.assertEqual(linked.evidence.tolist(), ["kunnari", "kunnari", "contradicted"])
        c, audit = classify(linked)
        self.assertEqual(audit.reason.iloc[0], "attempt")
        self.assertEqual(c.success_y.tolist(), [1.0])
        self.assertNotIn(audit.reason.iloc[1], ("attempt", "hold"))
        self.assertNotIn(audit.reason.iloc[2], ("attempt", "hold"))
        # Hand-built records: contradicted evidence and a kunnari credited without an attempt.
        _, a = classify(frame(record(1, "score", "confirmed", evidence="contradicted"),
                              record(2, "score", "unknown", evidence="kunnari"),
                              record(3, "score", "confirmed", evidence="kunnari"),
                              record(4, "score", "confirmed", evidence="unaligned"),
                              record(5, "score", "confirmed", unaligned=True)))
        self.assertEqual(a.reason.tolist(), ["contradicted_evidence", "unknown_attempt", "attempt",
                                             "unaligned_evidence", "unaligned_evidence"])

    def test_actor_and_state_checks(self):
        rows = [
            record(1, batter=30, state_batter=31),                    # mismatched batter
            record(2, isolated=False, mask=5, s=13),                  # multi-runner
            record(3, isolated=True, mask=5, s=13),                   # inconsistent mask
            record(4, origin=1),
            record(5, period=2),
            record(6, inning=4),
            record(7, outs=3, s=28),
            record(8, slot=13),
            record(9, s=11),
            record(10, linked=False),
            record(11, usable=False),
            record(12, quarantined=True),
            record(13, batters=2),
            record(14, runner=34),                                    # runner is the batter
            record(15, batter=None),
            record(16, batter=-1, state_batter=-1),
            record(17, attempt="maybe"),
            record(18, "advance", "confirmed"),                       # impossible from third
            record(19, "hold", "confirmed"),
            record(20, "score", "non-attempt"),
            record(21, "hold", "unknown"),                            # live hold
            record(22, suspect_flag=1),
        ]
        f = frame(*rows)
        f["suspect_flag"] = f["suspect_flag"].fillna(0)
        _, audit = classify(f)
        self.assertEqual(audit.reason.tolist(), [
            "batter_mismatch", "multi_runner", "multi_runner", "unsupported_origin",
            "non_regulation", "non_regulation", "invalid_context", "invalid_context",
            "invalid_state", "not_linked", "not_usable", "quarantined", "flagged",
            "actor_conflict", "missing_value", "invalid_id", "unknown_label", "label_conflict",
            "label_conflict", "label_conflict", "unknown_attempt", "flagged",
        ])
        self.assertTrue(set(audit.reason) <= set(REASONS))

    def test_one_reason_per_row_and_duplicates(self):
        f = frame(*SIX, record(1, "hold"), record(7, game_id=None))
        c, audit = classify(f)
        self.assertEqual(len(audit), len(f))
        self.assertEqual(audit.reason.tolist()[0], "duplicate_key")
        self.assertEqual(audit.reason.tolist()[-2:], ["duplicate_key", "missing_key"])
        self.assertEqual(len(c), 3)

    def test_row_order_index_and_no_mutation(self):
        f = frame(*SIX)
        f.index = [50, 3, 9, 1, 7, 0]
        before = f.copy()
        shuffled = f.iloc[[3, 0, 5, 2, 4, 1]]
        c, audit = classify(shuffled)
        pd.testing.assert_frame_equal(f, before)
        self.assertEqual(audit.appearance.tolist(), [4, 1, 6, 3, 5, 2])
        self.assertEqual(c.appearance.tolist(), [4, 1, 3, 2])
        self.assertEqual(list(c.index), [0, 1, 2, 3])

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            classify(frame(*SIX).drop(columns="state_batter"))
        bad = frame(*SIX)
        bad["linked"] = "yes"
        with self.assertRaises(ValueError):
            classify(bad)
        bad = frame(*SIX)
        bad["outs"] = "one"
        with self.assertRaises(ValueError):
            classify(bad)

    def test_empty(self):
        c, audit = classify(frame(*SIX).iloc[:0])
        self.assertEqual((len(c), len(audit)), (0, 0))

    def test_runner_ids(self):
        rows = [record(1, "score", "confirmed", runner=-1),
                record(2, "score", "confirmed", runner=0),
                record(3, "score", "confirmed", runner=7.5),
                record(4, "score", "confirmed", runner=None),
                record(5, "score", "confirmed", runner=7.0),
                record(6, "hold", runner=8)]
        c, audit = classify(frame(*rows))
        self.assertEqual(audit.reason.tolist(), ["invalid_id", "invalid_id", "invalid_id",
                                                 "actor_conflict", "attempt", "hold"])
        self.assertEqual(c.appearance.tolist(), [5, 6])
        f = frame(*rows)
        f["runner"] = pd.array([-1, 0, 7, None, 7, 8], dtype="Int64")
        self.assertEqual(classify(f)[1].reason.tolist(), ["invalid_id", "invalid_id", "attempt",
                                                          "actor_conflict", "attempt", "hold"])

    def test_nullable_booleans(self):
        f = frame(*SIX)
        f["usable"] = pd.array([True, pd.NA, True, True, True, True], dtype="boolean")
        f["quarantined"] = pd.array([False, False, pd.NA, False, False, False], dtype="boolean")
        f["isolated"] = pd.array([1, 1, 1, pd.NA, 1, 1], dtype="Int64")
        f["linked"] = pd.array([True] * 5 + [pd.NA], dtype="boolean")
        before = f.copy()
        c, audit = classify(f)
        pd.testing.assert_frame_equal(f, before)
        self.assertEqual(audit.reason.tolist(), ["attempt", "missing_value", "missing_value",
                                                 "missing_value", "unknown_attempt",
                                                 "missing_value"])
        self.assertEqual(c.appearance.tolist(), [1])
        f["usable"] = pd.array([True, False, True, True, True, True], dtype="boolean")
        f["quarantined"] = pd.array([False] * 6, dtype="boolean")
        f["isolated"] = pd.array([1] * 6, dtype="Int64")
        f["linked"] = pd.array([True] * 6, dtype="boolean")
        self.assertEqual(classify(f)[1].reason.tolist(), ["attempt", "not_usable", "attempt",
                                                          "hold", "unknown_attempt", "unresolved"])
        f["usable"] = pd.array([True, False, True, True, True, pd.NA], dtype="boolean")
        f["isolated"] = pd.array([1, 1, 2, 1, 1, 1], dtype="Int64")
        with self.assertRaises(ValueError):
            classify(f)

    def test_one_class_history_keeps_audit_and_success_labels(self):
        # Only confirmed attempts survive; the unknown holds, pickoffs and unresolved rows are
        # counted under their own reasons and never become holds.
        rows = [record(1, "score", "confirmed"), record(2, "score", "confirmed"),
                record(3, "wound", "confirmed"), record(4, "out", "confirmed"),
                record(5, "out", "unknown"), record(6, "out", "unknown"),       # pickoffs
                record(7, "hold", "unknown"), record(8, "hold", "unknown"),     # unknown holds
                record(9, "hold", "unknown"),
                record(10, "unresolved", "unknown", reason="disappeared")]
        c, audit = classify(frame(*rows))
        n = counts(audit).set_index("reason").n
        self.assertEqual(n.to_dict(), {"attempt": 4, "unknown_attempt": 5, "unresolved": 1})
        self.assertNotIn("hold", set(audit.reason))
        self.assertEqual(c.attempt_y.tolist(), [1, 1, 1, 1])
        m = fit(c, 2025)
        self.assertEqual((m["status"], m["positives"], m["negatives"]), ("no_holds", 4, 0))
        q = pd.DataFrame(dict(outs=[1], slot=[4]))
        np.testing.assert_array_equal(predict(m, q, 0.42, True), [0.42])
        # Confirmed success labels stay available for a success model despite the fallback.
        self.assertEqual(c.success_y.tolist(), [1.0, 1.0, 0.0, 0.0])

    def test_counts(self):
        _, audit = classify(frame(*SIX))
        n = counts(audit).set_index("reason").n
        self.assertEqual((n["attempt"], n["hold"], n["unknown_attempt"]), (3, 1, 1))


def history(rows):
    """Classified-shaped rows from (year, outs, slot, attempt_y) tuples."""
    return pd.DataFrame([dict(game_id=i + 1, period=0, inning=0, turn=0, appearance=1, origin=3,
                              year=y, outs=o, slot=s, attempt_y=a)
                         for i, (y, o, s, a) in enumerate(rows)])


class FitTests(unittest.TestCase):
    def test_pooling_formula(self):
        h = history([(2023, 0, 1, 1), (2023, 0, 2, 0), (2023, 0, 7, 1), (2023, 1, 4, 0)])
        m = fit(h, 2024)
        g = (2 + 0.5) / (4 + 1)
        o0 = (2 + 20 * g) / (3 + 20)
        o1 = (0 + 20 * g) / (1 + 20)
        r00 = (1 + 40 * o0) / (2 + 40)
        r02 = (1 + 40 * o0) / (1 + 40)
        self.assertAlmostEqual(m["global_p"], g)
        np.testing.assert_allclose(m["outs"], [o0, o1, g])
        q = pd.DataFrame(dict(outs=[0, 0, 0, 1, 2], slot=[3, 9, 12, 5, 1]))
        p = predict(m, q, 0.1, enabled=True)
        self.assertEqual(p.dtype, np.float64)
        # Unseen cells use their parent: (0, role 3) -> outs 0; (2, *) -> global.
        np.testing.assert_allclose(p, [r00, r02, o0, (0 + 40 * o1) / (1 + 40), g])
        s = m["support"].set_index(["outs", "role"])
        self.assertEqual((s.loc[(0, 0), "n"], s.loc[(0, 0), "attempts"]), (2, 1))
        self.assertEqual(int(s.n.sum()), 4)
        self.assertEqual((m["n"], m["attempts"], m["excluded"]), (4, 2, 0))

    def test_positive_negative_sparse(self):
        q = pd.DataFrame(dict(outs=[1], slot=[1]))
        pos = predict(fit(history([(2020, 1, 1, 1)] * 2 + [(2020, 2, 1, 0)]), 2021), q, 0.5,
                      enabled=True)[0]
        neg = predict(fit(history([(2020, 1, 1, 0)] * 2 + [(2020, 2, 1, 1)]), 2021), q, 0.5,
                      enabled=True)[0]
        self.assertGreater(pos, 0.5)
        self.assertLess(neg, 0.5)
        empty = fit(history([(2025, 1, 1, 1)]), 2021)
        self.assertEqual(empty["n"], 0)
        np.testing.assert_array_equal(predict(empty, q, 0.37, enabled=True), [0.37])
        self.assertEqual((empty["status"], empty["supported"]), ("no_training", False))

    def test_support_status_and_one_class_fallback(self):
        q = pd.DataFrame(dict(outs=[0, 1, 2], slot=[1, 5, 12]))
        base = np.array([0.31, np.nextafter(0.4, 0), 0.07])
        cases = {
            "all_positive": (history([(2023, o, 1, 1) for o in range(3)] * 4), 2024,
                             "no_holds", 12, 0),
            "all_negative": (history([(2023, o, 1, 0) for o in range(3)] * 4), 2024,
                             "no_attempts", 0, 12),
            # Holds exist only in the cutoff season and later: training is one-class.
            "future_only_negatives": (history([(2023, 0, 1, 1)] * 5 + [(2024, 0, 1, 0)] * 3
                                              + [(2026, 1, 4, 0)]), 2024, "no_holds", 5, 0),
        }
        for name, (h, cutoff, status, pos, neg) in cases.items():
            with self.subTest(name):
                m = fit(h, cutoff)
                self.assertEqual((m["status"], m["supported"]), (status, False))
                self.assertEqual((m["positives"], m["negatives"]), (pos, neg))
                self.assertEqual(m["n"], pos + neg)
                out = predict(m, q, base, enabled=True)
                np.testing.assert_array_equal(out, base)
                self.assertIsNot(out, base)
                np.testing.assert_array_equal(predict(m, q, 0.25, True), [0.25] * 3)
        # The future holds give support once the cutoff moves past them.
        m = fit(cases["future_only_negatives"][0], 2025)
        self.assertEqual((m["status"], m["positives"], m["negatives"]), ("supported", 5, 3))
        self.assertTrue(m["supported"])
        self.assertFalse(np.array_equal(predict(m, q, base, True), base))

    def test_fractional_cutoff_rejected(self):
        h = history([(2023, 0, 1, 1), (2024, 0, 1, 0), (2025, 0, 1, 0)])
        for bad in (2024.5, np.float64(2024.5), np.nan, np.inf, True, "2025", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                fit(h, bad)
        for ok in (2025, np.int64(2025), 2025.0, np.float64(2025.0)):
            m = fit(h, ok)
            self.assertEqual((m["cutoff_year"], m["n"], m["status"]), (2025, 2, "supported"))

    def test_future_labels_cannot_change_estimates(self):
        h = history([(2022, 0, 1, 1), (2023, 1, 5, 0), (2023, 2, 10, 1)])
        m = fit(h, 2024)
        future = history([(2024, 0, 1, 0)] * 5 + [(2026, 2, 10, 0)])
        future["game_id"] = [1, 1, 1, 2, 3, 9]  # duplicates of training keys and each other
        m2 = fit(pd.concat([h, future], ignore_index=True), 2024)
        q = pd.DataFrame(dict(outs=[0, 1, 2, 0], slot=[1, 5, 10, 12]))
        np.testing.assert_array_equal(predict(m, q, 0, True), predict(m2, q, 0, True))
        self.assertEqual(m2["excluded"], 6)

    def test_malformed_history(self):
        h = history([(2022, 0, 1, 1), (2022, 0, 1, 0)])
        with self.assertRaises(ValueError):
            fit(h.assign(game_id=1), 2024)          # duplicate training D
        with self.assertRaises(ValueError):
            fit(h.assign(attempt_y=2), 2024)
        with self.assertRaises(ValueError):
            fit(h.assign(slot=0), 2024)
        with self.assertRaises(ValueError):
            fit(h.assign(year=np.nan), 2024)
        with self.assertRaises(ValueError):
            fit(h.drop(columns="attempt_y"), 2024)

    def test_inactive_parity_and_query(self):
        m = fit(history([(2022, 0, 1, 1), (2022, 1, 1, 0)]), 2024)
        self.assertTrue(m["supported"])
        q = pd.DataFrame(dict(outs=[0, 1, 2], slot=[1, 2, 3], attempt_y=[1, 1, 1]))
        before = q.copy()
        base = np.array([0.1, np.nextafter(0.2, 1), 1 / 3])
        out = predict(m, q, base)
        np.testing.assert_array_equal(out, base)
        self.assertIsNot(out, base)
        self.assertEqual(out.dtype, np.float64)
        self.assertEqual(predict(m, q.iloc[:0], 0.5, True).shape, (0,))
        pd.testing.assert_frame_equal(q, before)
        # Labels in the query are ignored.
        np.testing.assert_array_equal(predict(m, q, base, True),
                                      predict(m, q.drop(columns="attempt_y"), base, True))
        with self.assertRaises(ValueError):
            predict(m, q, [0.1, 0.2])
        with self.assertRaises(ValueError):
            predict(m, q.assign(outs=3), base, True)
        # Disabled ignores even an invalid query.
        np.testing.assert_array_equal(predict(m, q.assign(outs=3), base), base)
        # A one-class fallback still rejects an invalid enabled query.
        one = fit(history([(2022, 0, 1, 1)]), 2024)
        np.testing.assert_array_equal(predict(one, q, base, True), base)
        with self.assertRaises(ValueError):
            predict(one, q.assign(slot=0), base, True)

    def test_row_order(self):
        m = fit(history([(2022, o, s, (o + s) % 2) for o in range(3) for s in range(1, 13)]),
                2023)
        q = pd.DataFrame(dict(outs=[0, 2, 1, 0], slot=[12, 1, 6, 3]), index=[9, 8, 7, 6])
        p = predict(m, q, 0.0, True)
        r = predict(m, q.iloc[::-1], 0.0, True)
        np.testing.assert_array_equal(p, r[::-1])


def owner_fixture():
    """The owner's review-round-3 reproduction: normalized labels on one fully specified row."""
    x = pd.DataFrame([dict(
        game_id=1, period=0, inning=0, turn=0, appearance=1, origin=3, year=2024, outs=0,
        slot=1, mask=4, s=4, isolated=True, linked=True, usable=True, quarantined=False,
        unaligned=False, evidence="none", batter=101, state_batter=101, runner=202, opp=401,
        pitcher=301, attempt="confirmed", resolution="score", attempt_y=1, success_y=1,
        baseline_p=.5, prior=1, left=2)])
    q = pd.concat([x, x.assign(appearance=2, attempt_y=0, success_y=np.nan, prior=0)],
                  ignore_index=True)
    return x, q


class ContextGuardTests(unittest.TestCase):
    """Explicit origin/mask/s/period/inning are guarded at fit and prediction time."""

    def test_owner_mixed_batch(self):
        x, q = owner_fixture()
        m = fit(q, 2025)
        self.assertEqual((m["status"], m["out_of_scope"]), ("supported", 0))
        test = pd.concat([x, x.assign(origin=1, mask=1, s=1), x.assign(period=2),
                          x.assign(inning=4)], ignore_index=True)
        before = test.copy()
        out = predict(m, test, np.full(4, .4), True)
        self.assertEqual(out[0], 0.5)
        np.testing.assert_array_equal(out[1:], [0.4, 0.4, 0.4])
        pd.testing.assert_frame_equal(test, before)
        # Each out-of-scope row is guarded on its own, at any batch position.
        for i in (1, 2, 3):
            with self.subTest(row=i):
                np.testing.assert_array_equal(
                    predict(m, test.iloc[[i]], 0.4, True), [0.4])
                np.testing.assert_array_equal(
                    predict(m, test.iloc[[i, 0]], 0.4, True), [0.4, 0.5])

    def test_fit_excludes_out_of_scope_history(self):
        _, q = owner_fixture()
        cases = {
            "origin_mask_s": q.assign(origin=1, mask=1, s=1),
            "period": q.assign(period=2),
            "inning": q.assign(inning=4),
            "mask_only": q.assign(mask=6),
            "s_only": q.assign(s=12),
            "missing_mask": q.assign(mask=np.nan),
        }
        for name, h in cases.items():
            with self.subTest(name):
                m = fit(h, 2025)
                self.assertEqual((m["status"], m["supported"]), ("no_training", False))
                self.assertEqual((m["n"], m["out_of_scope"], m["excluded"]), (0, 2, 2))
                np.testing.assert_array_equal(
                    predict(m, q, np.full(2, .4), True), [0.4, 0.4])
        # One out-of-scope hold leaves a one-class history: the baseline is kept.
        m = fit(pd.concat([q.iloc[[0]], q.iloc[[1]].assign(inning=5)], ignore_index=True), 2025)
        self.assertEqual((m["status"], m["positives"], m["negatives"], m["out_of_scope"]),
                         ("no_holds", 1, 0, 1))
        # Rows at or after the cutoff are dropped before the guard and not counted in it.
        late = q.assign(year=2025, period=2)
        m = fit(pd.concat([q, late.assign(game_id=2)], ignore_index=True), 2025)
        self.assertEqual((m["status"], m["out_of_scope"], m["excluded"]), ("supported", 0, 2))

    def test_minimal_query_and_history_still_work(self):
        _, q = owner_fixture()
        m = fit(q, 2025)
        minimal = pd.DataFrame(dict(outs=[0, 2], slot=[1, 12]))
        np.testing.assert_array_equal(predict(m, minimal, 0.4, True), [0.5, 0.5])
        # A classify()-shaped history (s present, mask absent) and the D-only history fit.
        self.assertEqual(fit(q.drop(columns="mask"), 2025)["status"], "supported")
        self.assertEqual(fit(q.drop(columns=["mask", "s"]), 2025)["status"], "supported")
        h = history([(2022, 0, 1, 1), (2022, 1, 1, 0)])
        self.assertEqual(fit(h, 2024)["out_of_scope"], 0)

    def test_query_context_values(self):
        _, q = owner_fixture()
        m = fit(q, 2025)
        base = 0.4
        row = q.iloc[[0]].drop(columns=["attempt_y", "success_y"])
        cases = {
            "valid_outs_1": (row.assign(outs=1, s=12), 0.5),
            "period_1": (row.assign(period=1), 0.5),
            "inning_3": (row.assign(inning=3), 0.5),
            "s_mismatch": (row.assign(outs=1), base),         # s=4 but outs=1 needs 12
            "mask_only": (row.assign(mask=6, s=6), base),
            "origin_2": (row.assign(origin=2), base),
            "period_fraction": (row.assign(period=0.5), base),
            "missing_origin": (row.assign(origin=np.nan), base),
            "missing_inning": (row.assign(inning=pd.NA).astype({"inning": "Int64"}), base),
        }
        for name, (frame_, want) in cases.items():
            with self.subTest(name):
                np.testing.assert_array_equal(predict(m, frame_, base, True), [want])
                # Disabled and unsupported paths return the baseline exactly.
                np.testing.assert_array_equal(predict(m, frame_, base), [base])
        with self.assertRaises(ValueError):
            predict(m, row.assign(origin="third"), base, True)
        with self.assertRaises(ValueError):
            fit(q.assign(period="first"), 2025)


class RedistributeTests(unittest.TestCase):
    def test_example(self):
        np.testing.assert_allclose(redistribute(.6, .25, .2), [[.2, .32, .36, .12]])

    def test_boundaries_and_broadcast(self):
        m = redistribute([0, 1, 1, .5], [.3, 0, 1, .5], [0, 0, 0, 1])
        np.testing.assert_allclose(m, [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]])
        np.testing.assert_allclose(m.sum(1), 1)
        other = np.array([.1, .3])
        m = redistribute(np.array([.2, .7]), .4, other)
        self.assertEqual(m.shape, (2, 4))
        np.testing.assert_array_equal(m[:, 0], other)
        np.testing.assert_allclose(m.sum(1), 1)

    def test_invalid(self):
        for a, q, o in [(1.1, .5, .1), (.5, -.1, .1), (.5, .5, np.nan), ([[.5]], .5, .1),
                        ([.1, .2], [.1, .2, .3], .1)]:
            with self.assertRaises(ValueError):
                redistribute(a, q, o)


class ExampleTests(unittest.TestCase):
    def test_record_to_prediction_to_mass(self):
        train = plays(
            play(1, (N, N, N), "eteni", "7", runs=1),
            play(2, (N, N, N), "paloi", "7", made=1),
            play(3, (N, N, 7), ""),
        )
        linked = link(outcomes(train), states([1, 2, 3], year=2024, outs=0, slot=2))
        classified, audit = classify(linked)
        model = fit(classified, 2025)
        query = pd.DataFrame(dict(outs=[0, 1], slot=[2, 11]))
        a = predict(model, query, baseline=0.5, enabled=True)
        g = (2 + .5) / (3 + 1)
        o0 = (2 + 20 * g) / (3 + 20)
        np.testing.assert_allclose(a, [(2 + 40 * o0) / (3 + 40), g])
        mass = redistribute(a, 0.5, 0.2)
        np.testing.assert_allclose(mass.sum(1), 1)
        np.testing.assert_allclose(mass[:, 0], 0.2)
        np.testing.assert_allclose(mass[:, 1], 0.8 * (1 - a))


if __name__ == "__main__":
    unittest.main()
