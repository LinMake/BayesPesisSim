"""Actor-linked runner outcomes on small raw play fixtures."""
import unittest
import numpy as np
import pandas as pd
from pesisresearch.runner_outcomes import (
    KEYS, PLAYS, RECORD, compare, link, outcomes, pairs, proxy, skip_changes, trailing_skips,
)


def play(seq, before, after, actions="", actors="", outs=0, made=0, runs=0, batter=9, app=1):
    row = dict(game_id=1, period=0, inning=0, turn=0, appearance=app, sequence=seq)
    row.update(batter=batter, actions=actions, actors=actors, runs_added=runs)
    row.update(outs_before=outs, outs_added=made, outs_after=outs + made)
    for j, b in enumerate(["first", "second", "third"]):
        row[b + "_before"] = before[j]
        row[b + "_after"] = after[j]
    return row


def frame(*rows):
    p = pd.DataFrame(list(rows))
    for c in [c for c in p if c.endswith(("_before", "_after"))]:
        p[c] = p[c].astype("float64")
    return p[PLAYS]


def fate(records, origin):
    r = records[records.origin == origin]
    assert len(r) == 1, "one record per origin"
    return r.iloc[0]


N = None


class RunnerOutcomeTests(unittest.TestCase):
    def test_batch_does_not_mix_games_or_empty_starts(self):
        active = play(1, (12, N, N), (N, 12, N), "eteni", "12")
        skip = play(2, (N, 12, N), (N, 12, N), "skip", "8", batter=8)
        other = dict(play(1, (12, N, N), (N, N, N), "paloi", "12", made=1), game_id=2)
        empty = play(3, (N, N, N), (9, N, N), "eteni", "9", app=2)
        z = outcomes(frame(skip, other, empty, active))
        self.assertEqual(list(zip(z.game_id, z.resolution, z.skips)),
                         [(1, "advance", 1), (2, "out", 0)])

    def test_alignment(self):
        self.assertEqual(pairs("laiton|eteni", "12"), [("eteni", 12)])
        self.assertEqual(pairs("skip", ""), [])
        self.assertIsNone(pairs("paloi|eteni", "12"))
        self.assertIsNone(pairs("paloi", "x"))

    def test_batter_replaces_eliminated_runner(self):
        r = outcomes(frame(play(1, (5, N, N), (9, N, N), "paloi", "5", made=1)))
        x = fate(r, 1)
        self.assertEqual((x.runner, x.resolution, x.attempt, x.dest), (5, "out", "confirmed", 0))
        self.assertTrue(x.isolated)

    def test_foul_then_valid_advance(self):
        p = frame(
            play(1, (5, N, N), (5, N, N), "laiton", ""),
            play(2, (5, N, N), (9, 5, N), "laiton|eteni", "5"),
        )
        x = fate(outcomes(p), 1)
        self.assertEqual((x.resolution, x.dest, x.attempt), ("advance", 2, "confirmed"))

    def test_scorer_and_other_out(self):
        # Runner 7 scores from third. Runner 5 is put out. The run belongs only to 7.
        p = frame(play(1, (5, N, 7), (9, N, N), "eteni|paloi", "7,5", made=1, runs=1))
        r = outcomes(p)
        self.assertEqual(fate(r, 3).resolution, "score")
        self.assertEqual(fate(r, 1).resolution, "out")
        self.assertEqual(len(r), 2)
        self.assertTrue(r.start_mask.eq(5).all())
        self.assertFalse(r.isolated.any())

    def test_run_without_own_action_is_not_credited(self):
        # An RBI-like run with no event for the runner, plus another actor's out.
        p = frame(play(1, (N, 6, N), (N, N, N), "paloi", "9", made=1, runs=1))
        x = fate(outcomes(p), 2)
        self.assertEqual((x.resolution, x.reason), ("unresolved", "other_actor_out"))
        p = frame(play(1, (N, 6, N), (9, N, N), "", "", runs=1))
        self.assertEqual(fate(outcomes(p), 2).reason, "unlinked_run")

    def test_no_double_credit(self):
        # Two movers disappear but only one run is recorded.
        p = frame(play(1, (N, 6, 7), (N, N, N), "eteni|eteni", "6,7", runs=1))
        r = outcomes(p)
        self.assertEqual(r.resolution.eq("score").sum(), 0)
        self.assertTrue(r.reason.eq("run_shortfall").all())
        p = frame(play(1, (N, 6, 7), (N, N, N), "eteni|eteni", "6,7", runs=2))
        self.assertEqual(outcomes(p).resolution.eq("score").sum(), 2)

    def test_wound(self):
        x = fate(outcomes(frame(play(1, (5, N, N), (N, N, N), "haavoittui", "5"))), 1)
        self.assertEqual((x.resolution, x.attempt), ("wound", "confirmed"))

    def test_hold_keeps_unknown_attempt(self):
        p = frame(play(1, (N, 6, N), (9, 6, N), "eteni", "9"))
        x = fate(outcomes(p), 2)
        self.assertEqual((x.resolution, x.attempt, x.dest), ("hold", "unknown", 2))
        p = frame(play(1, (N, 6, N), (N, 6, N), "skip", ""))
        self.assertEqual(fate(outcomes(p), 2).attempt, "non-attempt")

    def test_pickoff_is_not_an_attempt(self):
        p = frame(play(1, (5, N, N), (N, N, N), "paloi kärpäsenä", "5", made=1))
        x = fate(outcomes(p), 1)
        self.assertEqual((x.resolution, x.attempt), ("out", "unknown"))

    def test_duplicate_and_unaligned_actors(self):
        p = frame(play(1, (5, N, N), (N, N, N), "paloi|haavoittui", "5,5", made=1))
        x = fate(outcomes(p), 1)
        self.assertEqual((x.resolution, x.reason), ("unresolved", "conflict:out+wound"))
        self.assertTrue(x.quarantined)
        p = frame(play(1, (5, N, N), (N, N, N), "paloi|eteni", "5", made=1))
        x = fate(outcomes(p), 1)
        self.assertEqual((x.resolution, x.reason), ("unresolved", "unaligned_actors"))
        self.assertTrue(x.unaligned)
        # Two consecutive own moves are one advance, not a conflict.
        p = frame(play(1, (5, N, N), (9, N, 5), "eteni|eteni", "5,5"))
        self.assertEqual(fate(outcomes(p), 1).dest, 3)

    def test_conflicting_evidence_quarantined(self):
        p = frame(play(1, (5, N, N), (5, N, N), "paloi", "5", made=1))
        x = fate(outcomes(p), 1)
        self.assertEqual(x.resolution, "unresolved")
        self.assertTrue(x.quarantined)
        p = frame(play(1, (5, 5, N), (5, 5, N)))
        self.assertTrue(outcomes(p).reason.eq("duplicate_runner").all())

    def test_third_out_clear(self):
        p = frame(play(1, (5, 6, N), (N, N, N), "paloi", "9", outs=2, made=1))
        r = outcomes(p)
        self.assertTrue(r.reason.eq("terminal_clear").all())
        self.assertTrue(r.third_out.all())

    def test_tracks_across_snapshots(self):
        p = frame(
            play(1, (5, N, N), (9, 5, N), "eteni", "5"),
            play(2, (9, 5, N), (9, N, N), "eteni", "5", runs=1),
        )
        r = outcomes(p)
        self.assertEqual(len(r), 1)
        self.assertEqual(fate(r, 1).resolution, "score")
        p = frame(
            play(1, (5, N, N), (N, N, N)),
            play(2, (N, N, N), (5, N, N)),
        )
        self.assertEqual(fate(outcomes(p), 1).reason, "reappeared")

    def test_kunnari_batter_stays_on_third(self):
        # s=1 -> item 54: runner 5 scores from first with his own move, batter 9 hits a kunnari
        # and stays on third. Two runs: one each, no double credit.
        p = frame(play(1, (5, N, N), (N, N, 9), "eteni|löi kunnarin!", "5,9", runs=2))
        x = fate(outcomes(p), 1)
        self.assertEqual((x.resolution, x.dest, x.reason), ("score", 4, ""))
        self.assertEqual((x.evidence, x.kunnari, x.marker), ("kunnari", 1, True))
        self.assertFalse(x.quarantined)
        # One run only: it is the batter's kunnari run, never the runner's.
        p = frame(play(1, (5, N, N), (N, N, 9), "eteni|löi kunnarin!", "5,9", runs=1))
        x = fate(outcomes(p), 1)
        self.assertEqual((x.resolution, x.reason), ("unresolved", "run_shortfall"))
        self.assertEqual(x.evidence, "kunnari")
        # A departing runner without his own move label takes no run either.
        p = frame(play(1, (5, N, N), (N, N, 9), "löi kunnarin!", "9", runs=2))
        x = fate(outcomes(p), 1)
        self.assertEqual((x.resolution, x.reason), ("unresolved", "unlinked_run"))
        # s=3 -> item 62: one runner scores, the other is out, plus the batter's run.
        p = frame(
            play(1, (5, 6, N), (N, N, 9), "eteni|paloi|löi kunnarin!", "6,5,9", made=1, runs=2)
        )
        r = outcomes(p)
        self.assertEqual(fate(r, 2).resolution, "score")
        self.assertEqual(fate(r, 1).resolution, "out")
        self.assertEqual(r.resolution.eq("score").sum(), 1)

    def test_kunnari_without_support_credits_nobody(self):
        # Marker aligned to someone other than the batter: the run may be the hitter's.
        p = frame(play(1, (5, N, N), (N, N, 8), "eteni|löi kunnarin!", "5,8", runs=1))
        x = fate(outcomes(p), 1)
        self.assertEqual((x.resolution, x.reason), ("unresolved", "kunnari_contradicted"))
        self.assertEqual((x.evidence, x.kunnari), ("contradicted", 0))
        self.assertTrue(x.quarantined)
        # Batter not on third after the play.
        p = frame(play(1, (5, N, N), (N, N, N), "eteni|löi kunnarin!", "5,9", runs=2))
        x = fate(outcomes(p), 1)
        self.assertEqual((x.reason, x.evidence), ("kunnari_contradicted", "contradicted"))
        # Marker that cannot be aligned: absent evidence, unresolved but not quarantined.
        p = frame(play(1, (5, N, N), (N, N, 9), "eteni|löi kunnarin!", "9", runs=2))
        x = fate(outcomes(p), 1)
        self.assertEqual((x.reason, x.evidence), ("unaligned_actors", "unaligned"))
        self.assertFalse(x.quarantined)
        # A runner's own out stands whatever the kunnari evidence.
        p = frame(play(1, (5, N, N), (N, N, 8), "paloi|löi kunnarin!", "5,8", made=1, runs=1))
        self.assertEqual(fate(outcomes(p), 1).resolution, "out")

    def test_batter_change_is_ambiguous(self):
        # The replay batter changes from 9 to 8 inside one appearance. The kunnari would be
        # verified for 8 on the second play, but which batter owns the run is not guessed.
        p = frame(
            play(1, (5, N, N), (5, N, N), "laiton", "", batter=9),
            play(2, (5, N, N), (N, N, 8), "eteni|löi kunnarin!", "5,8", runs=2, batter=8),
        )
        x = fate(outcomes(p), 1)
        self.assertEqual((x.resolution, x.reason), ("unresolved", "batter_changed"))
        self.assertEqual((x.batters, x.batter), (2, 9))
        self.assertTrue(x.quarantined)
        # A plain own out in such an appearance is quarantined as well.
        p = frame(
            play(1, (5, N, N), (5, N, N), "laiton", "", batter=9),
            play(2, (5, N, N), (8, N, N), "paloi", "5", made=1, batter=8),
        )
        self.assertEqual(fate(outcomes(p), 1).reason, "batter_changed")
        # A missing batter ID on one play is not a change.
        p = frame(
            play(1, (5, N, N), (5, N, N), "laiton", "", batter=N),
            play(2, (5, N, N), (9, N, N), "paloi", "5", made=1),
        )
        x = fate(outcomes(p), 1)
        self.assertEqual((x.resolution, x.batters), ("out", 1))

    def test_compare_with_proxy(self):
        p = frame(
            play(1, (5, N, N), (9, N, N), "paloi", "5", made=1),
            play(2, (N, 6, N), (9, N, 6), "eteni", "6", app=2),
            play(3, (5, 6, N), (N, 5, 6), "eteni|eteni", "5,6", app=3),
        )
        rec = outcomes(p)
        self.assertEqual(list(rec.columns), RECORD)
        states = pd.DataFrame(
            dict(
                game_id=1, period=0, inning=0, turn=0, appearance=[1, 2, 3], year=2024,
                date=pd.Timestamp("2024-06-01"), outs=[0, 0, 0], slot=[3, 4, 5],
                batter=9, pitcher=40, team=1, opp=2, offense=10, home=True,
                s=[1, 2, 3], t=[9, 5, 6], runs=0, made=[1, 0, 0], mask=[1, 2, 3], usable=True,
            )
        )
        linked = link(rec, states)
        self.assertTrue(linked.linked.all())
        sample = states[states["mask"].isin([1, 2, 4])].copy()
        sample["runner"] = [5.0, 6.0]
        sample["advanced"] = proxy(sample)
        t = compare(linked, sample)
        c = t["confusion"].set_index(["origin", "proxy", "resolution"]).n
        self.assertEqual(c[(1, 0, "out")], 1)
        self.assertEqual(c[(2, 1, "advance")], 1)
        self.assertEqual(t["exclusions"].query("why=='multi_runner'").n.sum(), 2)
        self.assertEqual(t["multi"].n.sum(), 2)
        o = t["opportunities"]
        self.assertTrue(np.allclose(o.unknown_fraction, 0))
        self.assertEqual(o.n.sum(), len(rec))
        self.assertTrue(rec.evidence.eq("none").all())
        self.assertFalse(rec.marker.any())


def skip(seq, snap, batter, outs=0, **kw):
    """A pure skip record of a later batter: state-neutral, actor = the skipped player."""
    args = dict(actions="skip", actors=str(batter), outs=outs, batter=batter) | kw
    return play(seq, snap, snap, **args)


# Otherwise identical appearances: (name, plays of the original batter 9, expected fate of the
# runner on `origin`). Each ends in the snapshot `end` with `outs` outs.
CASES = [
    ("out", [play(1, (5, N, N), (9, N, N), "paloi", "5", made=1)], 1, "out", (9, N, N), 1),
    ("wound", [play(1, (5, N, N), (N, N, N), "haavoittui", "5")], 1, "wound", (N, N, N), 0),
    ("hold", [play(1, (N, 6, N), (9, 6, N), "eteni", "9")], 2, "hold", (9, 6, N), 0),
    ("advance", [play(1, (5, N, N), (9, 5, N), "eteni", "5")], 1, "advance", (9, 5, N), 0),
    ("score", [play(1, (N, N, 7), (9, N, N), "eteni", "7", runs=1)], 3, "score", (9, N, N), 0),
]
LABEL = ["resolution", "attempt", "dest", "reason", "labels", "quarantined", "third_out"]
LABEL += ["batters", "batter", "isolated", "start_mask", "unaligned"]


class TrailingSkipTests(unittest.TestCase):
    def test_one_skipped_batter(self):
        p = frame(play(1, (5, N, N), (9, N, N), "paloi", "5", made=1), skip(2, (9, N, N), 8, 1))
        self.assertEqual(list(trailing_skips(p)), [False, True])
        x = fate(outcomes(p), 1)
        self.assertEqual((x.resolution, x.skips, x.normalized, x.batters), ("out", 1, True, 1))
        x = fate(outcomes(p, normalize=False), 1)
        self.assertEqual((x.reason, x.skips, x.normalized), ("batter_changed", 0, False))

    def test_multiple_skipped_batters(self):
        p = frame(
            play(1, (5, N, N), (9, N, N), "paloi", "5", made=1),
            skip(2, (9, N, N), 8, 1),
            skip(3, (9, N, N), 7, 1),
            skip(4, (9, N, N), 7, 1),
        )
        self.assertEqual(list(trailing_skips(p)), [False, True, True, True])
        self.assertEqual(fate(outcomes(p), 1).skips, 3)

    def test_identical_labels_with_and_without_skips(self):
        for name, rows, origin, want, end, outs in CASES:
            base = outcomes(frame(*rows))
            for later in ([8], [8, 7], [8, 7, 6]):
                with self.subTest(name=name, later=later):
                    extra = [skip(10 + i, end, b, outs) for i, b in enumerate(later)]
                    norm = outcomes(frame(*rows, *extra))
                    self.assertEqual(fate(base, origin).resolution, want)
                    self.assertEqual(
                        fate(norm, origin)[LABEL].tolist(), fate(base, origin)[LABEL].tolist()
                    )
                    self.assertEqual(fate(norm, origin).skips, len(later))
                    raw = fate(outcomes(frame(*rows, *extra), normalize=False), origin)
                    self.assertEqual((raw.resolution, raw.reason), ("unresolved", "batter_changed"))

    def assertNotNormalized(self, p):
        self.assertFalse(trailing_skips(p).any())
        r = outcomes(p)
        self.assertFalse(r.normalized.any())
        self.assertTrue(r.skips.eq(0).all())
        pd.testing.assert_frame_equal(r, outcomes(p, normalize=False))
        return r

    def test_return_to_original_batter(self):
        p = frame(
            play(1, (5, N, N), (5, N, N), "laiton", ""),
            skip(2, (5, N, N), 8),
            play(3, (5, N, N), (9, N, N), "paloi", "5", made=1),
        )
        self.assertEqual(fate(self.assertNotNormalized(p), 1).reason, "batter_changed")
        # A return between two skips is not a trailing suffix either.
        p = frame(
            play(1, (5, N, N), (5, N, N), "laiton", ""),
            skip(2, (5, N, N), 8),
            play(3, (5, N, N), (5, N, N), "laiton", ""),
            skip(4, (5, N, N), 8),
        )
        self.assertNotNormalized(p)

    def test_live_action_by_later_batter(self):
        p = frame(
            play(1, (5, N, N), (5, N, N), "laiton", ""),
            play(2, (5, N, N), (8, 5, N), "eteni", "5", batter=8),
            skip(3, (8, 5, N), 8),
        )
        self.assertEqual(fate(self.assertNotNormalized(p), 1).reason, "batter_changed")
        # A skip with an extra label is live too.
        p = frame(
            play(1, (5, N, N), (9, N, N), "paloi", "5", made=1),
            skip(2, (9, N, N), 8, 1, actions="laiton|skip"),
        )
        self.assertNotNormalized(p)

    def test_state_change_not_normalized(self):
        first = play(1, (5, N, N), (9, N, N), "paloi", "5", made=1)
        for extra in (
            skip(2, (9, N, N), 8, 1, runs=1),
            skip(2, (9, N, N), 8, 1, made=1),
            play(2, (9, N, N), (N, 9, N), "skip", "8", outs=1, batter=8),
            skip(2, (N, 9, N), 8, 1),  # breaks the chain from the previous after snapshot
        ):
            with self.subTest(extra=extra):
                self.assertNotNormalized(frame(first, extra))

    def test_wrong_actor_not_normalized(self):
        first = play(1, (5, N, N), (9, N, N), "paloi", "5", made=1)
        for actors in ("7", "", "8,8", "9"):
            with self.subTest(actors=actors):
                self.assertNotNormalized(frame(first, skip(2, (9, N, N), 8, 1, actors=actors)))

    def test_all_skips_without_original(self):
        self.assertNotNormalized(frame(skip(1, (5, N, N), 8), skip(2, (5, N, N), 8)))
        p = frame(skip(1, (5, N, N), 8), skip(2, (5, N, N), 7))
        self.assertEqual(fate(self.assertNotNormalized(p), 1).reason, "batter_changed")
        # A null batter is neither the original nor a later batter.
        p = frame(play(1, (5, N, N), (9, N, N), "paloi", "5", made=1), skip(2, (9, N, N), N, 1))
        self.assertNotNormalized(p)

    def test_alignment_order_and_input_untouched(self):
        rows = [
            skip(3, (9, N, N), 8, 1),
            play(1, (5, N, N), (9, N, N), "paloi", "5", made=1),
            play(2, (5, N, N), (5, N, N), "laiton", "", app=2),
        ]
        p = frame(*rows)
        p.index = [30, 10, 20]
        before = p.copy()
        m = trailing_skips(p)
        self.assertEqual(m.to_dict(), {30: True, 10: False, 20: False})
        outcomes(p)
        pd.testing.assert_frame_equal(p, before)

    def test_skip_changes(self):
        p = frame(
            play(1, (5, N, N), (9, N, N), "paloi", "5", made=1),
            skip(2, (9, N, N), 8, 1),
            play(3, (N, 6, N), (9, 6, N), "eteni", "9", app=2),
            play(4, (5, N, N), (5, N, N), "laiton", "", app=3),
            skip(5, (5, N, N), 8, app=3),
            play(6, (5, N, N), (9, N, N), "paloi", "5", made=1, app=3),
        )
        t = skip_changes(outcomes(p, normalize=False), outcomes(p))
        self.assertEqual(t.n.sum(), 1)
        x = t.iloc[0]
        got = (x.resolution_raw, x.reason_raw, x.resolution, x.eligible_raw, x.eligible)
        self.assertEqual(got, ("unresolved", "batter_changed", "out", False, True))
        self.assertTrue(x.changed and x.normalized)
        self.assertEqual(x.origin, 1)


if __name__ == "__main__":
    unittest.main()
