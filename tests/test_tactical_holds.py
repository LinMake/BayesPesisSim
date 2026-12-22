"""Constructed replay and model states only. No private inputs."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pesisresearch import scoring_gate
from pesisresearch import tactical_holds as audit


def case(action="eteni", who=10, first=10, third=30, made=0, runs=0, outs=0, year=2021):
    key = {"game_id": year, "period": 0, "inning": 0, "turn": 0, "appearance": 1}
    play = dict(
        **key,
        year=year,
        sequence=7,
        batter=10,
        announced=True,
        issues="",
        first_before=None,
        second_before=None,
        third_before=30,
        first_after=first,
        second_after=None,
        third_after=third,
        outs_before=outs,
        outs_added=made,
        outs_after=outs + made,
        actions=action,
        actors=str(who),
        runs_added=runs,
    )
    nxt = dict(
        play,
        appearance=2,
        sequence=10,
        batter=11,
        first_before=first,
        third_before=third,
        outs_before=outs + made,
        outs_added=0,
        actions="",
        actors="",
        runs_added=0,
    )
    mask = int(first is not None) + 4 * int(third is not None)
    destination = 8 * (outs + made) + mask
    state = dict(
        **key,
        year=year,
        batter=10,
        outs=outs,
        slot=1,
        mask=4,
        s=8 * outs + 4,
        t=destination,
        usable=True,
        made=made,
        runs=runs,
    )
    next_state = dict(
        state,
        appearance=2,
        batter=11,
        outs=outs + made,
        slot=2,
        mask=mask,
        s=destination,
        t=24,
        made=0,
        runs=0,
    )
    return pd.DataFrame([play, nxt]), pd.DataFrame([state, next_state])


def trace(p, s, events=None):
    if events is None:
        events = pd.DataFrame(columns=audit.POINT)
    return audit.trace(p, s, events)


class TacticalTests(unittest.TestCase):
    def test_completed_batter_and_observed_stay(self):
        for action, first, made, suffix in [
            ("eteni", 10, 0, "reached"),
            ("paloi", None, 1, "out"),
            ("haavoittui", None, 0, "wound"),
        ]:
            with self.subTest(action=action):
                p, s = case(action, first=first, made=made)
                row = trace(p.iloc[::-1], s.iloc[::-1]).iloc[0]
                self.assertEqual(row.reason, "stay_batter_" + suffix)
                self.assertTrue(row.candidate)
                self.assertEqual((row.gate, row.decision), ("unknown_attempt", "unknown"))
                self.assertEqual((row.next_third, row.next_sequence), (30, 10))

    def test_confirmed_resolutions_including_third_out(self):
        for action, runs, made, result in [
            ("eteni", 1, 0, "score"),
            ("paloi", 0, 1, "out"),
            ("haavoittui", 0, 0, "wound"),
        ]:
            p, s = case(action, 30, None, None, made, runs, outs=2)
            s.loc[0, "t"] = 24
            row = trace(p.iloc[:1], s.iloc[:1]).iloc[0]
            self.assertEqual((row.decision, row.reason), ("attempt", "attempt_" + result))

    def test_pickoff_variants_do_not_count_as_failures(self):
        for suffix in ("", " lukkarin toimesta", " ulkopelaajan toimesta"):
            row = trace(*case("paloi kärpäsenä" + suffix, 30, None, None, made=1)).iloc[0]
            self.assertEqual((row.reason, row.decision), ("pickoff", "unknown"))

    def test_third_out_vs_interruption_and_administrative_stay(self):
        p, s = case("paloi", first=None, outs=2, made=1)
        s.loc[0, "t"] = 24
        self.assertEqual(trace(p.iloc[:1], s.iloc[:1]).reason.item(), "third_out")
        for action, actor, made, reason in [
            ("", "", 0, "interrupted_turn"),
            ("technical", "", 1, "administrative"),
            ("laiton|paloi", 10, 1, "terminal_foul"),
            ("unknown", 10, 0, "ambiguous_event"),
            ("paloi", "", 1, "unaligned_evidence"),
        ]:
            row = trace(*case(action, actor, None, made=made)).iloc[0]
            self.assertEqual((row.reason, row.decision), (reason, "unknown"))
            if not action:
                self.assertEqual(row.gate, "hold")

    def test_missing_and_conflicting_links(self):
        p, s = case()
        for data, reason in [
            (s.iloc[1:], "not_linked"),
            (s.iloc[:1], "missing_next_link"),
            (pd.concat([s, s.iloc[:1]]), "duplicate_state"),
            (pd.concat([s, s.iloc[1:]]), "duplicate_state"),
            (s.assign(t=8), "state_conflict"),
            (s.assign(batter=15), "batter_mismatch"),
            (s.assign(usable=False), "not_usable"),
        ]:
            row = trace(p, data).iloc[0]
            self.assertEqual(row.reason, reason)
            self.assertFalse(row.candidate)
            self.assertEqual(row.quarantined, reason in audit.CONFLICTS)

    def test_never_skip_an_intervening_or_missing_turn(self):
        p, s = case()
        for attr, value, reason in [
            ("game_id", 9, "no_next_appearance"),
            ("inning", 1, "no_next_appearance"),
            ("appearance", 3, "interrupted_turn"),
            ("announced", False, "interrupted_turn"),
            ("third_before", 99, "snapshot_conflict"),
            ("batter", 30, "actor_conflict"),
        ]:
            changed = p.copy()
            changed.loc[1, attr] = value
            self.assertEqual(trace(changed, s).reason.item(), reason)
        self.assertEqual(trace(p.iloc[:1], s).reason.item(), "no_next_appearance")

    def test_no_phantom_stays_from_inconsistent_snapshots_or_actors(self):
        for p, s in (
            case("eteni", first=None),
            case("eteni", first=99),
            case("haavoittui", first=10),
            case("eteni", who=99),
        ):
            row = trace(p, s).iloc[0]
            self.assertTrue(row.quarantined)
            self.assertFalse(row.candidate)

    def test_repeated_batter_and_unannounced_action(self):
        p, s = case("paloi", first=None, made=1)
        self.assertEqual(
            trace(p.assign(batter=10), s.assign(batter=10)).reason.iloc[0], "interrupted_turn"
        )
        p, s = case("eteni", 30, None, None, runs=1)
        p.loc[0, "announced"] = False
        self.assertEqual(trace(p, s).reason.item(), "interrupted_turn")

    def test_scope_and_order_are_determined_from_replay(self):
        p, s = case()
        other = [
            p.assign(game_id=76284),
            p.assign(game_id=55, period=2),
            p.assign(game_id=56, inning=4),
            p.assign(game_id=57, second_before=22),
        ]
        q = pd.concat([p, *other]).sample(frac=1, random_state=5)
        before = q.copy()
        pd.testing.assert_frame_equal(trace(q, s), trace(p, s))
        pd.testing.assert_frame_equal(q, before)

    def test_intermediate_conflict_and_replay_issue(self):
        p, s = case()
        middle = p.iloc[:1].assign(
            sequence=8, announced=False, first_before=10, third_before=77, actors="", actions=""
        )
        row = trace(pd.concat([p, middle]), s).iloc[0]
        self.assertEqual(row.reason, "snapshot_conflict")
        self.assertTrue(row.quarantined)
        self.assertEqual(trace(p.assign(issues="snapshot"), s).reason.item(), "replay_issue")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            trace(pd.concat([p, p]), s)

    def test_verified_trailing_skip_is_preserved_in_review(self):
        p, s = case()
        skip = p.iloc[:1].assign(
            sequence=9, announced=False, first_before=10, batter=13, actors="13", actions="skip"
        )
        p = pd.concat([p, skip], ignore_index=True)
        d = trace(p, s)
        self.assertEqual((d.reason.item(), d.skips.item()), ("stay_batter_reached", 1))
        review = audit.sample_plays(d, p, 5)
        self.assertEqual(review.sequence.tolist(), [7, 9, 10])
        self.assertEqual(review.stage.tolist(), ["current", "current", "next"])

    def test_point_credits_corroborate_or_quarantine(self):
        e = pd.DataFrame([[2021, 7, 3, 30, 10, "eteni", 1, 0]], columns=audit.POINT)
        self.assertEqual(trace(*case(), e).reason.item(), "point_conflict")
        p, s = case("eteni", 30, None, None, runs=1)
        self.assertEqual(trace(p, s, e).reason.item(), "attempt_score")
        for tags in (e.assign(actor=99), pd.concat([e, e]), e.assign(success=0, fail=1)):
            self.assertTrue(trace(p, s, tags).quarantined.item())

    def test_yearly_and_training_coverage(self):
        a = trace(*case())
        b = trace(*case("eteni", 30, None, None, runs=1, year=2024))
        d = pd.concat([a, b], ignore_index=True)
        t = audit.reports(d)
        folds = t["folds"].query("outs == 'all' and split == 'train'")
        self.assertEqual(folds.attempts.tolist(), [0, 0, 1, 1])
        self.assertEqual(folds.candidates.tolist(), [1] * 4)
        self.assertEqual(folds.coverage.tolist(), [0, 0, 0.5, 0.5])
        self.assertTrue(t["yearly"].query("starts == 0").coverage.isna().all())
        self.assertEqual(t["exclusions"].n.sum(), 2)
        self.assertEqual(len(audit.sample_plays(b, case()[0], 5)), 0)

    def test_one_class_gate_keeps_exact_probabilities(self):
        for y in (0, 1):
            _, s = case()
            h = s.assign(origin=3, s=4, mask=4, attempt_y=y)
            future = h.assign(year=2023, game_id=3, attempt_y=1 - y)
            history = pd.concat([h, future], ignore_index=True)
            base = np.array([0.123456789, np.nextafter(0.75, 1)])
            model = scoring_gate.fit(history, 2023)
            actual = scoring_gate.predict(model, h, base, enabled=True)
            self.assertEqual(actual.tobytes(), base.tobytes())

    def test_local_command_with_synthetic_parquet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plays = root / "reconstruction" / "plays"
            states = root / "match_sim" / "value"
            audit_dir = root / "integrity"
            for folder in (plays, states, audit_dir):
                folder.mkdir(parents=True)
            rows = []
            for year in range(2021, 2027):
                p, s = case(year=year)
                p.drop(columns="year").to_parquet(plays / f"{year}_1.parquet")
                rows.append(s)
            pd.concat(rows, ignore_index=True).to_parquet(states / "states.parquet")
            pd.DataFrame(columns=audit.POINT).to_parquet(audit_dir / "events.parquet")
            result = subprocess.run(
                [sys.executable, "-m", "pesisresearch.tactical_holds"],
                env=dict(os.environ, PESIS_OUTPUT=tmp),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            (folder,) = (root / "research").glob("TacticalHolds_*")
            self.assertEqual(len(pd.read_csv(folder / "review.csv")), 12)
            self.assertEqual(pd.read_csv(folder / "decisions.csv").candidate.sum(), 6)
            self.assertTrue((folder / "manifest.json").is_file())
