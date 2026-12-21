import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from pesisresearch.movement_rows import build_rows, compare, coverage, reasons, transitions
from pesisresearch.movement_rows import kunnari_review, recoveries, trailing_skips
from pesisresearch.movement_rows import EVIDENCE, REASONS
from pesisresearch.batter_conflicts import batter_conflicts, overlap, summary, CATEGORIES
from pesisresearch.batter_conflicts import RESOLUTIONS

FIXTURE = Path(__file__).resolve().parents[1] / "docs" / "tasks" / "runner-extract.json"
LABELS = ["year", "game_id", "s", "item", "src1", "src2", "src3", "valid"]
_ = None


class Raw:
    """Synthetic states and plays using the repository column names."""

    def __init__(self):
        self.states = []
        self.plays = []
        self.seq = {}

    def add(self, game, s, t, runs, plays, year=2021, turn=0, appearance=1, **extra):
        keys = dict(game_id=game, period=0, inning=0, turn=turn, appearance=appearance)
        row = dict(keys, year=year, s=s, t=t, runs=runs, mask=s % 8, usable=True, batter=200)
        self.states.append({**row, **extra})
        outs = s // 8
        for before, after, actors, scored, made, *actions in plays:
            seq = self.seq[game] = self.seq.get(game, 0) + 1
            self.plays.append(
                dict(
                    keys,
                    sequence=seq,
                    batter=200,
                    **{f"{b}_before": v for b, v in zip(["first", "second", "third"], before)},
                    **{f"{b}_after": v for b, v in zip(["first", "second", "third"], after)},
                    actions=actions[0] if actions else "eteni" if actors else "",
                    actors=actors,
                    outs_before=outs,
                    outs_added=made,
                    outs_after=outs + made,
                    runs_added=scored,
                )
            )
            outs += made

    def frames(self):
        p = pd.DataFrame(self.plays)
        cols = [c for c in p if c.endswith(("_before", "_after")) and c[0] in "fst"]
        p[cols] = p[cols].astype("Int64")
        return pd.DataFrame(self.states), p


def fixture():
    r = Raw()
    r.add(1, 0, 1, 0, [((_, _, _), (200, _, _), "200", 0, 0)])
    r.add(
        2,
        1,
        3,
        0,
        [((101, _, _), (_, 101, _), "101", 0, 0), ((_, 101, _), (200, 101, _), "200", 0, 0)],
        year=2021,
    )
    r.add(
        3,
        3,
        13,
        0,
        [
            ((101, 102, _), (101, _, 102), "102", 0, 0),
            ((101, _, 102), (_, _, 102), "101", 0, 1),
            ((_, _, 102), (200, _, 102), "200", 0, 0),
        ],
        year=2022,
    )
    r.add(
        4,
        3,
        13,
        0,
        [
            ((101, 102, _), (101, _, _), "102", 0, 1),
            ((101, _, _), (_, _, 101), "101", 0, 0),
            ((_, _, 101), (200, _, 101), "200", 0, 0),
        ],
        year=2022,
    )
    # A run scores and first becomes newly occupied by the batter.
    r.add(5, 4, 1, 1, [((_, _, 103), (200, _, _), "103,200", 1, 0)], year=2023)
    # Terminal third out. The snapshot keeps the runner, the convention clears all bases.
    r.add(6, 17, 24, 0, [((101, _, _), (101, _, _), "200", 0, 1)], year=2023)
    return r


def shuffled(frame, seed):
    return frame.sample(frac=1, random_state=seed).reset_index(drop=True)


class ExtractTests(unittest.TestCase):
    def test_archive_end_flag_does_not_shadow_last_play(self):
        states, plays = fixture().frames()
        expected = build_rows(states, plays)
        actual = build_rows(states.assign(end=True), plays)
        pd.testing.assert_frame_equal(actual, expected)

    def test_fixture_labels(self):
        states, plays = fixture().frames()
        rows = build_rows(shuffled(states, 1), shuffled(plays, 2))
        expected = pd.DataFrame(json.loads(FIXTURE.read_text(encoding="utf8")))
        got = rows.sort_values("game_id")[LABELS].reset_index(drop=True)
        pd.testing.assert_frame_equal(got, expected[LABELS], check_dtype=False)
        assert rows.reason.eq("ok").all() and rows.valid.dtype == bool
        assert rows.set_index("game_id").absent.loc[[1, 2, 3, 4, 5]].tolist() == [0, 0, 1, 1, 1]
        assert rows.set_index("game_id").absent.isna().loc[6]

    def test_input_order(self):
        states, plays = fixture().frames()
        base = build_rows(states, plays)
        for seed in range(5):
            pd.testing.assert_frame_equal(
                base, build_rows(shuffled(states, seed), shuffled(plays, seed + 10))
            )

    def test_halves_share_counters(self):
        r = Raw()
        r.add(7, 1, 3, 0, [((101, _, _), (200, 101, _), "101,200", 0, 0)], turn=0)
        r.add(7, 2, 6, 0, [((_, 302, _), (_, 200, 302), "302,200", 0, 0)], turn=1)
        r.add(7, 0, 1, 0, [((_, _, _), (200, _, _), "200", 0, 0)], turn=0, inning=1)
        r.plays[-1]["inning"] = 1
        states, plays = r.frames()
        rows = build_rows(states, plays)
        assert rows.valid.all()
        assert rows[["src1", "src2", "src3"]].values.tolist() == [[4, 1, 0], [0, 4, 2], [4, 0, 0]]
        # Remove the second half: its identical counter must not borrow the first half's plays.
        rows = build_rows(states, plays[plays.turn == 0])
        z = rows.set_index("turn").loc[1]
        assert z.reason == "unlinked" and not z.valid and z.src1 == -1

    def test_wound(self):
        r = Raw()
        plays = [((101, _, _), (_, _, _), "101", 0, 0), ((_, _, _), (200, _, _), "200", 0, 0)]
        r.add(8, 1, 1, 0, plays)
        r.plays[0]["actions"] = "haavoittui"
        rows = build_rows(*r.frames())
        z = rows.iloc[0]
        assert z.valid and (z.src1, z.src2, z.src3) == (4, 0, 0)
        # The wounded runner is absent, neither an out nor a run.
        assert z.absent == 1 and z["item"] == 1

    def check(self, reason, s, t, runs, plays, **extra):
        r = Raw()
        r.add(9, s, t, runs, plays, **extra)
        rows = build_rows(*r.frames())
        self.assertEqual(rows.reason.iloc[0], reason)
        assert not rows.valid.iloc[0]
        assert (rows[["src1", "src2", "src3"]].iloc[0] == -1).all()
        return rows

    def test_invalid(self):
        self.check("missing_actors", 0, 1, 0, [((_, _, _), (200, _, _), None, 0, 0)])
        self.check("missing_actors", 0, 1, 0, [((_, _, _), (200, _, _), "", 0, 0)])
        self.check("conflicting_actors", 0, 1, 0, [((_, _, _), (200, _, _), "555", 0, 0)])
        self.check("conflicting_actors", 0, 1, 0, [((_, _, _), (200, _, _), "x", 0, 0)])
        self.check("duplicate_id", 1, 3, 0, [((101, _, _), (200, 200, _), "200", 0, 0)])
        self.check("duplicate_id", 1, 0, 0, [((200, _, _), (_, _, _), "200", 0, 0)])
        self.check("backward", 2, 1, 0, [((_, 102, _), (102, _, _), "102", 0, 0)])
        self.check("passing", 3, 6, 0, [((101, 102, _), (_, 102, 101), "101", 0, 0)])
        self.check("passing", 1, 6, 0, [((101, _, _), (_, 101, 200), "101,200", 0, 0)])
        self.check("unknown_runner", 1, 1, 0, [((101, _, _), (999, _, _), "101", 0, 0)])
        self.check("destination_mismatch", 0, 2, 0, [((_, _, _), (200, _, _), "200", 0, 0)])
        self.check("mask_mismatch", 1, 1, 0, [((_, _, _), (200, _, _), "200", 0, 0)])
        self.check("runs_mismatch", 0, 1, 1, [((_, _, _), (200, _, _), "200", 0, 0)])
        self.check("outs_mismatch", 0, 9, 0, [((_, _, _), (200, _, _), "200", 0, 0)])
        self.check("runs_exceed_departures", 0, 1, 2, [((_, _, _), (200, _, _), "200", 2, 0)])
        # Empty bases: the batter reaches first, so nobody is left to make the out.
        self.check("outs_exceed_departures", 0, 9, 0, [((_, _, _), (200, _, _), "200", 0, 1)])
        # A runner who leaves can account for the out while the batter reaches first.
        legal = Raw()
        legal.add(9, 1, 9, 0, [((101, _, _), (200, _, _), "101,200", 0, 1)])
        assert build_rows(*legal.frames()).valid.iloc[0]
        self.check("censored", 1, 24, 2, [((101, _, _), (_, _, _), "101,200", 2, 0)], usable=False)
        self.check("batter_conflict", 0, 1, 0, [((_, _, _), (200, _, _), "200", 0, 0)], batter=201)

    def test_linkage(self):
        r = Raw()
        r.add(10, 0, 1, 0, [((_, _, _), (200, _, _), "200", 0, 0)])
        # The second play does not start from the first play's after snapshot.
        bad = [((101, _, _), (_, 101, _), "101", 0, 0), ((101, _, _), (200, 101, _), "200", 0, 0)]
        r.add(10, 1, 3, 0, bad, appearance=2)
        r.add(10, 0, 1, 0, [((_, _, _), (200, _, _), "200", 0, 0)], appearance=3)
        r.plays.append(dict(r.plays[-1]))
        r.add(10, 1, 1, 0, [((101, _, _), (101, _, _), "", 0, 0)], appearance=4)
        r.states.append(dict(r.states[-1]))
        states, plays = r.frames()
        rows = build_rows(states, plays)
        assert rows.reason.tolist() == [
            "ok",
            "broken_chain",
            "duplicate_sequence",
            "duplicate_appearance",
            "duplicate_appearance",
        ]
        plays.loc[0, "batter"] = 201
        assert build_rows(states, plays).reason.iloc[0] == "batter_conflict"

    def test_terminal(self):
        rows = self.terminal([((101, 102, 103), (101, _, 103), "102", 0, 1)])
        assert rows.valid.iloc[0] and rows[["src1", "src2", "src3"]].iloc[0].tolist() == [0, 0, 0]
        assert self.terminal([((101, _, _), (101, _, _), "", 0, 1)], s=17).valid.iloc[0]

    def terminal(self, plays, s=23):
        r = Raw()
        r.add(11, s, 24, 0, plays)
        return build_rows(*r.frames())

    def test_exclusions(self):
        r = fixture()
        r.add(76284, 0, 1, 0, [((_, _, _), (200, _, _), "200", 0, 0)])
        r.add(12, 0, 1, 0, [((_, _, _), (200, _, _), "200", 0, 0)])
        r.states[-1]["period"] = 2
        r.plays[-1]["period"] = 2
        rows = build_rows(*r.frames())
        assert sorted(rows.game_id) == [1, 2, 3, 4, 5, 6]

    def test_summaries(self):
        r = fixture()
        r.add(13, 1, 1, 0, [((101, _, _), (999, _, _), "101", 0, 0)], year=2023)
        rows = build_rows(*r.frames())
        assert set(reasons(rows).reason) == {"ok", "unknown_runner"}
        assert set(REASONS) >= set(rows.reason) - {"ok"}
        c = coverage(rows).set_index(["year", "base"])
        assert c.loc[(2023, 1)].tolist()[:4] == [2, 1, 1, 0]
        assert c.loc[(2022, 3)].tolist()[:4] == [2, 2, 0, 2]
        np.testing.assert_allclose(c.loc[(2023, 1), "share"], 0.5)


K = "löi kunnarin!"
SRC = ["src1", "src2", "src3"]


def one(s, t, runs, plays, credit=True, **extra):
    r = Raw()
    r.add(20, s, t, runs, plays, **extra)
    return build_rows(*r.frames(), credit=credit).iloc[0]


class KunnariTests(unittest.TestCase):
    def expect(self, z, reason, evidence, kunnari=0):
        self.assertEqual((z.reason, z.evidence, z.kunnari), (reason, evidence, kunnari))
        assert z.valid == (reason == "ok") and z.marker == (evidence != "none")
        assert evidence in EVIDENCE and reason in REASONS + ["ok"]

    def test_empty_bases(self):
        play = ((_, _, _), (_, _, 200), "200", 1, 0, K)
        z = one(0, 4, 1, [play])
        self.expect(z, "ok", "kunnari", 1)
        assert (z["item"], *z[SRC]) == (29, 0, 0, 4) and z.absent == 0
        # The same movement without the credit or without evidence stays excluded.
        self.expect(one(0, 4, 1, [play], credit=False), "runs_exceed_departures", "kunnari")
        self.expect(one(0, 4, 1, [play[:5] + ("eteni",)]), "runs_exceed_departures", "none")
        absent = play[:5] + (K + "|eteni",)
        self.expect(one(0, 4, 1, [absent]), "kunnari_unverified", "unaligned")
        self.expect(one(0, 4, 1, [play[:2] + ("",) + play[3:]]), "missing_actors", "unaligned")
        twice = play[:2] + ("200,200", 1, 0, K + "|" + K)
        self.expect(one(0, 4, 1, [twice]), "kunnari_contradicted", "contradicted")
        # Another actor is not a participant, so the earlier actor check already rejects it.
        other = play[:2] + ("201",) + play[3:]
        self.expect(one(0, 4, 1, [other]), "conflicting_actors", "contradicted")

    def test_two_runners(self):
        # One runner scores, the other is out, and the batter's kunnari run.
        play = ((101, 102, _), (_, _, 200), "200,102,101", 2, 1, K + "|eteni|paloi")
        z = one(3, 12, 2, [play])
        self.expect(z, "ok", "kunnari", 1)
        assert (z["item"], *z[SRC]) == (62, 0, 0, 4)
        runner = play[:2] + ("101,102,200",) + play[3:]
        self.expect(one(3, 12, 2, [runner]), "kunnari_contradicted", "contradicted")
        absent = play[:2] + ("200,102",) + play[3:]
        self.expect(one(3, 12, 2, [absent]), "kunnari_unverified", "unaligned")
        self.expect(one(3, 12, 2, [play], credit=False), "outs_exceed_departures", "kunnari")

    def test_runner_scores_alongside(self):
        play = ((101, _, _), (_, _, 200), "200,101", 2, 0, K + "|eteni")
        z = one(1, 4, 2, [play])
        self.expect(z, "ok", "kunnari", 1)
        assert (z["item"], *z[SRC]) == (54, 0, 0, 4)
        # A third run has no departed participant even with the verified kunnari.
        more = play[:3] + (3, 0, K + "|eteni")
        self.expect(one(1, 4, 3, [more]), "runs_exceed_departures", "kunnari", 1)

    def test_batter_not_on_third(self):
        # The marker cannot be credited, but ordinary accounting holds without it.
        play = ((101, _, _), (_, 200, _), "200,101", 1, 0, K + "|eteni")
        z = one(1, 2, 1, [play])
        self.expect(z, "ok", "contradicted")
        assert z[SRC].tolist() == [0, 4, 0]

    def test_technical(self):
        reach = ((_, _, _), (200, _, _), "200", 0, 0)
        tech = ((200, _, _), (200, _, _), "", 0, 1, "technical")
        z = one(0, 9, 0, [reach, tech])
        self.expect(z, "technical_out", "none")
        assert z.technical and z["item"] == 9 and (z[SRC] == -1).all()
        self.assertEqual(one(0, 9, 0, [reach, tech], credit=False).reason, "outs_exceed_departures")
        # An ordinary technical out with a departed runner is consistent.
        leave = ((101, _, _), (200, _, _), "101,200", 0, 0, "eteni|eteni")
        z = one(1, 9, 0, [leave, tech])
        assert z.valid and z.technical and z[SRC].tolist() == [4, 0, 0] and z.kunnari == 0

    def test_terminal(self):
        score = ((_, _, 103), (_, _, _), "103", 1, 0)
        tech = ((_, _, _), (_, _, _), "", 0, 1, "technical")
        z = one(20, 24, 1, [score, tech])
        self.expect(z, "ok", "none")
        assert z.technical and z[SRC].tolist() == [0, 0, 0]
        kun = ((_, _, _), (_, _, 200), "200", 1, 0, K)
        end = ((_, _, 200), (_, _, 200), "", 0, 1, "technical")
        # Terminal rows clear third and never need the credit.
        self.expect(one(16, 24, 1, [kun, end]), "ok", "contradicted")

    def test_compare(self):
        r = fixture()
        r.add(20, 0, 4, 1, [((_, _, _), (_, _, 200), "200", 1, 0, K)])
        tech = ((200, _, _), (200, _, _), "", 0, 1, "technical")
        r.add(21, 0, 9, 0, [((_, _, _), (200, _, _), "200", 0, 0), tech])
        states, plays = r.frames()
        old, new = build_rows(states, plays, credit=False), build_rows(states, plays)
        c = compare(old, new).set_index(["year", "marker", "status", "reason"])
        assert c.loc[(2021, True, "accepted", "ok")].tolist() == [0, 1, 1]
        assert c.loc[(2021, True, "excluded", "runs_exceed_departures")].tolist() == [1, 0, -1]
        assert c.before.sum() == c.after.sum() == len(new)
        tr = transitions(old, new).set_index(["before", "after", "marker", "evidence"]).n
        assert tr.loc[("runs_exceed_departures", "ok", True, "kunnari")] == 1
        assert tr.loc[("outs_exceed_departures", "technical_out", False, "none")] == 1
        assert tr.loc[("ok", "ok", False, "none")] == 6
        assert set(new.columns) >= {"kunnari", "marker", "technical", "evidence"}
        assert new.kunnari.dtype == np.int8 and new.marker.dtype == bool


class BatterConflictTests(unittest.TestCase):
    def run_case(self, plays, batters, changes=None, drop=(), **extra):
        r = Raw()
        r.add(30, 1, 1, 0, plays, **extra)
        for row, b in zip(r.plays, batters):
            row["batter"] = b
            row["announced"] = row["sequence"] == 1
            row["slot"] = 3 if b == 200 else 10 if b == 210 else None
        states, plays = r.frames()
        plays = plays.drop(columns=list(drop))
        rows = build_rows(states, plays)
        self.assertEqual(rows.reason.iloc[0], "batter_conflict")
        assert not rows.valid.iloc[0] and (rows[SRC].iloc[0] == -1).all()
        d = batter_conflicts(rows, states, plays, changes)
        assert len(d) == 1 and d.first_agrees.iloc[0] and d.category.isin(CATEGORIES).all()
        return d.iloc[0]

    def test_skip(self):
        play = ((101, _, _), (200, _, _), "101,200", 0, 0)
        skip = ((200, _, _), (200, _, _), "", 0, 0, "skip")
        z = self.run_case([play, skip], [200, 201])
        assert (z.replay_batters, z.first_change, z.changed_plays) == (2, 2, 1)
        assert z.skip and not z.technical and not z.returns and z.category == "skip"
        assert z.other_reason == "ok" and z.state_batter == z.first_batter == 200

    def test_unknown(self):
        play = ((101, _, _), (101, _, _), "", 0, 0)
        move = ((101, _, _), (200, _, _), "101,200", 0, 0)
        stay = ((200, _, _), (200, _, _), "", 0, 0)
        z = self.run_case([play, move, stay], [200, 202, None])
        assert z.category == "unknown" and z.unannounced == True and z.missing_ids == 1
        assert z.announced == False and pd.isna(z.substitution)
        z = self.run_case([play, move], [200, 202], drop=["announced", "slot"])
        assert z.category == "unknown" and pd.isna(z.unannounced) and pd.isna(z.joker)

    def test_return_mixed_and_substitution(self):
        play = ((101, _, _), (101, _, _), "", 0, 0)
        tech = play[:5] + ("technical",)
        skip = play[:5] + ("skip",)
        move = ((101, _, _), (200, _, _), "101,200", 0, 0)
        z = self.run_case([play, tech, move], [200, 101, 200])
        assert z.category == "technical" and z.returns and z.later_actor and z.later_on_base
        changes = pd.DataFrame(dict(game_id=[30], sequence=[3], team=[1]))
        z = self.run_case([play, tech, skip, move], [200, 210, 211, 200], changes)
        assert z.category == "mixed" and z.replay_batters == 3 and z.joker and z.substitution
        assert z.first_change == 2 and z.change_sequence == 2
        later = changes.assign(sequence=9)
        z = self.run_case([play, tech, skip, move], [200, 210, 211, 200], later)
        assert z.substitution == False

    def test_summaries(self):
        r = Raw()
        r.add(31, 0, 1, 0, [((_, _, _), (200, _, _), "200", 0, 0)], batter=201)
        r.add(31, 1, 1, 0, [((101, _, _), (101, _, _), "", 0, 0)] * 2, appearance=2)
        r.plays[-1]["batter"] = 205
        states, plays = r.frames()
        rows = build_rows(states, plays)
        d = batter_conflicts(rows, states, plays)
        assert d.category.tolist() == ["state_mismatch", "unknown"]
        assert d.first_agrees.tolist() == [False, True]
        s = summary(d)
        cols = {"year", "replay_batters", "category", "resolution", "other_reason", "n"}
        assert s.n.sum() == 2 and set(s.columns) == cols
        assert d.resolution.eq("conflict").all() and not d.normalized.any()
        assert overlap(d).n.sum() == 2


# Batter 200 moves to first, runner 101 to second; later batters' records follow.
LIVE = ((101, _, _), (200, 101, _), "101,200", 0, 0)
STILL = (200, 101, _)


def skip(actor, before=STILL, after=STILL, runs=0, outs=0, action="skip"):
    return (before, after, actor, runs, outs, action)


class TrailingSkipTests(unittest.TestCase):
    def frames(self, plays, batters, s=1, t=3, runs=0, **extra):
        r = Raw()
        r.add(40, s, t, runs, plays, **extra)
        for row, b in zip(r.plays, batters):
            row["batter"] = b
        return r.frames()

    def case(self, plays, batters, trimmed, reason="ok", **extra):
        states, plays = self.frames(plays, batters, **extra)
        keep = plays.copy()
        mark = trailing_skips(shuffled(plays, 3))
        assert mark.dtype == bool and mark.index.equals(shuffled(plays, 3).index)
        mark = trailing_skips(plays)
        self.assertEqual(mark.tolist(), trimmed)
        z = build_rows(shuffled(states, 1), shuffled(plays, 2)).iloc[0]
        pd.testing.assert_frame_equal(plays, keep)
        self.assertEqual((z.reason, int(z.skips), bool(z.normalized)), (reason, sum(trimmed),
                                                                       any(trimmed)))
        raw = build_rows(states, plays, normalize=False).iloc[0]
        assert raw.skips == 0 and not raw.normalized
        return z, raw

    def test_one_skip(self):
        z, raw = self.case([LIVE, skip("201")], [200, 201], [False, True])
        assert z.valid and z[SRC].tolist() == [4, 1, 0] and z.plays == 1
        assert raw.reason == "batter_conflict" and (raw[SRC] == -1).all()

    def test_multiple_skips(self):
        z, _ = self.case([LIVE, skip("201"), skip("202")], [200, 201, 202], [False, True, True])
        assert z.valid and z.skips == 2 and z[SRC].tolist() == [4, 1, 0]
        # The same later batter twice is still a skip-only suffix.
        self.case([LIVE, skip("201"), skip("201")], [200, 201, 201], [False, True, True])

    def test_return(self):
        back = (STILL, STILL, "", 0, 0)
        self.case([LIVE, skip("201"), back], [200, 201, 200], [False] * 3, "batter_conflict")

    def test_intervening_live_action(self):
        live = skip("201", action="eteni")
        plays = [LIVE, live, skip("202")]
        self.case(plays, [200, 201, 202], [False] * 3, "batter_conflict")
        # A pure skip before a live action of a later batter is not trailing either.
        plays = [LIVE, skip("201"), skip("202", action="eteni")]
        self.case(plays, [200, 201, 202], [False] * 3, "batter_conflict")

    def test_changed_state(self):
        bat = [200, 201]
        for bad in [skip("201", runs=1), skip("201", outs=1)]:
            self.case([LIVE, bad], bat, [False, False], "batter_conflict")
        moved = skip("201", after=(200, _, 101))
        self.case([LIVE, moved], bat, [False, False], "batter_conflict")
        gap = skip("201", before=(200, _, 101), after=(200, _, 101))
        self.case([LIVE, gap], bat, [False, False], "broken_chain")
        states, plays = self.frames([LIVE, skip("201")], bat)
        plays.loc[1, "outs_after"] = 1
        assert not trailing_skips(plays).any()

    def test_wrong_actor(self):
        for actor in ["200", "", None, "201,200", "201.0"]:
            self.case([LIVE, skip(actor)], [200, 201], [False, False], "batter_conflict")
        both = skip("201", action="skip|eteni")
        self.case([LIVE, both], [200, 201], [False, False], "batter_conflict")

    def test_all_skips(self):
        plays = [skip("201", STILL, STILL), skip("202")]
        self.case(plays, [201, 202], [False, False], "batter_conflict", s=3, t=3)
        # A missing later batter id is not a verified skip.
        self.case([LIVE, skip("201")], [200, None], [False, False], "conflicting_actors")

    def test_recovered_row_passes_checks(self):
        # Trimming never waives a later check: the state's runs still disagree.
        z, _ = self.case([LIVE, skip("201")], [200, 201], [False, True], "runs_mismatch", runs=1)
        assert not z.valid and (z[SRC] == -1).all()
        states, plays = self.frames([LIVE, skip("201")], [200, 201])
        plays = pd.concat([plays, plays.iloc[[1]]], ignore_index=True)
        assert build_rows(states, plays).reason.iloc[0] == "duplicate_sequence"

    def test_kunnari_recovered(self):
        kun = ((_, _, _), (_, _, 200), "200", 1, 0, K)
        rest = skip("201", (_, _, 200), (_, _, 200))
        z, raw = self.case([kun, rest], [200, 201], [False, True], s=0, t=4, runs=1)
        assert (z.evidence, z.kunnari, z["item"], *z[SRC]) == ("kunnari", 1, 29, 0, 0, 4)
        assert z.marker_base == 3 and z.marker_after == 0 and z.batter_base == 3
        assert raw.reason == "batter_conflict"

    def test_recoveries_and_diagnostics(self):
        r = Raw()
        r.add(41, 1, 3, 0, [LIVE, skip("201")])
        r.add(41, 1, 3, 0, [LIVE, skip("201", action="eteni")], appearance=2)
        r.add(41, 1, 3, 1, [LIVE, skip("201")], appearance=3)
        for row in r.plays:
            row["batter"] = 201 if row["actors"] == "201" else 200
        states, plays = r.frames()
        rows, raw = build_rows(states, plays), build_rows(states, plays, normalize=False)
        assert rows.reason.tolist() == ["ok", "batter_conflict", "runs_mismatch"]
        assert rows.skips.dtype == np.int8 and rows.normalized.dtype == bool
        rec = recoveries(raw, rows).set_index(["before", "after"])
        assert rec.n.sum() == 2 and rec.recovered.loc[("batter_conflict", "ok")]
        assert not rec.recovered.loc[("batter_conflict", "runs_mismatch")]
        c = compare(raw, rows).set_index(["year", "marker", "status", "reason"])
        assert c.loc[(2021, False, "accepted", "ok")].tolist() == [0, 1, 1]
        d = batter_conflicts(rows, states, plays)
        assert d.resolution.tolist() == ["recovered", "conflict", "normalized_invalid"]
        assert d.reason.tolist() == rows.reason.tolist() and d.skips.tolist() == [1, 0, 1]
        assert d.category.tolist() == ["skip", "unknown", "skip"]
        assert set(d.resolution) <= set(RESOLUTIONS)
        assert set(summary(d).resolution) == set(d.resolution)
        d = batter_conflicts(raw, states, plays, normalize=False)
        assert d.resolution.eq("conflict").all() and len(d) == 3


class MarkerPlayTests(unittest.TestCase):
    def test_marker_then_movement(self):
        # s=3, item=56: the batter is on third after the marker play, then a later play moves him.
        kun = ((101, 102, _), (_, 101, 200), "200,102,101", 2, 0, K + "|eteni|eteni")
        swap = ((_, 101, 200), (_, 200, 101), "101,200", 0, 0, "eteni|eteni")
        z = one(3, 6, 2, [kun, swap])
        assert (z.reason, z.evidence, z.kunnari, z["item"]) == ("kunnari_contradicted",
                                                                "contradicted", 0, 56)
        assert (z.marker_base, z.marker_after, z.batter_base) == (3, 1, 2)
        r = Raw()
        r.add(20, 3, 6, 2, [kun, swap])
        r.add(20, 0, 4, 1, [((_, _, _), (_, _, 200), "200", 1, 0, K)], appearance=2)
        r.add(20, 1, 2, 1, [((101, _, _), (_, 200, _), "200,101", 1, 0, K + "|eteni")],
              appearance=3)
        r.add(20, 0, 4, 1, [((_, _, _), (_, _, 200), "", 1, 0, K)], appearance=4)
        rows = build_rows(*r.frames())
        assert rows.reason.tolist() == ["kunnari_contradicted", "ok", "ok", "missing_actors"]
        review = kunnari_review(rows)
        assert review.detail.tolist() == ["moved_after_marker", "unaligned"]
        assert rows.marker_base.tolist() == [3, 3, 2, -1]
        assert rows.marker_after.tolist() == [1, 0, 0, 0]
        # Without a marker the play-level columns are empty.
        z = one(0, 1, 0, [((_, _, _), (200, _, _), "200", 0, 0)])
        assert (z.marker_base, z.marker_after, z.batter_base) == (-1, 0, 1)
