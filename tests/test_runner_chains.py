import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from pesisresearch.conditional import next_owners
from pesisresearch.movement_chains import (
    COLUMNS,
    conservative,
    evaluate,
    half_seed,
    main,
    order,
    summarize,
    track,
)


def rows(*plays, game=1, period=0, inning=0, turn=0, year=2024, start=0):
    """plays are (s, item, src1, src2, src3[, valid])."""
    out = []
    for i, p in enumerate(plays):
        s, item, a, b, c = p[:5]
        out.append(
            dict(
                game_id=game,
                period=period,
                inning=inning,
                turn=turn,
                appearance=start + i,
                year=year,
                s=s,
                item=item,
                src1=a,
                src2=b,
                src3=c,
                valid=p[5] if len(p) > 5 else True,
                reason="ok" if len(p) < 6 or p[5] else "broken_chain",
            )
        )
    return pd.DataFrame(out)


def entry(*assignments, p=None):
    sources = np.array(assignments, np.int8)
    p = np.full(len(assignments), 1 / len(assignments)) if p is None else np.array(p)
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    return sources, cdf


def at(records, appearance, base):
    r = records[(records.appearance == appearance) & (records.base == base)]
    assert len(r) == 1, r
    return r.iloc[0]


# Batter to first, then to second, then to third with every runner advancing one base.
CLIMB = [(0, 1, 4, 0, 0), (1, 3, 4, 1, 0), (3, 7, 4, 1, 2)]


class ChainTests(unittest.TestCase):
    def test_fixture_columns(self):
        path = Path(__file__).parents[1] / "docs" / "tasks" / "runner-chains.json"
        fixture = pd.DataFrame(json.loads(path.read_text()))
        assert set(COLUMNS) - set(fixture.columns) == set(KEYS_ONLY)

    def test_conservative_codes(self):
        assert conservative(1, 6, next_owners) == [0, 4, 1]
        assert conservative(1, 9, next_owners) == [-1, 0, 0]
        assert conservative(17, 24, next_owners) == [0, 0, 0]

    def test_first_to_third(self):
        rec, exc, _ = track(rows(*CLIMB), {})
        third = at(rec, 2, 3)
        assert third.truth == 0 and third.depth == 2
        assert third.sampled == 0 and third.next_owners == 0
        assert len(exc) == 0 and len(rec) == 6
        assert (rec.sampled == rec.truth).all() and not rec.covered.any()

    def test_wrong_stays_wrong(self):
        # One out with first and second occupied: the runner from first was out.
        plays = [(0, 1, 4, 0, 0), (1, 3, 4, 1, 0), (3, 11, 4, 2, 0), (11, 15, 4, 1, 2)]
        lookup = {(3, 11): entry([4, 1, 0])}
        rec, _, _ = track(rows(*plays), lookup)
        second = at(rec, 2, 2)
        assert second.truth == 0 and second.sampled == 1 and second.next_owners == -1
        # (11, 15) is missing, so the fallback carries the wrong runner on to third.
        third = at(rec, 3, 3)
        assert third.truth == 0 and third.sampled == 1 and not third.covered
        assert third.next_owners == -1 and third.depth == 3
        table = summarize(rec)
        row = table[(table.method == "sampled") & (table.base == "3") & (table.depth == "all")]
        assert row.wrong.item() == 1 and row.correct.item() == 0 and row.eligible.item() == 1

    def test_missed_runner(self):
        # Batter out, runner holds. Conservative loses him; the lookup abstains too.
        plays = [(0, 1, 4, 0, 0), (1, 9, 1, 0, 0), (9, 11, 4, 1, 0)]
        lookup = {(1, 9): entry([-1, 0, 0])}
        rec, _, _ = track(rows(*plays), lookup)
        first = at(rec, 1, 1)
        assert first.truth == 0 and first.sampled == -1 and first.next_owners == -1
        second = at(rec, 2, 2)
        assert second.truth == 0 and second.sampled == -1
        table = summarize(rec)
        row = table[table.method.eq("next_owners") & table.base.eq("all") & table.depth.eq("all")]
        assert row.eligible.item() == 4 and row.unknown.item() == 2 and row.correct.item() == 2

    def test_unknown_truth_is_never_scored(self):
        plays = [(0, 1, -1, -1, -1, False), (1, 3, 4, 1, 0), (3, 7, 4, 1, 2)]
        rec, exc, _ = track(rows(*plays), {})
        # The runner who reached on the invalid row stays censored until he leaves.
        assert set(zip(rec.appearance, rec.base)) == {(1, 1), (2, 1), (2, 2)}
        assert set(zip(exc.appearance, exc.base)) == {(0, 1), (1, 2), (2, 3)}
        assert (exc.reason == "invalid:broken_chain").all()
        assert (rec.truth >= 0).all()

    def test_terminal(self):
        plays = CLIMB + [(7, 24, 0, 0, 0), (0, 1, 4, 0, 0)]
        rec, exc, steps = track(rows(*plays), {(7, 24): entry([0, 0, 0])})
        assert len(rec) == 6
        assert steps.status.tolist()[-2:] == ["tracked", "after_terminal"]
        assert exc.reason.tolist() == ["after_terminal"] and exc.base.tolist() == [1]
        # A malformed lookup row raises.
        with self.assertRaises(ValueError):
            track(rows(*plays), {(7, 24): entry([4, 0, 0])})
        nxt = rows((0, 1, 4, 0, 0), turn=1)
        rec, exc, _ = track(pd.concat([rows(*plays[:4]), nxt]), {})
        assert len(exc) == 0 and at(rec[rec.turn == 1], 0, 1).truth == 0

    def test_repeated_counters(self):
        one = rows((0, 1, 4, 0, 0), (1, 3, 4, 1, 0), game=1)
        two = rows((0, 1, 4, 0, 0), (1, 6, 0, 4, 1), game=2)
        lookup = {(1, 3): entry([4, 1, 0])}
        rec, exc, _ = track(pd.concat([one, two]), lookup)
        assert len(exc) == 0
        g2 = rec[rec.game_id == 2]
        assert at(g2, 1, 3).truth == 0 and at(g2, 1, 2).truth == 1
        assert half_seed(42, 1, 0, 0, 0).random() != half_seed(42, 2, 0, 0, 0).random()
        with self.assertRaises(ValueError):
            order(pd.concat([one, one]))

    def test_discontinuity_and_gap(self):
        plays = [(0, 1, 4, 0, 0), (2, 3, 4, 1, 0), (3, 7, 4, 1, 2)]
        rec, exc, steps = track(rows(*plays), {})
        assert len(rec) == 1 and steps.status.tolist() == ["tracked"] + ["discontinuity"] * 2
        assert sorted(exc.base) == [1, 1, 2, 2, 3]
        gap = rows(*CLIMB).drop(index=1)
        rec, exc, _ = track(gap, {})
        assert len(rec) == 1 and set(exc.reason) == {"gap"}
        late = rows(*CLIMB[1:], start=1)
        rec, exc, _ = track(late, {})
        assert len(rec) == 0 and set(exc.reason) == {"start"}

    def test_shuffle_and_future_labels(self):
        lookup = {
            (3, 11): entry([4, 1, 0], [4, 2, 0], p=[0.5, 0.5]),
            (11, 15): entry([4, 1, 2]),
        }
        plays = CLIMB[:2] + [(3, 11, 4, 2, 0), (11, 15, 4, 1, 2)]
        games = pd.concat(
            [rows(*plays, game=g, inning=i) for g in range(1, 6) for i in range(3)]
        )
        base, _, _ = track(games, lookup)
        # Both assignments occur across halves, and each half is reproducible.
        assert set(base[(base.appearance == 2) & (base.base == 2)].sampled) == {0, 1}
        pd.testing.assert_frame_equal(base, track(games, lookup)[0])
        shuffled, _, _ = track(games.sample(frac=1, random_state=3).iloc[::-1], lookup)
        pd.testing.assert_frame_equal(base, shuffled)
        subset, _, _ = track(games[games.game_id == 4], lookup)
        pd.testing.assert_frame_equal(
            base[base.game_id == 4].reset_index(drop=True), subset
        )
        changed = games.copy()
        last = changed.appearance == 2
        changed.loc[last, ["src2", "src3"]] = [1, 0]
        future, _, _ = track(changed, lookup)
        early = base.appearance < 2
        pd.testing.assert_frame_equal(
            base[early].reset_index(drop=True), future[future.appearance < 2].reset_index(drop=True)
        )
        cols = ["sampled", "next_owners"]
        pd.testing.assert_frame_equal(base[cols], future[cols])

    def test_evaluate_and_cli(self):
        data = pd.concat(
            [rows(*CLIMB, game=g, year=y) for g, y in enumerate([2022] * 5 + [2023] * 2)]
        )

        def fit(frame, year, min_support):
            past = frame[frame.year < year]
            assert len(past) and (past.year < year).all()
            return {(1, 3): entry([4, 1, 0])}

        summary, exc, steps = evaluate(data, [2023], fit=fit)
        row = summary[(summary.base == "all") & (summary.depth == "all")]
        assert row.eligible.tolist() == [12, 12] and row.correct.tolist() == [12, 12]
        assert len(exc) == 0 and steps.covered.sum() == 2 and steps.halves.sum() == 2
        # The CLI imports the sibling estimate module at run time. Stub it here.
        stub = types.ModuleType("pesisresearch.movement_model")
        stub.fit_lookup = fit
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), patch.dict(
            sys.modules, {"pesisresearch.movement_model": stub}
        ):
            path = Path(tmp) / "rows.csv"
            data.to_csv(path, index=False)
            main([str(path), "--out", tmp, "--years", "2023", "--min-support", "1"])
            out = pd.read_csv(Path(tmp) / "chains.csv")
            assert out.eligible.max() == 12 and (Path(tmp) / "steps.csv").exists()


KEYS_ONLY = ["period", "inning", "turn", "appearance"]
