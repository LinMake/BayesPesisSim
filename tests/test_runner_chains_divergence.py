import io
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from pesisresearch.movement_chains import (
    LOG,
    UNITS,
    causes,
    diverge,
    main,
    matched,
    track,
    transitions,
)
from test_runner_chains import CLIMB, entry, rows

# Runner from first is out, the runner from second holds: second ends with appearance 0.
OUT = [(0, 1, 4, 0, 0), (1, 3, 4, 1, 0), (3, 11, 4, 2, 0)]
COIN = entry([4, 0, 0], [-1, 0, 0], p=[0.5, 0.5])


def run(plays, lookup, seed=42, draws="row"):
    log = []
    rec = track(plays, lookup, seed, draws=draws, log=log)[0]
    return rec, pd.DataFrame(log, columns=LOG)


def trace(before, after):
    return diverge(*before[:1], *after[:1], before[1], after[1])


def one(units, appearance, base):
    u = units[(units.appearance == appearance) & (units.base == base)]
    assert len(u) == 1, units
    return u.iloc[0]


class DivergenceTests(unittest.TestCase):
    def test_log(self):
        rec, log = run(rows(*CLIMB), {(1, 3): entry([4, 1, 0])})
        assert len(log) == 3 and log.draw.tolist() == [0, 1, 2]
        assert log.covered.tolist() == [False, True, False] and (log.entry != "").sum() == 1
        assert log[["o1", "o2", "o3"]].iloc[-1].tolist() == [2, 1, 0]
        assert log[["e1", "e2", "e3"]].iloc[-1].tolist() == [1, 0, -2]
        _, log = run(rows(*CLIMB), {}, draws="appearance")
        assert log.draw.tolist() == [0, 1, 2]

    def test_upstream(self):
        # The earlier lookup abstains on the batter at appearance 0; the later fit lost the key.
        before = run(rows(*CLIMB), {(0, 1): entry([-1, 0, 0])})
        after = run(rows(*CLIMB), {})
        units = trace(before, after)
        assert list(units.columns) == UNITS and len(units) == 3
        third = one(units, 2, 3)
        assert third.transition == "unknown_correct" and third.cause == "upstream"
        assert third.root == "lookup" and third.support == "lost"
        assert third.first_appearance == 0 and third.lag == 2 and third.first_item == 1
        assert one(units, 0, 1).cause == "lookup"

    def test_lookup(self):
        before = run(rows(*OUT), {(3, 11): entry([4, -1, 0])})
        after = run(rows(*OUT), {(3, 11): entry([4, 1, 0])})
        units = trace(before, after)
        second = one(units, 2, 2)
        assert second.transition == "unknown_wrong" and second.truth == 0 and second.after == 1
        got = (second.cause, second.root, second.support, second.lag)
        assert got == ("lookup", "lookup", "changed", 0)
        # A newly supported key.
        units = trace(run(rows(*OUT), {}), run(rows(*OUT), {(3, 11): entry([4, 1, 0])}))
        assert one(units, 2, 2).support == "gained"

    def test_sample(self):
        # Same entry, same draw index, different uniform: only other seeds can do this.
        plays = rows(*CLIMB)
        base = run(plays, {(0, 1): COIN}, seed=0)
        for seed in range(1, 50):
            other = run(plays, {(0, 1): COIN}, seed=seed)
            units = trace(base, other)
            if len(units):
                break
        first = one(units, 0, 1)
        assert first.cause == "sample" and first.draw_shift == 0
        assert set(units.cause) == {"sample", "upstream"} and set(units.root) == {"sample"}
        # Matched seeds and identical inputs never diverge.
        assert len(trace(base, run(plays, {(0, 1): COIN}, seed=0))) == 0

    def test_desync(self):
        # The after export recovers a leading home run (s=0, item=25), so every later row of
        # the half uses the next uniform under the default row scheme.
        lookup = {(0, 1): COIN}
        late = rows(*CLIMB, start=1)
        full = pd.concat([rows((0, 25, 0, 0, 0)), late])
        found = None
        for seed in range(50):
            units = trace(run(late, lookup, seed), run(full, lookup, seed))
            if len(units):
                found = seed
                break
        assert found is not None
        first = one(units, 1, 1)
        assert first.cause == "desync" and first.draw_shift == 1 and first.support == ""
        assert set(units.root) == {"desync"}
        # Counter-based draws keep the two exports synchronized.
        for seed in range(50):
            a = run(late, lookup, seed, "appearance")
            b = run(full, lookup, seed, "appearance")
            assert len(trace(a, b)) == 0
            cols = ["appearance", "base", "sampled"]
            m = a[0][cols].merge(b[0][cols], on=["appearance", "base"])
            assert len(m) == 6 and (m.sampled_x == m.sampled_y).all()

    def test_sequence(self):
        before = run(rows(*OUT[:2]), {(1, 3): entry([4, -1, 0])})
        after = run(rows((0, 2, 0, 4, 0), (2, 3, 4, 2, 0)), {})
        second = one(trace(before, after), 1, 2)
        assert (second.cause, second.root, second.first_appearance) == ("upstream", "sequence", 0)

    def test_matched_and_cli(self):
        late = pd.concat(
            [rows(*CLIMB, start=1, game=g, year=2024) for g in range(8)]
            + [rows(*CLIMB, game=99, year=2023)]
        )
        lead = pd.concat(
            [rows((0, 25, 0, 0, 0), game=g, year=2024) for g in range(8)], ignore_index=True
        )
        full = pd.concat([lead, late])

        def fit(frame, year, min_support):
            assert (frame.year < year).any()
            return {(0, 1): COIN, (1, 3): entry([4, 1, 0], [4, -1, 0], p=[0.5, 0.5])}

        trans, units = matched(late, full, [1, 2, 3], [2024], 1, ("row", "appearance"), fit=fit)
        app = trans[trans.draws.eq("appearance")]
        changed = [c for c in trans.columns[5:] if c.split("_")[0] != c.split("_")[1]]
        assert (app[changed] == 0).all(axis=None)
        row = trans[trans.draws.eq("row")].set_index(["seed", "year", "base"])
        pooled = row.loc[("pooled", "all", "all")]
        per_seed = row.loc[[(s, "all", "all") for s in ("1", "2", "3")]]
        assert pooled.common == 3 * 6 * 8 and (pooled[changed] == per_seed[changed].sum()).all()
        assert pooled[changed].sum() == len(units) > 0
        assert set(units.draws) == {"row"} and set(units.root) == {"desync"}
        why = causes(units)
        assert why[why.seed.eq("pooled") & why.base.eq("all")].n.sum() == len(units)
        empty = pd.DataFrame(columns=["draws", "seed", "year", "base", "pair"])
        assert len(transitions(empty)) == 0
        stub = types.ModuleType("pesisresearch.movement_model")
        stub.fit_lookup = fit
        stub.audit = lambda frame: pd.Series("complete", index=frame.index)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), patch.dict(
            sys.modules, {"pesisresearch.movement_model": stub}
        ):
            a, b = Path(tmp) / "after.csv", Path(tmp) / "before.csv"
            full.to_csv(a, index=False)
            late.to_csv(b, index=False)
            diagnose = ["--seeds", "1", "2", "3", "--diagnose-draws", "row", "appearance"]
            main([str(a), "--before", str(b), "--out", tmp, "--years", "2024", *diagnose])
            seeds = pd.read_csv(Path(tmp) / "seeds.csv")
            assert set(seeds.seed.astype(str)) == {"1", "2", "3", "pooled"}
            assert set(seeds.draws) == {"row", "appearance"}
            div = pd.read_csv(Path(tmp) / "divergence.csv")
            assert len(div) == len(units) and (Path(tmp) / "causes.csv").exists()
            # The default main run is unchanged by the diagnostic options.
            main([str(a), "--out", tmp + "/x", "--years", "2024"])
            chains = pd.read_csv(Path(tmp) / "chains.csv")
            pd.testing.assert_frame_equal(chains, pd.read_csv(Path(tmp) / "x" / "chains.csv"))
