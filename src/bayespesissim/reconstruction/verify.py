"""Read back every partition and recompute totals without calling replay()."""
from pathlib import Path
import numpy as np
import pandas as pd
from bayespesissim.config import REPLAY as REPLAY_DIR

keys = ["game_id", "period", "inning", "turn"]


def verify():
    """Recompute official comparisons from the exported event partitions."""
    fixtures_by_id = pd.read_csv(REPLAY_DIR / "matches.csv").set_index(
        "game_id", verify_integrity=True
    )
    h = pd.read_csv(REPLAY_DIR / "halves.csv").set_index(keys, verify_integrity=True)
    errors = pd.read_csv(REPLAY_DIR / "exceptions.csv")
    assert set(fixtures_by_id.index) == set(pd.read_csv(REPLAY_DIR / "official.csv").game_id)
    totals = []
    for (year, phase), g in fixtures_by_id.groupby(["year", "phase"]):
        p = pd.read_parquet(REPLAY_DIR / f"plays/{year}_{phase}.parquet")
        assert set(p.game_id) == set(g.index)
        assert p.groupby("game_id").sequence.diff().dropna().gt(0).all()
        side = p.offense.eq(p.game_id.map(g.raw_home))
        assert (side | p.offense.eq(p.game_id.map(g.raw_away))).all()
        for name, mask in [("home", side), ("away", ~side)]:
            inc = p.runs_added.where(mask, 0)
            end = inc.groupby([p.game_id, p.period]).cumsum()
            assert (end == p[name + "_after"]).all() and (end - inc == p[name + "_before"]).all()
        for field, inc in [("outs", "outs_added"), ("half", "runs_added")]:
            end = p.groupby(keys)[inc].cumsum()
            assert (end == p[field + "_after"]).all() and (
                end - p[inc] == p[field + "_before"]
            ).all()
        ordinary = p.period.lt(3)
        for base in ["first", "second", "third"]:
            prior = p.groupby(keys)[base + "_after"].shift()
            assert (
                prior[ordinary].fillna(-1) == p.loc[ordinary, base + "_before"].fillna(-1)
            ).all()
        p["bad"] = p.issues.ne("") | p.batter.isna() | p.pitcher.isna() | p.slot.isna()
        p["pa_start"] = p.announced & ordinary & ~p.actions.str.startswith("skip")
        t = p.groupby(keys).agg(
            runs=("runs_added", "sum"),
            outs=("outs_added", "sum"),
            pa=("pa_start", "sum"),
            team=("offense", "first"),
            first=("sequence", "min"),
            last=("sequence", "max"),
            uncertain=("bad", "any"),
            events=("sequence", "size"),
        )
        for col in ["runs", "outs", "team", "first", "last", "pa"]:
            assert t[col].eq(h.loc[t.index, col]).all(), (year, phase, col)
        totals.append(t)
        if year == 2026 and phase == 2:
            p.loc[p.game_id == 146953].drop(columns=["bad", "pa_start"]).to_csv(
                REPLAY_DIR / "example_146953.csv", index=False
            )
    t = pd.concat(totals)
    assert t.index.is_unique and set(t.index) == set(h.index)
    q = h.join(t[["uncertain", "events"]]).reset_index()
    home = q.team.eq(q.game_id.map(fixtures_by_id.raw_home))
    scores = (
        q.groupby(["game_id", 2 * q.period + (~home).astype(int)])
        .runs.sum()
        .unstack()
        .reindex(index=fixtures_by_id.index, columns=range(8))
    )
    a = scores.fillna(0).to_numpy()
    assert np.array_equal(a, fixtures_by_id["rh1 ra1 rh2 ra2 rhs ras rhc rac".split()].values)
    diff = np.sign(a[:, ::2] - a[:, 1::2])
    verdict = diff[:, 0] + diff[:, 1]
    direct = (fixtures_by_id.year >= 2024) & (fixtures_by_id.phase == 1)
    verdict = np.where((verdict == 0) & ~direct, diff[:, 2], verdict)
    verdict = np.where((verdict == 0) & (direct | fixtures_by_id.superplayed), diff[:, 3], verdict)
    assert np.array_equal(np.sign(verdict), 2 * fixtures_by_id.winner.fillna(0.5) - 1)
    fixtures_by_id["exact"] = (
        fixtures_by_id.score_ok & fixtures_by_id.winner_ok & fixtures_by_id.teams_ok
    )
    fixtures_by_id["unresolved"] = fixtures_by_id.winner.isna()
    fixtures_by_id["events"] = q.groupby("game_id").events.sum()
    fixtures_by_id["structure_ok"] = ~fixtures_by_id.index.isin(
        errors.loc[
            errors.reason.isin(
                "length side_order opening_side super_format contest_format missing_period team_conflict reopened unassigned placeholder_score".split()
            ),
            "game_id",
        ]
    )
    q["exact"] = q.game_id.map(fixtures_by_id.exact)
    q["end_clear"] = q.end.isin(["three_outs", "winning_turn"])
    # Sampled exception rows cannot prove absence of warnings. Use full match counts.
    warnings = "order carry joker_repeat unannounced period_start past_rotation lineup_unknown skip_with_runners joker_limit after_third extra_out missing_snapshot inferred_team".split()
    clean = fixtures_by_id.reindex(columns=warnings, fill_value=0).sum(axis=1).eq(0)
    q["movement_screen"] = (
        q.exact & q.game_id.map(fixtures_by_id.structure_ok) & q.end_clear & ~q.uncertain
    )
    q["strict_screen"] = q.movement_screen & q.game_id.map(clean)
    q["year"] = q.game_id.map(fixtures_by_id.year)
    q.to_csv(REPLAY_DIR / "quality.csv", index=False)
    coverage = fixtures_by_id.groupby("year").agg(
        matches=("exact", "size"),
        events=("events", "sum"),
        scores=("score_ok", "sum"),
        winners=("winner_ok", "sum"),
        exact=("exact", "sum"),
        unresolved=("unresolved", "sum"),
        spatial=("spatial", "sum"),
    )
    coverage = coverage.join(
        q[q.period < 3]
        .groupby("year")
        .agg(
            halves=("end", "size"),
            movement_screen=("movement_screen", "sum"),
            strict_screen=("strict_screen", "sum"),
        )
    )
    coverage.to_csv(REPLAY_DIR / "coverage.csv")
    fixtures_by_id.loc[~fixtures_by_id.exact].to_csv(REPLAY_DIR / "discrepancies.csv")
    fixtures_by_id.groupby(["year", "phase"]).agg(
        matches=("exact", "size"),
        exact=("exact", "sum"),
        super_innings=("superplayed", "sum"),
        contests=("contest", "sum"),
        structure_ok=("structure_ok", "sum"),
    ).to_csv(REPLAY_DIR / "rules_by_season.csv")
    print(coverage.groupby(coverage.index >= 2021).sum().to_string())
    print(q[q.period < 3].groupby(q.year >= 2021).end.value_counts())


if __name__ == "__main__":
    verify()
