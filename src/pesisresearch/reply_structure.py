"""Offline role and score-state diagnostics for complete #27 appearance panels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .rotation_exposure import HALF, KEY, compare, trace

HALF_GROUP = ["year", "period", "inning", "turn"]
STATE = HALF_GROUP + ["outs", "regular", "margin"]
ROUTE = ["year", "previous_mask", "previous_outs", "previous_role", "role",
         "previous_scoreless", "continuity"]
COUNTS = ["appearances", "quarantine", "clean", "chances", "known_decisions",
          "attempts", "known_outcomes", "successes", "scoring_chances", "runs_clean", "outs_made",
          "rotation_ends", "third_ends", "winning_ends", "unresolved_ends",
          "skip_slots", "unknown_offsets", "jokers", "flagged", "raw_runs",
          "raw_winning_runs", "winning_runs", "third_scores", "other_runs",
          "unattributed_runs"]


def prepare(rows):
    """Validate and annotate private #27 rows, preserving all winning runs."""
    if rows.empty or "margin" not in rows:
        raise ValueError("Require complete halves with pre-play margin")
    t = trace(rows)
    margin = pd.to_numeric(rows.margin, errors="raise")
    if margin.isna().any() or not np.isfinite(margin).all() or not margin.eq(margin.round()).all():
        raise ValueError("Invalid margin")
    t["margin"] = margin.to_numpy(dtype=int)
    for col in ("attempt", "success", "third_scored", "same_third"):
        v = rows.get(col, pd.Series(np.nan, index=rows.index))
        if not (v.isna() | v.isin([0, 1])).all():
            raise ValueError(col)
        t[col] = v.to_numpy(dtype=float, na_value=np.nan)
    t = t.sort_values(KEY).reset_index(drop=True)
    t["role"] = (t.slot-1)//3 + 1
    half = t.groupby(["source", "draw"] + HALF, sort=False)
    if half["margin"].transform("first").add(t.prior).ne(t.margin).any():
        raise ValueError("Margin must precede the play and include earlier runs")
    prev = half.s.shift()
    t["previous_mask"] = prev % 8
    t["previous_outs"] = prev // 8
    t["previous_role"] = half.role.shift()
    t["previous_scoreless"] = half.runs.shift().eq(0)
    t["continuity"] = t.same_third.fillna(-1).astype(int)
    third = (t.s % 8).ge(4)
    if (t.same_third.notna() & ~(third & t.previous_mask.ge(4))).any():
        raise ValueError("Continuity requires two occupied thirds")
    if (t.success.notna() & ~t.attempt.eq(1)).any():
        raise ValueError("Attempt outcome requires a confirmed attempt")
    scored = t.third_scored.fillna(t.success)
    if ((~third & (t.attempt.notna() | scored.notna())) |
            (scored.eq(1) & (t.runs.eq(0) | t.attempt.eq(0))) |
            (t.success.notna() & scored.ne(t.success))).any():
        raise ValueError("Inconsistent third-runner evidence")
    ok = ~t.quarantined
    t["appearances"] = 1
    t["quarantine"] = t.quarantined
    t["clean"] = ok
    t["chances"] = third & ok
    t["known_decisions"] = ok & t.attempt.notna()
    t["attempts"] = ok & t.attempt.eq(1)
    t["known_outcomes"] = ok & t.attempt.eq(1) & scored.notna()
    t["successes"] = ok & t.attempt.eq(1) & scored.eq(1)
    t["scoring_chances"] = third & ok & t.runs.gt(0)
    t["runs_clean"] = t.runs * ok
    t["outs_made"] = t.made * ok
    t["rotation_ends"] = ok & t.ending.eq("exhaustion")
    t["third_ends"] = ok & t.ending.eq("third_out")
    t["winning_ends"] = ok & t.ending.eq("winning_turn")
    t["unresolved_ends"] = ok & t.ending.eq("unresolved")
    t["skip_slots"] = t.gap * ok
    t["unknown_offsets"] = ok & t.offset_unknown
    t["jokers"] = ok & t.slot.ge(10)
    t["flagged"] = t.end_note.ne("")
    t["raw_runs"] = t.runs
    t["raw_winning_runs"] = t.runs * t.winning_turn
    t["winning_runs"] = t.raw_winning_runs * ok
    t["third_scores"] = ok & scored.eq(1)
    t["other_runs"] = (t.runs_clean - t.third_scores.astype(int)) * (scored.notna() | ~third)
    t["unattributed_runs"] = t.runs_clean * (third & scored.isna())
    return t


def _table(t, keys, draws):
    cells = t[keys].drop_duplicates()
    grid = cells.merge(draws.reset_index(), how="cross")
    totals = t.groupby(keys + ["source"], as_index=False)[COUNTS].sum()
    out = grid.merge(totals, on=keys + ["source"], how="left")
    out["missing"] = out.appearances.isna()
    out["success_rate"] = out.successes / out.known_outcomes.replace(0, np.nan)
    out["any_run_rate"] = out.scoring_chances / out.chances.replace(0, np.nan)
    return out


def audit(rows):
    """Return aggregate state, route, continuity, depth and omission frames."""
    t = prepare(rows)
    if set(t.source) == {"observed"} or "observed" not in set(t.source):
        raise ValueError("Include observed and simulated traces")
    games = t.groupby(["source", "draw"]).game_id.nunique()
    if not games.eq(t.game_id.nunique()).all() or t.groupby("game_id").year.nunique().gt(1).any():
        raise ValueError("Require identical games and seasons for every draw")
    draws = t.groupby("source").draw.nunique().rename("draws")
    depths, omitted = compare(t, by=HALF_GROUP)
    omitted = omitted.join(t.groupby("game_id").year.first(), on="game_id")
    states = _table(t, STATE, draws)
    expected = (t[t.source.eq("observed")].drop_duplicates(HALF)
                .groupby(HALF_GROUP).size().rename("reference_halves"))
    states = states.join(expected, on=HALF_GROUP)
    denom = states.reference_halves * states.draws
    states["chances_per_100"] = 100 * states.chances / denom
    states["clean_per_100"] = 100 * states.clean / denom
    # Missing cells remain undefined. Only subtract on shared support.
    rates = ["clean_per_100", "chances_per_100", "success_rate", "any_run_rate"]
    reference = states[states.source.eq("observed")].set_index(STATE)[rates]
    states = states.join(reference.add_prefix("observed_"), on=STATE)
    for rate in rates:
        states["delta_" + rate] = states[rate] - states["observed_" + rate]
    loaded = t[t.inning.eq(3) & t.turn.eq(1) & t.s.eq(23) & t.previous_mask.notna()]
    # A model may lack runner identifiers. Compare all routes before stratifying.
    routes = _table(loaded, ROUTE[:-1], draws)
    identity = _table(loaded, ROUTE, draws)
    for table in (routes, identity):
        table["priority"] = table.previous_mask.eq(7) & table.previous_outs.eq(1)
    # Omit private fixture identifiers from CLI reports.
    return dict(states=states, loaded=routes, continuity=identity, depths=depths,
                omissions=omitted.groupby(HALF_GROUP + ["source", "status", "referenced"]).size().reset_index(name="n"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reports = audit(pd.read_csv(args.input))
    args.output.mkdir(parents=True, exist_ok=False)
    for name, table in reports.items():
        table.to_csv(args.output / (name + ".csv"), index=False)
