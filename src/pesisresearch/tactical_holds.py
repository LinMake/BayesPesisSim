"""Offline audit of lone-third decisions (#30). Never feed a future snapshot to prediction."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from bayespesissim.rules.periods import CONTINUATIONS

from . import runner_outcomes as ro
from . import scoring_gate
from .common import Snapshot

KEY = ro.KEYS
PLAY = ["game_id", "sequence"]
EXTRA = ["announced", "issues"]
POINT = ["gid", "seq", "point", "actor", "b", "action", "success", "fail"]
CANDIDATES = ("stay_batter_reached", "stay_batter_out", "stay_batter_wound")
CONFLICTS = {
    "duplicate_state",
    "state_conflict",
    "snapshot_conflict",
    "actor_conflict",
    "point_conflict",
    "replay_issue",
    "batter_mismatch",
    "invalid_state",
    "quarantined",
    "contradicted_evidence",
    "flagged",
    "multi_runner",
    "label_conflict",
    "invalid_id",
}


def _snapshot(play, when):
    return (*ro.bases(play, when), getattr(play, "outs_" + when))


def _next_state(last, following, state, duplicate, destination, year):
    """Check only the immediate successor. A new half can never corroborate a stay."""
    if following is None:
        return "no_next_appearance"
    if following.appearance != last.appearance + 1 or not following.announced:
        return "interrupted_turn"
    snap = _snapshot(following, "before")
    if _snapshot(last, "after") != snap:
        return "snapshot_conflict"
    if duplicate:
        return "duplicate_state"
    if state is None:
        return "missing_next_link"
    mask = sum(1 << i for i, runner in enumerate(snap[:3]) if runner is not None)
    if pd.isna(following.batter) or pd.isna(state.batter):
        return "missing_next_actor"
    if following.batter in snap[:3] or following.batter <= 0:
        return "actor_conflict"
    expected = (year, following.batter, snap[3], mask, 8 * snap[3] + mask)
    observed = (state.year, state.batter, state.outs, state.mask, state.s)
    if any(pd.isna(v) for v in observed) or pd.isna(destination):
        return "missing_next_link"
    if observed != expected or state.s != destination or following.year != year:
        return "state_conflict"
    return "matched"


def _exclusion(r, rows, successor, duplicate):
    """Apply the original gate and check each intervening snapshot."""
    if duplicate:
        return "duplicate_state"
    if r.quarantined:
        return "quarantined"
    if r.gate not in ("attempt", "hold", "unknown_attempt", "unresolved", "not_usable"):
        return r.gate
    if rows[-1].position - rows[0].position + 1 != len(rows):
        return "snapshot_conflict"
    if any(p.issues for p in rows):
        return "replay_issue"
    if r.unaligned:
        return "unaligned_evidence"
    if any(pd.isna(x) for x in (r.year, r.outs, r.runs, r.made, r.t)):
        return "missing_value"
    if (
        r.year != rows[0].year
        or r.outs != r.outs_start
        or sum(p.runs_added for p in rows) != r.runs
        or sum(p.outs_added for p in rows) != r.made
    ):
        return "state_conflict"
    for i, p in enumerate(rows):
        if i and _snapshot(rows[i - 1], "after") != _snapshot(p, "before"):
            return "snapshot_conflict"
        if p.outs_after != p.outs_before + p.outs_added:
            return "snapshot_conflict"
        for when in ("before", "after"):
            occupied = [b for b in ro.bases(p, when) if b is not None]
            if len(occupied) != len(set(occupied)):
                return "snapshot_conflict"
    if successor in CONFLICTS:
        return successor
    return None


def _reason(r, rows, tags, successor, duplicate):
    """Give each start one reason, retaining the original #21 verdict separately."""
    excluded = _exclusion(r, rows, successor, duplicate)
    if excluded:
        return excluded
    active = rows[: len(rows) - r.skips]
    if (
        not active[0].announced
        or any(p.announced for p in active[1:])
        or any(pd.isna(p.batter) for p in active)
    ):
        return "interrupted_turn"
    labels = [pair for p in active for pair in ro.pairs(p.actions, p.actors)]
    own = [name for name, who in labels if who == r.runner]
    if any(who not in (r.runner, r.batter) for _, who in labels):
        return "actor_conflict"
    # The original resolver treats only the exact, unsuffixed string as a pickoff.
    pick = any(name.startswith(ro.PICKOFF) for name in own)
    if tags:
        tag = tags[0]
        if (
            len(tags) != 1
            or pd.isna(tag.actor)
            or tag.actor != r.runner
            or pd.isna(tag.b)
            or tag.b != r.batter
            or pd.isna(tag.success)
            or pd.isna(tag.fail)
            or (tag.success, tag.fail) not in ((1, 0), (0, 1))
            or str(tag.action).startswith(ro.PICKOFF) != pick
            or tag.success != int(r.resolution == "score")
            or r.resolution not in ("score", "out", "wound")
        ):
            return "point_conflict"
    if pick:
        if len(own) != 1 or r.resolution != "out" or r.made < 1:
            return "actor_conflict"
        return "pickoff"
    if r.gate == "attempt":
        if sum(name.startswith(ro.OUT) for name, _ in labels) != r.made:
            return "actor_conflict"
        return "attempt_" + r.resolution
    if r.third_out:
        return "third_out"
    if r.gate == "not_usable":
        return "not_usable"
    if r.resolution != "hold":
        return "unresolved"
    return _stay_reason(r, active, labels, own, successor)


def _stay_reason(r, active, labels, own, successor):
    """Only live, corroborated stays enter the review sample as candidates."""
    if (
        own
        or r.runs
        or any(
            ro.ident(p.third_before) != r.runner or ro.ident(p.third_after) != r.runner
            for p in active
        )
    ):
        return "actor_conflict"
    if any("technical" in p.actions or "skip" in p.actions for p in active):
        return "administrative"
    if "laiton" in active[-1].actions:
        return "terminal_foul"
    if not labels:
        return "interrupted_turn"
    if len(labels) != 1 or not ro.pairs(active[-1].actions, active[-1].actors):
        return "ambiguous_event"
    if successor != "matched":
        return successor
    # Positive evidence of a completed live play, with a second view of the same runner.
    # This establishes a stay, but does not identify a coach's decision.
    name = labels[0][0]
    first, second, _ = ro.bases(active[-1], "after")
    if any(_snapshot(p, "before") != _snapshot(p, "after") for p in active[:-1]):
        return "snapshot_conflict"
    if name == "eteni":
        if (first, second) not in ((r.batter, None), (None, r.batter)) or r.made:
            return "snapshot_conflict"
        return "stay_batter_reached"
    if name in (ro.OUT, ro.WOUND):
        if first is not None or second is not None or r.made != int(name == ro.OUT):
            return "snapshot_conflict"
        return "stay_batter_out" if name == ro.OUT else "stay_batter_wound"
    return "ambiguous_event"


def trace(plays, states, events):
    """Trace regulation replay starts, including those absent from the model table.

    plays includes year from the replay filename. states is the appearance table. events
    contains independent point credits from the integrity audit. Input order is irrelevant.
    """
    p = (
        plays.loc[
            plays.period.isin([0, 1])
            & plays.inning.between(0, 3)
            & ~plays.game_id.isin(CONTINUATIONS)
        ]
        .sort_values(PLAY)
        .reset_index(drop=True)
    )
    if p[KEY + ["sequence", "year"]].isna().any().any() or p.duplicated(PLAY).any():
        raise ValueError("Missing replay keys or duplicate game/sequence")
    p = p.fillna({"issues": "", "actions": "", "actors": "", "announced": False})
    starts = p[
        ~p.duplicated(KEY)
        & p.first_before.isna()
        & p.second_before.isna()
        & p.third_before.notna()
        & p.appearance.gt(0)
    ]
    if starts.empty:
        raise ValueError("No regulation lone-third starts found")
    # Keep original positions so a missing/intervening appearance cannot be jumped over.
    focus = p.assign(position=p.index).merge(starts[KEY], on=KEY, validate="m:1")
    groups = {}
    for play in focus.itertuples(index=False):
        groups.setdefault(tuple(getattr(play, c) for c in KEY), []).append(play)
    duplicates = set(
        states.loc[states.duplicated(KEY, keep=False), KEY].itertuples(index=False, name=None)
    )
    unique = states.drop_duplicates(KEY, keep=False)
    next_keys = starts[KEY].assign(appearance=starts.appearance + 1)
    successors = unique.merge(next_keys, on=KEY, validate="1:1")
    lookup = {tuple(getattr(s, c) for c in KEY): s for s in successors.itertuples(index=False)}
    linked = ro.link(ro.outcomes(focus), unique)
    _, audit = scoring_gate.classify(linked)
    linked["gate"] = audit.reason
    points = {}
    for tag in events.loc[events.point.eq(3), POINT].itertuples(index=False):
        points.setdefault((tag.gid, tag.seq), []).append(tag)
    idx = sorted({g[-1].position + 1 for g in groups.values()} - {len(p)})
    following = dict(zip(idx, p.iloc[idx].itertuples(index=False)))
    records = []
    for r in linked.itertuples(index=False):
        key = tuple(getattr(r, c) for c in KEY)
        rows = groups[key]
        nxt = following.get(rows[-1].position + 1)
        if nxt and tuple(getattr(nxt, c) for c in ro.HALF) != key[:-1]:
            nxt = None
        next_key = (*key[:-1], key[-1] + 1)
        status = _next_state(
            rows[-1], nxt, lookup.get(next_key), next_key in duplicates, r.t, rows[0].year
        )
        if status == "matched" and pd.notna(r.batter) and nxt.batter == r.batter:
            status = "interrupted_turn"
        tags = [t for play in rows for t in points.get((r.game_id, play.sequence), ())]
        reason = _reason(r, rows, tags, status, key in duplicates)
        records.append(
            dict(
                **dict(zip(KEY, key)),
                year=rows[0].year,
                outs=r.outs_start,
                runner=r.runner,
                batter=r.batter,
                sequence=r.sequence,
                last_sequence=rows[-1].sequence,
                next_sequence=nxt.sequence if nxt else None,
                next_third=nxt.third_before if nxt else None,
                successor=status,
                skips=r.skips,
                point_tags=len(tags),
                gate=r.gate,
                resolution=r.resolution,
                detail=r.reason,
                labels=r.labels,
                third_out=r.third_out,
                reason=reason,
                quarantined=reason in CONFLICTS,
                candidate=reason in CANDIDATES,
                decision="attempt" if reason.startswith("attempt_") else "unknown",
            )
        )
    return pd.DataFrame(records)


def _counts(d):
    n = len(d)
    attempts = int(d.decision.eq("attempt").sum())
    holds = int(d.decision.eq("hold").sum())
    return {
        "starts": n,
        "gate_attempts": d.gate.eq("attempt").sum(),
        "gate_holds": d.gate.eq("hold").sum(),
        "gate_unknown": d.gate.eq("unknown_attempt").sum(),
        "gate_excluded": (~d.gate.isin(["attempt", "hold", "unknown_attempt"])).sum(),
        "attempts": attempts,
        "holds": holds,
        "unknown": n - attempts - holds,
        "candidates": d.candidate.sum(),
        "quarantined": d.quarantined.sum(),
        "coverage": (attempts + holds) / n if n else np.nan,
    }


def reports(d):
    """Emit zero-denominator strata explicitly and keep training separate from evaluation."""
    by_year, folds, reasons = [], [], []
    for year in range(2021, 2027):
        season = d[d.year.eq(year)]
        for outs in ("all", 0, 1, 2):
            subset = season if outs == "all" else season[season.outs.eq(outs)]
            by_year.append(dict(year=year, outs=outs, **_counts(subset)))
        if year < 2023:
            continue
        for split, data in [("train", d[d.year.between(2021, year - 1)]), ("test", season)]:
            for outs in ("all", 0, 1, 2):
                subset = data if outs == "all" else data[data.outs.eq(outs)]
                folds.append(dict(fold=year, split=split, outs=outs, **_counts(subset)))
            reasons.append(
                data.groupby(["outs", "gate", "reason", "successor"], dropna=False)
                .size()
                .rename("n")
                .reset_index()
                .assign(fold=year, split=split)
            )
    return {
        "yearly": pd.DataFrame(by_year),
        "folds": pd.DataFrame(folds),
        "reasons": pd.concat(reasons, ignore_index=True),
        "exclusions": d.groupby(["year", "outs", "gate", "reason", "detail"], dropna=False)
        .size()
        .rename("n")
        .reset_index(),
    }


def sample_plays(d, plays, n):
    """Seeded sample per season and stay type, plus all legacy holds. Local review only."""
    pool = d[d.candidate].sample(frac=1, random_state=30)
    chosen = pool.groupby(["year", "reason"]).head(n)
    review = pd.concat([chosen, d[d.gate.eq("hold")]]).drop_duplicates(KEY)
    review = review.assign(start_sequence=review.sequence)
    current = plays.merge(review[KEY + ["start_sequence", "reason"]], on=KEY, validate="m:1")
    following = review.dropna(subset=["next_sequence"])[
        ["game_id", "next_sequence", "start_sequence", "reason"]
    ]
    following = following.rename(columns={"next_sequence": "sequence"})
    after = plays.merge(following, on=PLAY, validate="1:1")
    return pd.concat([current.assign(stage="current"), after.assign(stage="next")]).sort_values(
        ["game_id", "start_sequence", "sequence"]
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=5, help="review rows per year and stay type")
    args = parser.parse_args()
    if args.sample < 0:
        parser.error("--sample must be nonnegative")
    from bayespesissim.config import AUDIT, MODEL, REPLAY

    years = set(map(str, range(2021, 2027)))
    files = sorted(f for f in (REPLAY / "plays").glob("*.parquet") if f.name[:4] in years)
    missing = set(range(2021, 2027)) - {int(f.name[:4]) for f in files}
    if missing:
        parser.error(
            f"Missing replay seasons {sorted(missing)}. Run steps 01 through 03, including 02b."
        )
    out = Snapshot("TacticalHolds")
    out.config["research"].update(
        experiment="TacticalHolds",
        parent="scoring_gate",
        change="Audit lone-third stays",
        first_year=2021,
        sample=args.sample,
        sample_seed=30,
    )
    plays = pd.concat(
        [
            pd.read_parquet(out.source(f), columns=ro.PLAYS + EXTRA).assign(year=int(f.name[:4]))
            for f in files
        ],
        ignore_index=True,
    )
    columns = KEY + ["year", "batter", "outs", "slot", "mask", "s", "t", "usable", "runs", "made"]
    states = pd.read_parquet(out.source(MODEL / "states.parquet"), columns=columns)
    events = pd.read_parquet(out.source(AUDIT / "events.parquet"), columns=POINT)
    d = trace(plays, states, events)
    tables = reports(d)
    for name, table in tables.items():
        out.write(name, table)
    out.write("decisions", d)
    out.write("review", sample_plays(d, plays, args.sample))
    folds = tables["folds"]
    out.finish(
        "# Lone-third tactical audit\n\n"
        "Gate columns reproduce the original classifier on replay starts. "
        "Candidates remain unknown pending independent evidence of intent. "
        "Coverage is classified decisions divided by all starts.\n\n"
        + folds[folds.outs.eq("all")].to_string(index=False)
        + "\n\nNo model fitted. Review decisions.csv and review.csv locally.\n"
    )


if __name__ == "__main__":
    main()
