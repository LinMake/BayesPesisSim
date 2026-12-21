"""Actor-linked fate of each starting runner. A training-label audit, never a pre-match feature.

One record per base occupied at the start of an appearance, keyed by HALF, appearance and
origin. The starting runner is the opening snapshot's occupant, as in matchups.examples.

Replay vocabulary (bayespesissim.reconstruction.replay writes one name per feed event to
`actions` and the first listed person of each non-announcement event to `actors`):
  * NO_ACTOR: "laiton" (foul), "skip" and "technical" carry no actor (hitter.actors).
  * out: a name starting with "paloi" (replay.play `removed`, replay text_outs).
    "paloi kärpäsenä" is a pickoff (opportunity.labels, audit.compare): an out, but not an
    advance attempt.
  * wound: "haavoittui" (replay.play `removed`, audit.events `caught`). Not an out.
  * move: names starting with "eteni", "sai vapaataipaleen" or "karkasi" (replay text_runs).
    The destination word is not exported, so a move is located from the snapshots.
  * HOMERUN: "löi kunnarin!" scores the batter (replay text_runs).
Official point-attempt totals count successes, wounds and outs excluding pickoffs as tries
(audit.compare batpe_tries). Only those own labels confirm an attempt here.
"""
from argparse import ArgumentParser
import numpy as np
import pandas as pd
from .turns import HALF

KEYS = HALF + ["appearance"]
BASES = ["first", "second", "third"]
NO_ACTOR = ("laiton", "skip", "technical", "")
OUT, PICKOFF, WOUND, HOMERUN = "paloi", "paloi kärpäsenä", "haavoittui", "löi kunnarin!"
MOVES = ("eteni", "sai vapaataipaleen", "karkasi")
CLASSES = ["advance", "score", "hold", "out", "wound", "unresolved"]
ATTEMPTS = ["confirmed", "non-attempt", "unknown"]
# Columns needed from the replay plays parquet.
PLAYS = (
    KEYS
    + ["sequence", "batter", "actions", "actors", "outs_before", "outs_added", "outs_after"]
    + ["runs_added"]
    + [b + "_before" for b in BASES]
    + [b + "_after" for b in BASES]
)
RECORD = KEYS + ["sequence", "batter", "outs_start", "start_mask", "isolated", "origin", "runner"]
RECORD += ["resolution", "attempt", "dest", "reason", "evidence", "quarantined", "third_out"]
RECORD += ["unaligned"]
# Safe join from states.parquet (hitter.evidence) for downstream event models.
JOIN = ["year", "date", "outs", "slot", "batter", "pitcher", "team", "opp", "offense", "home"]
JOIN += ["s", "t", "runs", "made", "mask", "usable"]


def kind(label):
    if label.startswith(OUT):
        return "out"
    if label == WOUND:
        return "wound"
    if label.startswith(MOVES):
        return "move"
    return "other"


def pairs(actions, actors):
    """Return (label, actor) pairs, or None when labels and actors cannot be aligned."""
    labels = [s for s in str(actions).split("|") if s not in NO_ACTOR]
    ids = [] if pd.isna(actors) or actors == "" else str(actors).split(",")
    if len(labels) != len(ids) or not all(i.isdigit() for i in ids):
        return None
    return [(l, int(i)) for l, i in zip(labels, ids)]


def ident(x):
    return None if pd.isna(x) else int(x)


def bases(row, when):
    return [ident(getattr(row, f"{b}_{when}")) for b in BASES]


def where(snap, runner):
    return snap.index(runner) + 1 if runner in snap else 0


def scorers(row, labels):
    """People credited with a run on one play. None when runs cannot cover them all."""
    before, after = bases(row, "before"), bases(row, "after")
    own = {}
    for l, who in labels:
        own.setdefault(who, set()).add(kind(l) if l != HOMERUN else "homerun")
    found = {
        p
        for p in before
        if p is not None
        and p not in after
        and "move" in own.get(p, ())
        and not own[p] & {"out", "wound"}
    }
    batter = ident(row.batter)
    if batter is not None and "homerun" in own.get(batter, ()):
        found.add(batter)
    runs = 0 if pd.isna(row.runs_added) else int(row.runs_added)
    return found if len(found) <= runs else None


def resolve(group):
    """Classify every starting runner of one appearance, ordered by sequence."""
    rows = list(group.sort_values("sequence").itertuples(index=False))
    start = bases(rows[0], "before")
    batter = ident(rows[0].batter)
    parsed = [pairs(r.actions, r.actors) for r in rows]
    live = any(
        s not in ("skip", "technical", "") for r in rows for s in str(r.actions).split("|")
    )
    credit = [None if p is None else scorers(r, p) for r, p in zip(rows, parsed)]
    out = []
    for origin, runner in enumerate(start, 1):
        if runner is None:
            continue
        own = [l for p in parsed if p for l, who in p if who == runner]
        kinds = {kind(l) for l in own}
        attempt = "unknown"
        if kinds & {"move", "wound"} or any(l.startswith(OUT) and l != PICKOFF for l in own):
            attempt = "confirmed"
        fates = set()
        if "out" in kinds:
            fates.add("out")
        if "wound" in kinds:
            fates.add("wound")
        reason = ""
        seen = True
        gone = None
        third = False
        for i, r in enumerate(rows):
            before, after = where(bases(r, "before"), runner), where(bases(r, "after"), runner)
            if not seen and (before or after):
                reason = "reappeared"
            if seen and before and not after and gone is None:
                gone = i
            seen = bool(after)
            third |= r.outs_added > 0 and r.outs_after >= 3
        final = where(bases(rows[-1], "after"), runner)
        if final > origin:
            fates.add("advance")
        elif final == origin:
            fates.add("hold" if "move" not in kinds else "move_without_progress")
        elif final:
            fates.add("reverse")
        elif gone is not None:
            r, p, c = rows[gone], parsed[gone], credit[gone]
            if c is not None and runner in c:
                fates.add("score")
            elif not fates:
                others = p is not None and any(kind(l) == "out" for l, who in p if who != runner)
                if p is None:
                    reason = "unaligned_actors"
                elif c is None and kinds & {"move"}:
                    reason = "run_shortfall"
                elif r.outs_added > 0 and r.outs_after >= 3:
                    reason = "terminal_clear"
                elif others:
                    reason = "other_actor_out"
                elif r.runs_added > 0:
                    reason = "unlinked_run"
                else:
                    reason = "disappeared"
        else:
            reason = reason or "snapshot_gap"
        if start.count(runner) > 1 or runner == batter:
            reason = "duplicate_runner"
        quarantined = bool(reason in ("reappeared", "duplicate_runner") or len(fates) > 1)
        if len(fates) > 1 or fates & {"reverse", "move_without_progress"}:
            reason = reason or "conflict:" + "+".join(sorted(fates))
            quarantined = True
        if reason:
            resolution = "unresolved"
        else:
            resolution = fates.pop()
        if resolution == "hold" and not live:
            attempt = "non-attempt"
        dest = {"advance": final, "hold": final, "score": 4, "out": 0, "wound": 0}
        out.append(
            dict(
                origin=origin,
                runner=runner,
                resolution=resolution,
                attempt=attempt,
                dest=dest.get(resolution, -1),
                reason=reason,
                evidence="|".join(own) + f";final={final}",
                quarantined=quarantined,
                third_out=third,
                unaligned=any(p is None for p in parsed),
            )
        )
    return out


def outcomes(plays):
    """One record per initially occupied base. Plays need the PLAYS columns."""
    records = []
    for key, group in plays.groupby(KEYS, sort=True):
        first = group.sort_values("sequence").iloc[0]
        mask = sum(1 << j for j, b in enumerate(BASES) if pd.notna(first[b + "_before"]))
        for r in resolve(group):
            records.append(
                dict(
                    zip(KEYS, key),
                    sequence=int(first.sequence),
                    batter=ident(first.batter),
                    outs_start=int(first.outs_before),
                    start_mask=mask,
                    isolated=mask in (1, 2, 4),
                    **r,
                )
            )
    frame = pd.DataFrame(records, columns=RECORD)
    return frame.astype({"runner": "Int64", "batter": "Int64"})


def link(records, states):
    """Attach the join columns from states.parquet. Unlinked rows keep NaN and linked=False."""
    cols = [c for c in JOIN if c in states.columns and c != "batter"]
    s = states[KEYS + cols + (["batter"] if "batter" in states.columns else [])]
    s = s.rename(columns={"batter": "state_batter"}).drop_duplicates(KEYS)
    z = records.merge(s.assign(linked=True), on=KEYS, how="left", validate="m:1")
    z["linked"] = z.linked.eq(True)
    return z


def proxy(frame):
    """The matchups.examples advancement proxy, copied without change."""
    return ((frame.runs > 0) | ((frame.t < 24) & (frame.t % 8 > frame["mask"]))).astype(int)


def compare(records, sample):
    """Compare isolated actor labels with the matchups.examples proxy sample.

    `records` come from link(); `sample` is matchups.examples output with KEYS, mask, runner
    and advanced. Multiple-runner records are reported separately and never compared.
    """
    r = records.copy()
    r["year"] = r.get("year", pd.Series(np.nan, index=r.index))
    r["bit"] = np.left_shift(1, r.origin.astype(int) - 1)
    s = sample[KEYS + ["mask", "runner", "advanced"]].rename(
        columns={"mask": "bit", "runner": "proxy_runner"}
    )
    r = r.merge(s, on=KEYS + ["bit"], how="left", validate="m:1")
    r["excluded"] = np.select(
        [
            ~r.isolated.to_numpy(bool),
            r.advanced.isna().to_numpy(),
            r.proxy_runner.astype(float).ne(r.runner.astype(float)).to_numpy(),
        ],
        ["multi_runner", "not_in_proxy_sample", "runner_mismatch"],
        "",
    )
    r["unknown"] = r.resolution.eq("unresolved")
    by = ["year", "origin"]
    iso = r[r.excluded.eq("")]
    confusion = (
        iso.assign(proxy=iso.advanced.astype(int))
        .groupby(by + ["proxy", "resolution"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
    )
    opportunities = (
        r.groupby(by + ["isolated"], dropna=False)
        .agg(
            n=("runner", "size"),
            compared=("excluded", lambda x: x.eq("").sum()),
            unknown=("unknown", "sum"),
            quarantined=("quarantined", "sum"),
            confirmed=("attempt", lambda x: x.eq("confirmed").sum()),
            non_attempt=("attempt", lambda x: x.eq("non-attempt").sum()),
        )
        .reset_index()
    )
    opportunities["unknown_fraction"] = opportunities.unknown / opportunities.n
    reasons = r.excluded.where(r.excluded.ne(""), r.reason)
    exclusions = (
        r.assign(why=reasons)[reasons.ne("")]
        .groupby(by + ["isolated", "why"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
    )
    multi = (
        r[~r.isolated]
        .groupby(by + ["start_mask", "resolution", "attempt"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
    )
    return dict(
        confusion=confusion, opportunities=opportunities, exclusions=exclusions, multi=multi
    )


def main():
    """Local-only export. Reads private replay and model files inside this function only."""
    parser = ArgumentParser()
    parser.add_argument("--first", type=int, default=2021)
    parser.add_argument("--last", type=int, default=2026)
    args = parser.parse_args()
    from bayespesissim.config import REPLAY
    from .common import Snapshot
    from .hitter import evidence
    from .matchups import examples

    out = Snapshot("RunnerOutcomes")
    data = evidence(out)
    years = set(map(str, range(args.first, args.last + 1)))
    plays = pd.concat(
        [
            pd.read_parquet(out.source(f), columns=PLAYS)
            for f in sorted((REPLAY / "plays").glob("*.parquet"))
            if f.name[:4] in years
        ],
        ignore_index=True,
    )
    plays = plays[plays.game_id.isin(data.game_id) & (plays.period < 2)]
    records = link(outcomes(plays), data)
    records.to_parquet(out.folder / "outcomes.parquet", index=False)
    tables = compare(records, examples(data, out))
    for name, frame in tables.items():
        out.write(name, frame)
    counts = records.groupby(["origin", "resolution"]).size().unstack(fill_value=0)
    out.finish(
        "# Runner outcomes by actor\n\n"
        + counts.to_string()
        + "\n\nTraining labels only. Quarantined rows carry conflicting evidence.\n"
    )


if __name__ == "__main__":
    main()
