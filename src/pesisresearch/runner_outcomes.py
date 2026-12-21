"""Actor-linked fate of each starting runner. A training-label audit, never a pre-match feature.

One record per base occupied at the start of an appearance, keyed by HALF, appearance and
origin. The starting runner is the opening snapshot's occupant, as in matchups.examples.

Replay vocabulary (bayespesissim.reconstruction.replay writes one name per feed event to
`actions` and the first listed person of each non-announcement event to `actors`):
  * NO_ACTOR: "laiton" (foul), "skip" and "technical" are dropped from the labels before
    alignment (hitter.actors). That does not mean they never have an actor: archive "skip"
    rows carry the skipped player's ID, so such a row cannot be aligned (unaligned=True) and
    gives no label. A skip is never a runner movement.
  * out: a name starting with "paloi" (replay.play `removed`, replay text_outs).
    "paloi kärpäsenä" is a pickoff (opportunity.labels, audit.compare): an out, but not an
    advance attempt.
  * wound: "haavoittui" (replay.play `removed`, audit.events `caught`). Not an out.
  * move: names starting with "eteni", "sai vapaataipaleen" or "karkasi" (replay text_runs).
    The destination word is not exported, so a move is located from the snapshots.
  * HOMERUN: "löi kunnarin!" scores the batter (replay text_runs), who stays on third.
Official point-attempt totals count successes, wounds and outs excluding pickoffs as tries
(audit.compare batpe_tries). Only those own labels confirm an attempt here.

Kunnari evidence uses the vocabulary of the #1 training export (`evidence`, `kunnari`,
`marker`), evaluated per play: a marker is verified iff it is aligned to that play's batter, the
batter is on third after the play, the play credits a run and is not the third out. A verified
kunnari reserves one of the play's runs for the batter before any starting runner is credited.
A marker that cannot be aligned or is contradicted never lets a departing runner take that run.
A batter ID that changes between plays of one appearance makes every attribution ambiguous:
all its records are quarantined with reason batter_changed instead of guessing.

Active-play normalization (shared with #1, see trailing_skips): the replay files a skipped
batter's record under the previous appearance key. Only a verified, state-neutral trailing
suffix of such skip plays is left out of the active portion before batter-change detection and
actor attribution; every other check still runs. The input frame is not changed. Records carry
`skips` (trimmed plays) and `normalized`. outcomes(plays, normalize=False) is the raw behaviour.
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
RECORD += ["resolution", "attempt", "dest", "reason", "labels", "quarantined", "third_out"]
RECORD += ["unaligned", "marker", "kunnari", "evidence", "batters", "skips", "normalized"]
# Shared with the #1 export, worst first: absent evidence, contradicted, verified, no marker.
EVIDENCE = ["unaligned", "contradicted", "kunnari", "none"]
# Reasons that quarantine a record (conflicting rather than missing evidence).
QUARANTINE = ("reappeared", "duplicate_runner", "kunnari_contradicted", "batter_changed")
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


def kunnari(row, labels):
    """Kunnari evidence of one play: "none", "kunnari", "unaligned" or "contradicted"."""
    if HOMERUN not in str(row.actions).split("|"):
        return "none"
    if labels is None:
        return "unaligned"
    hitters = [who for l, who in labels if l == HOMERUN]
    after = bases(row, "after")
    runs = 0 if pd.isna(row.runs_added) else int(row.runs_added)
    ok = (
        hitters == [ident(row.batter)]
        and where(after, hitters[0]) == 3
        and runs >= 1
        and not (row.outs_added > 0 and row.outs_after >= 3)
    )
    return "kunnari" if ok else "contradicted"


def scorers(row, labels):
    """Starting runners credited with a run on one play, and the play's kunnari evidence.

    A verified kunnari keeps one run for the batter. The rest must cover every own mover who
    left the snapshot, otherwise nobody is credited (None). Unaligned or contradicted kunnari
    evidence credits nobody: that run could be the batter's.
    """
    status = kunnari(row, labels)
    if labels is None or status in ("unaligned", "contradicted"):
        return None, status
    before, after = bases(row, "before"), bases(row, "after")
    own = {}
    for l, who in labels:
        own.setdefault(who, set()).add(kind(l))
    found = {
        p
        for p in before
        if p is not None
        and p not in after
        and "move" in own.get(p, ())
        and not own[p] & {"out", "wound"}
    }
    runs = 0 if pd.isna(row.runs_added) else int(row.runs_added)
    runs -= status == "kunnari"
    return (found if len(found) <= runs else None), status


def resolve(group):
    """Classify every starting runner of one appearance, ordered by sequence."""
    rows = list(group.sort_values("sequence").itertuples(index=False))
    start = bases(rows[0], "before")
    batters = {ident(r.batter) for r in rows} - {None}
    parsed = [pairs(r.actions, r.actors) for r in rows]
    live = any(
        s not in ("skip", "technical", "") for r in rows for s in str(r.actions).split("|")
    )
    credit, status = zip(*[scorers(r, p) for r, p in zip(rows, parsed)])
    evidence = next(e for e in EVIDENCE if e in status + ("none",))
    verified = sum(e == "kunnari" for e in status)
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
                elif status[gone] == "contradicted":
                    reason = "kunnari_contradicted"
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
        if start.count(runner) > 1 or runner in batters:
            reason = "duplicate_runner"
        if len(batters) > 1:
            reason = "batter_changed"
        quarantined = bool(reason in QUARANTINE or len(fates) > 1)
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
                labels="|".join(own) + f";final={final}",
                quarantined=quarantined,
                third_out=third,
                unaligned=any(p is None for p in parsed),
                marker=evidence != "none",
                kunnari=verified,
                evidence=evidence,
                batters=len(batters),
            )
        )
    return out


def same(a, b):
    """Null-equal elementwise comparison of two snapshot columns."""
    return (a.isna() & b.isna()) | (a == b)


def trailing_skips(plays):
    """Boolean Series aligned to plays.index: True marks a verified trailing skip play.

    Groups are HALF + appearance in `sequence` order and `original` is the group's first
    non-null batter. The candidate suffix starts at the first play with a non-null batter other
    than `original` and runs to the end of the group. It is marked only if every play in it
    is a later batter's (not `original`, not null) pure skip: actions exactly ["skip"], actors
    exactly that batter's own ID, runs_added == outs_added == 0, outs_after == outs_before,
    identical before and after snapshots and a before snapshot equal to the previous play's
    after snapshot. All or nothing per group: a return of `original`, a live action, a state
    change, a wrong actor or a group without an `original` play other than a pure skip (an
    all-skip group) marks nothing.
    """
    p = plays.reset_index(drop=True)
    gid = p.groupby(KEYS, sort=False, dropna=False).ngroup()
    order = np.lexsort((p.sequence.to_numpy(), gid.to_numpy()))
    p, gid = p.iloc[order], gid.iloc[order]
    batter = p.batter.astype("float64")
    original = batter.groupby(gid).transform("first")
    later = batter.notna() & original.notna() & batter.ne(original)
    candidate = later.astype(int).groupby(gid).cummax().astype(bool)
    own = batter.map(lambda b: "" if pd.isna(b) else str(int(b)))
    pure = p.actions.map(lambda a: [x for x in str(a).split("|") if x] == ["skip"])
    # The active portion needs a real play of `original`: an all-skip group is not trimmed.
    active = (batter.eq(original) & ~pure).groupby(gid).transform("any")
    ok = later & pure & active
    ok &= pd.Series(
        [pd.notna(a) and str(a).split(",") == [o] for a, o in zip(p.actors, own)], p.index
    )
    ok &= p.runs_added.eq(0) & p.outs_added.eq(0)
    if "outs_before" in p and "outs_after" in p:
        ok &= p.outs_after.eq(p.outs_before)
    for b in BASES:
        before, after = p[b + "_before"].astype("float64"), p[b + "_after"].astype("float64")
        ok &= same(before, after) & same(before, after.groupby(gid).shift())
    bad = (candidate & ~ok).groupby(gid).transform("any")
    marked = (candidate & ~bad).to_numpy()
    out = np.zeros(len(p), bool)
    out[order] = marked
    return pd.Series(out, index=plays.index)


def outcomes(plays, normalize=True):
    """One record per initially occupied base. Plays need the PLAYS columns.

    With normalize (default) verified trailing skips (trailing_skips) are left out of the active
    portion; `skips` counts them per appearance. normalize=False is the raw behaviour, with
    skips=0 everywhere. The input frame is never changed.
    """
    marks = trailing_skips(plays).to_numpy() if normalize else np.zeros(len(plays), bool)
    trimmed = plays[marks].groupby(KEYS).size()
    records = []
    for key, group in plays[~marks].groupby(KEYS, sort=True):
        first = group.sort_values("sequence").iloc[0]
        mask = sum(1 << j for j, b in enumerate(BASES) if pd.notna(first[b + "_before"]))
        skips = int(trimmed.get(key, 0))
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
                    skips=skips,
                    normalized=skips > 0,
                )
            )
    frame = pd.DataFrame(records, columns=RECORD)
    types = {"runner": "Int64", "batter": "Int64", "kunnari": "int8", "batters": "int8"}
    return frame.astype(types | {"marker": bool, "skips": "int8", "normalized": bool})


LABELS = ["advance", "score", "out", "wound"]


def eligible(records):
    """Label-eligible like the #7 adapter's first checks: linked, usable, isolated,
    unquarantined advance/score/out/wound. Missing link columns count as satisfied."""
    ok = records.isolated.astype(bool) & ~records.quarantined.astype(bool)
    for c in ("linked", "usable"):
        if c in records:
            ok &= records[c].fillna(False).astype(bool)
    return ok & records.resolution.isin(LABELS)


def skip_changes(raw, normalized):
    """Records whose verdict changed between outcomes(normalize=False) and the default run.

    Both frames come from re-running the labelling (optionally link()ed). Returns counts by
    year, origin, isolated, raw/normalized resolution, reason and eligibility, for every record
    that was normalized or whose resolution, attempt, dest, reason or quarantine changed.
    `changed` separates verdict changes from normalized records that kept their verdict.
    """
    cols = ["resolution", "attempt", "dest", "reason", "quarantined", "eligible"]
    keys = KEYS + ["origin"]
    a = raw.assign(eligible=eligible(raw))
    b = normalized.assign(eligible=eligible(normalized))
    if "year" not in b:
        b["year"] = np.nan
    z = a[keys + cols].merge(
        b[keys + ["year", "isolated", "skips", "normalized"] + cols],
        on=keys, how="outer", suffixes=("_raw", ""), validate="1:1", indicator=True,
    )
    z["changed"] = z._merge.ne("both") | np.logical_or.reduce(
        [z[c + "_raw"].astype(str).ne(z[c].astype(str)) for c in cols]
    )
    z = z[z.changed | z.normalized.fillna(False).astype(bool)]
    by = ["year", "origin", "isolated", "normalized", "changed"]
    by += [c + s for c in ["resolution", "reason", "eligible"] for s in ("_raw", "")]
    return z.groupby(by, dropna=False).size().rename("n").reset_index()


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
    parser.add_argument(
        "--raw", action="store_true", help="disable trailing-skip normalization (before run)"
    )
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
    records = link(outcomes(plays, normalize=not args.raw), data)
    records.to_parquet(out.folder / "outcomes.parquet", index=False)
    tables = compare(records, examples(data, out))
    if not args.raw:
        tables["skip_changes"] = skip_changes(link(outcomes(plays, normalize=False), data), records)
    for name, frame in tables.items():
        out.write(name, frame)
    counts = records.groupby(["origin", "resolution"]).size().unstack(fill_value=0)
    mode = "raw (no normalization)" if args.raw else "trailing skips normalized"
    out.finish(
        f"# Runner outcomes by actor\n\nMode: {mode}. Normalized records: "
        f"{int(records.normalized.sum())}.\n\n"
        + counts.to_string()
        + "\n\nTraining labels only. Quarantined rows carry conflicting evidence.\n"
    )


if __name__ == "__main__":
    main()
