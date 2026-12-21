"""Runner sources per regulation appearance from replay base snapshots. Audit, never repair."""
import numpy as np
import pandas as pd
from .turns import HALF

KEYS = HALF + ["appearance"]
BEFORE = ["first_before", "second_before", "third_before"]
AFTER = ["first_after", "second_after", "third_after"]
PLAYS = KEYS + ["sequence", "batter"] + BEFORE + AFTER + ["runs_added", "actions", "actors"]
OPTIONAL = ["outs_before", "outs_after"]
# Read for batter_conflict diagnostics when a partition has them.
INDICATORS = ["announced", "kind", "slot", "issues", "offense"]
# Replay action names: a regulation kunnari, and the markers hitter.actors drops before alignment.
KUNNARI = "löi kunnarin!"
UNALIGNED = ("laiton", "skip", "technical", "")
EVIDENCE = ["none", "kunnari", "unaligned", "contradicted"]
# Same exclusions as hitter.evidence.
EXCLUDED = [76284, 76412]
# First failing check wins. Earlier entries describe the evidence, later ones the label.
REASONS = [
    "duplicate_appearance",
    "unlinked",
    "duplicate_sequence",
    "broken_chain",
    "batter_conflict",
    "duplicate_id",
    "missing_actors",
    "conflicting_actors",
    "mask_mismatch",
    "outs_mismatch",
    "runs_mismatch",
    "destination_mismatch",
    "censored",
    "unknown_runner",
    "backward",
    "passing",
    "kunnari_contradicted",
    "kunnari_unverified",
    "runs_exceed_departures",
    "technical_out",
    "outs_exceed_departures",
]
COLUMNS = KEYS + ["year", "s", "t", "runs", "item", "src1", "src2", "src3", "valid", "reason"]
AUDIT = ["kunnari", "marker", "technical", "evidence"]


def ids(frame, cols):
    """Player IDs as int64 with -1 for an empty base or missing value."""
    return frame[cols].astype("float64").fillna(-1).to_numpy().astype(np.int64)


def regulation(frame):
    return frame[(frame.period < 2) & ~frame.game_id.isin(EXCLUDED)]


def actor_flags(p, before, batter, after):
    """Missing actors on a snapshot change, and actors that were not participants."""
    changed = (before != after).any(1)
    missing = np.zeros(len(p), bool)
    conflict = np.zeros(len(p), bool)
    for i, (text, b, h) in enumerate(zip(p.actors.to_numpy(), before, batter)):
        names = [] if pd.isna(text) else [x for x in str(text).split(",") if x.strip()]
        if not names:
            missing[i] = changed[i]
        elif not all(x.strip().isdigit() for x in names):
            conflict[i] = True
        else:
            conflict[i] = not {int(x) for x in names} <= set(b.tolist()) | {int(h)}
    return missing, conflict


def sources(before, batter, after):
    """Source code per destination base: 0 empty, 1-3 base, 4 batter, -1 unknown."""
    src = np.full(after.shape, -1, np.int64)
    src[after < 0] = 0
    for j in range(3):
        src[(after >= 0) & (after == before[:, [j]]) & (src == -1)] = j + 1
    src[(after >= 0) & (after == batter[:, None]) & (src == -1)] = 4
    return src


def markers(p):
    """Aligned actor per kunnari marker in the plays, -1 where actions and actors do not align.

    Alignment follows hitter.actors: drop UNALIGNED names, then pair names and actor ids in order.
    """
    hit = p.actions.fillna("").astype(str).str.contains(KUNNARI, regex=False).to_numpy()
    out = []
    for i, text, people in zip(np.flatnonzero(hit), p.actions[hit], p.actors[hit]):
        names = [x for x in str(text).split("|") if x not in UNALIGNED]
        ids = [] if pd.isna(people) else str(people).split(",")
        aligned = len(names) == len(ids) and all(x.isdigit() for x in ids)
        pairs = zip(names, ids if aligned else ["-1"] * len(names))
        out += [(i, int(x)) for n, x in pairs if n == KUNNARI]
    i, actor = np.array(out, np.int64).reshape(-1, 2).T
    m = p.iloc[i][KEYS].assign(actor=actor)
    return m.assign(known=m.actor.where(m.actor >= 0)).groupby(KEYS).agg(
        marks=("actor", "size"),
        unaligned=("actor", lambda x: (x < 0).any()),
        lo=("known", "min"),
        hi=("known", "max"),
    )


def evidence(z, who, src, terminal):
    """Kunnari count and evidence label per row. Only a batter-aligned marker can verify."""
    marks = z.marks.fillna(0).to_numpy() > 0
    lo, hi = z.lo.to_numpy(), z.hi.to_numpy()
    other = (~np.isnan(lo) & (lo != who)) | (~np.isnan(hi) & (hi != who))
    unaligned = z.unaligned.fillna(False).to_numpy(bool) | (who < 0)
    # One appearance holds at most one batter kunnari, kept on third with a run credited.
    contradicted = other | (z.marks.fillna(0).to_numpy() > 1) | (src[:, 2] != 4)
    contradicted |= (z.runs.to_numpy() < 1) | terminal
    label = np.select(
        [~marks, contradicted, unaligned], ["none", "contradicted", "unaligned"], "kunnari"
    )
    return (label == "kunnari").astype(np.int8), marks, label


def duplicated(a):
    s = np.sort(a, 1)
    return ((s[:, 1:] == s[:, :-1]) & (s[:, 1:] >= 0)).any(1)


def build_rows(states, plays, credit=True, ignore=()):
    """One row per regulation state row. Invalid rows keep their reason and carry no label.

    states needs HALF, appearance, year, s, t and runs; usable and batter are used when present.
    plays needs PLAYS; outs_before and outs_after are checked when present. credit=False
    reproduces the round-1 accounting without the kunnari credit or evidence reasons. Checks
    named in ignore are skipped (diagnostics only).
    """
    a = regulation(states).sort_values(KEYS).reset_index(drop=True)
    p = regulation(plays)
    p = p[p.game_id.isin(a.game_id)].sort_values(KEYS + ["sequence"]).reset_index(drop=True)
    p["dup"] = p.duplicated(["game_id", "sequence"], keep=False)
    before, after = ids(p, BEFORE), ids(p, AFTER)
    batter = ids(p, ["batter"])[:, 0]
    p["missing"], p["conflict"] = actor_flags(p, before, batter, after)
    same = p[KEYS].eq(p[KEYS].shift(-1)).all(1).to_numpy()
    nxt = np.roll(before, -1, 0)
    p["broken"] = same & (after != nxt).any(1)
    p["technical"] = p.actions.fillna("").astype(str).str.split("|").map(lambda x: "technical" in x)
    g = p.groupby(KEYS, sort=False)
    agg = g.agg(
        plays=("sequence", "size"),
        dup=("dup", "any"),
        broken=("broken", "any"),
        missing=("missing", "any"),
        conflict=("conflict", "any"),
        raw_runs=("runs_added", "sum"),
        batters=("batter", "nunique"),
        bat=("batter", "first"),
        technical=("technical", "any"),
    )
    first = p.drop_duplicates(KEYS, keep="first").set_index(KEYS)
    last = p.drop_duplicates(KEYS, keep="last").set_index(KEYS)
    head = first[BEFORE + [c for c in ["outs_before"] if c in p]].add_prefix("h_")
    tail = last[AFTER + [c for c in ["outs_after"] if c in p]].add_prefix("e_")
    z = a.join(agg, on=KEYS).join(head, on=KEYS).join(tail, on=KEYS).join(markers(p), on=KEYS)
    linked = z.plays.notna().to_numpy()
    b = ids(z, ["h_" + c for c in BEFORE])
    e = ids(z, ["e_" + c for c in AFTER])
    h = z.bat.fillna(-1).to_numpy().astype(np.int64)
    s, t = z.s.to_numpy().astype(int), z.t.to_numpy().astype(int)
    terminal = t == 24
    src = sources(b, h, e)
    src[terminal] = 0
    occupied = (b >= 0) @ (1 << np.arange(3))
    landed = (e >= 0) @ (1 << np.arange(3))
    rank = np.where(src == 4, 0, src)
    alive = src > 0
    passing = np.zeros(len(z), bool)
    for d in range(3):
        for f in range(d + 1, 3):
            passing |= alive[:, d] & alive[:, f] & (rank[:, d] >= rank[:, f])
    departed = (b >= 0).sum(1) + 1 - alive.sum(1)
    none = np.zeros(len(z), bool)
    who = z.batter.fillna(z.bat) if "batter" in z else z.bat
    who = who.fillna(-1).to_numpy().astype(np.int64)
    kunnari, marker, label = evidence(z, who, src, terminal)
    technical = z.technical.fillna(False).to_numpy(bool)
    if not credit:
        kunnari = np.zeros_like(kunnari)
    runs, added = z.runs.to_numpy(), t // 8 - s // 8

    def excess(k):
        # Runs and added outs each need a departed participant, except the verified kunnari
        # batter who scores and stays on third. Wounds leave without an out: upper bound only.
        return ~terminal & (runs + added - k > departed)

    def flag(col):
        return z[col].fillna(False).to_numpy(bool)

    def differs(col, expected):
        return (z[col] != expected).to_numpy() if col in z else none

    checks = {
        "duplicate_appearance": z.duplicated(KEYS, keep=False).to_numpy(),
        "unlinked": ~linked,
        "duplicate_sequence": flag("dup"),
        "broken_chain": flag("broken"),
        "batter_conflict": (z.batters.fillna(0) > 1).to_numpy()
        | (differs("batter", z.bat) & z.get("batter", z.bat).notna().to_numpy()),
        "duplicate_id": duplicated(np.column_stack([b, h])) | (~terminal & duplicated(e)),
        "missing_actors": flag("missing"),
        "conflicting_actors": flag("conflict"),
        "mask_mismatch": occupied != s % 8,
        "outs_mismatch": differs("h_outs_before", s // 8)
        | ~terminal & differs("e_outs_after", t // 8),
        "runs_mismatch": (z.raw_runs != z.runs).to_numpy(),
        "destination_mismatch": ~terminal & (landed != t % 8),
        "censored": ~z.usable.astype(bool).to_numpy() if "usable" in z else none,
        "unknown_runner": ~terminal & (src < 0).any(1),
        "backward": ~terminal & ((src >= 1) & (src <= 3) & (src > np.arange(1, 4))).any(1),
        "passing": ~terminal & passing,
        "kunnari_contradicted": credit & (label == "contradicted") & excess(kunnari),
        "kunnari_unverified": credit & (label == "unaligned") & excess(0) & ~excess(1),
        "runs_exceed_departures": ~terminal & (runs - kunnari > departed),
        "technical_out": credit & technical & excess(kunnari),
        "outs_exceed_departures": excess(kunnari),
    }
    reason = np.full(len(z), "ok", object)
    for name in reversed([r for r in REASONS if r not in ignore]):
        reason[checks[name] & (linked | (name in REASONS[:2]))] = name
    valid = reason == "ok"
    src[~valid] = -1
    z["item"] = 25 * z.runs.astype(int) + t
    z[["src1", "src2", "src3"]] = src
    z["valid"] = valid
    z["reason"] = reason
    z["kunnari"], z["marker"], z["technical"], z["evidence"] = kunnari, marker, technical, label
    z["plays"] = z.plays.fillna(0).astype(int)
    # Absent pre-play participants are not confirmed outs or scores; they include wounds.
    z["absent"] = pd.Series(departed).where(linked & ~terminal).astype("Int64")
    z[["year", "game_id"]] = z[["year", "game_id"]].astype(int)
    return z[COLUMNS + AUDIT + ["plays", "absent"]].reset_index(drop=True)


def reasons(rows):
    return rows.groupby(["year", "reason"]).size().rename("n").reset_index()


def compare(before, after):
    """Accepted and excluded counts by year, reason and marker for two exports of the same rows."""
    keys = ["year", "marker", "reason"]
    c = pd.concat(
        [before.groupby(keys).size().rename("before"), after.groupby(keys).size().rename("after")],
        axis=1,
    )
    c = c.fillna(0).astype(int).reset_index()
    c.insert(2, "status", np.where(c.reason == "ok", "accepted", "excluded"))
    c["change"] = c.after - c.before
    return c.sort_values(["year", "marker", "status", "reason"]).reset_index(drop=True)


def transitions(before, after):
    """Rows per (reason before, reason after, marker, evidence); the frames must align by row."""
    z = pd.DataFrame(
        dict(
            before=before.reason.to_numpy(),
            after=after.reason.to_numpy(),
            marker=after.marker.to_numpy(),
            evidence=after.evidence.to_numpy(),
        )
    )
    return z.groupby(list(z)).size().rename("n").reset_index()


def coverage(rows):
    """Occupied destination bases in non-terminal rows and how many carry a resolved source."""
    t = (rows["item"] % 25).to_numpy()
    out = []
    for base in range(1, 4):
        z = rows[(t < 24) & ((t >> (base - 1)) & 1).astype(bool)]
        src = z[f"src{base}"]
        out.append(
            pd.DataFrame(
                dict(
                    year=z.year,
                    base=base,
                    occupied=1,
                    valid=z.valid,
                    batter=src.eq(4),
                    runner=src.between(1, 3),
                )
            )
            .groupby(["year", "base"])
            .sum()
            .reset_index()
        )
    c = pd.concat(out, ignore_index=True).sort_values(["year", "base"])
    c["share"] = c.valid / c.occupied
    return c


def main():
    import pyarrow.parquet as pq
    from bayespesissim.config import MODEL, REPLAY
    from .common import Snapshot
    from .batter_conflicts import batter_conflicts, overlap, summary

    out = Snapshot("RunnerMovements")
    states = pd.read_parquet(out.source(MODEL / "states.parquet"))
    files = []
    for f in sorted((REPLAY / "plays").glob("*.parquet")):
        if f.name[:4] in set(map(str, range(2021, 2027))):
            names = set(pq.read_schema(f).names)
            cols = PLAYS + [c for c in OPTIONAL + INDICATORS if c in names]
            files.append(pd.read_parquet(out.source(f), columns=cols))
    plays = pd.concat(files, ignore_index=True)
    path = REPLAY / "changes.csv"
    changes = pd.read_csv(out.source(path)) if path.is_file() else None
    rows = build_rows(states, plays)
    old = build_rows(states, plays, credit=False)
    r, c, cmp = reasons(rows), coverage(rows), compare(old, rows)
    diag = batter_conflicts(rows, states, plays, changes)
    out.write("rows", rows)
    out.write("reasons", r)
    out.write("coverage", c)
    out.write("comparison", cmp)
    out.write("transitions", transitions(old, rows))
    out.write("batter_conflicts", diag)
    out.write("batter_conflict_summary", summary(diag))
    out.write("batter_conflict_overlap", overlap(diag))
    m = rows[rows.marker]
    pivot = cmp.groupby(["marker", "status"])[["before", "after"]].sum().to_string()
    out.finish(
        f"""# Runner movement rows

Regulation state rows: {len(rows)}. Valid: {rows.valid.sum()} ({rows.valid.mean():.2%}).
Without the kunnari credit (round 1): {old.valid.sum()} valid.

{r.groupby('reason').n.sum().sort_values(ascending=False).to_string()}

## Kunnari evidence

Appearances with a marker: {len(m)}. Accepted: {m.valid.sum()}. Verified kunnari: {m.kunnari.sum()}.

{m.groupby(['evidence', 'reason']).size().to_string()}

Accepted and excluded rows before and after, by marker:

{pivot}

See comparison.csv (year, marker, status, reason) and transitions.csv.

## batter_conflict

Rows: {len(diag)}. First replay batter equals the state batter: {diag.first_agrees.sum()}.

{diag.groupby(['replay_batters', 'category']).size().to_string()}

See batter_conflicts.csv, batter_conflict_summary.csv and batter_conflict_overlap.csv. Categories
name the indicator shared by every changed play, not a proven cause. These rows stay invalid.
Substitution flags need REPLAY/changes.csv ({'read' if changes is not None else 'absent'}).

See coverage.csv for resolved sources by year and destination base. Absent runners are not
classified as outs or scores.
"""
    )


if __name__ == "__main__":
    main()
