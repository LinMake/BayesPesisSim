"""Runner sources per regulation appearance from replay base snapshots. Audit, never repair."""
import numpy as np
import pandas as pd
from .turns import HALF

KEYS = HALF + ["appearance"]
BEFORE = ["first_before", "second_before", "third_before"]
AFTER = ["first_after", "second_after", "third_after"]
PLAYS = KEYS + ["sequence", "batter"] + BEFORE + AFTER + ["runs_added", "actors"]
OPTIONAL = ["outs_before", "outs_after"]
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
    "runs_exceed_departures",
    "outs_exceed_departures",
]
COLUMNS = KEYS + ["year", "s", "t", "runs", "item", "src1", "src2", "src3", "valid", "reason"]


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


def duplicated(a):
    s = np.sort(a, 1)
    return ((s[:, 1:] == s[:, :-1]) & (s[:, 1:] >= 0)).any(1)


def build_rows(states, plays):
    """One row per regulation state row. Invalid rows keep their reason and carry no label.

    states needs HALF, appearance, year, s, t and runs; usable and batter are used when present.
    plays needs PLAYS; outs_before and outs_after are checked when present.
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
    )
    first = p.drop_duplicates(KEYS, keep="first").set_index(KEYS)
    last = p.drop_duplicates(KEYS, keep="last").set_index(KEYS)
    head = first[BEFORE + [c for c in ["outs_before"] if c in p]].add_prefix("h_")
    tail = last[AFTER + [c for c in ["outs_after"] if c in p]].add_prefix("e_")
    z = a.join(agg, on=KEYS).join(head, on=KEYS).join(tail, on=KEYS)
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
        "runs_exceed_departures": ~terminal & (z.runs.to_numpy() > departed),
        # Each run or added out needs its own departed participant. Wounds can leave
        # without an out, so this is an upper bound only.
        "outs_exceed_departures": ~terminal & (z.runs.to_numpy() + t // 8 - s // 8 > departed),
    }
    reason = np.full(len(z), "ok", object)
    for name in reversed(REASONS):
        reason[checks[name] & (linked | (name in REASONS[:2]))] = name
    valid = reason == "ok"
    src[~valid] = -1
    z["item"] = 25 * z.runs.astype(int) + t
    z[["src1", "src2", "src3"]] = src
    z["valid"] = valid
    z["reason"] = reason
    z["plays"] = z.plays.fillna(0).astype(int)
    # Absent pre-play participants are not confirmed outs or scores; they include wounds.
    z["absent"] = pd.Series(departed).where(linked & ~terminal).astype("Int64")
    z[["year", "game_id"]] = z[["year", "game_id"]].astype(int)
    return z[COLUMNS + ["plays", "absent"]].reset_index(drop=True)


def reasons(rows):
    return rows.groupby(["year", "reason"]).size().rename("n").reset_index()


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

    out = Snapshot("RunnerMovements")
    states = pd.read_parquet(out.source(MODEL / "states.parquet"))
    files = []
    for f in sorted((REPLAY / "plays").glob("*.parquet")):
        if f.name[:4] in set(map(str, range(2021, 2027))):
            names = set(pq.read_schema(f).names)
            cols = PLAYS + [c for c in OPTIONAL if c in names]
            files.append(pd.read_parquet(out.source(f), columns=cols))
    rows = build_rows(states, pd.concat(files, ignore_index=True))
    r, c = reasons(rows), coverage(rows)
    out.write("rows", rows)
    out.write("reasons", r)
    out.write("coverage", c)
    out.finish(
        f"""# Runner movement rows

Regulation state rows: {len(rows)}. Valid: {rows.valid.sum()} ({rows.valid.mean():.2%}).

{r.groupby('reason').n.sum().sort_values(ascending=False).to_string()}

See coverage.csv for resolved sources by year and destination base. Absent runners are not
classified as outs or scores.
"""
    )


if __name__ == "__main__":
    main()
