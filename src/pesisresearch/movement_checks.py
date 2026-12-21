"""Audit joint runner assignments for impossible movement before fitting.

A row is (s, item, src1, src2, src3). State s = 8 * outs + occupancy mask, item = 25 * runs + t
with t = 24 ending the half. Source codes per destination base: 0 empty, 1-3 pre-play base,
4 batter, -1 unresolved. The checker is deliberately independent of the extraction and fitting
code so that it can catch errors in either.
"""
import json
import math
from argparse import ArgumentParser
from collections import Counter
import numpy as np
import pandas as pd

# Stable codes, in reporting order. Every code except "unresolved" marks an impossible row.
REASONS = (
    "state_out_of_range",
    "item_out_of_range",
    "source_out_of_range",
    "outs_decrease",
    "terminal_not_cleared",
    "destination_mismatch",
    "origin_empty",
    "duplicate_source",
    "backward_move",
    "passing",
    "too_many_participants",
    "no_legal_completion",
    "unresolved",
)
IMPOSSIBLE = frozenset(REASONS[:-1])
COLUMNS = ["src1", "src2", "src3"]


def _integer(value, low, high):
    """Return value as int when it is an integral number in [low, high], else None."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        return None
    if isinstance(value, (float, np.floating)) and not (
        math.isfinite(value) and float(value).is_integer()
    ):
        return None
    value = int(value)
    return value if low <= value <= high else None


def _position(source):
    # The batter starts behind every original runner.
    return 0 if source == 4 else source


def _structure(mask, outs, runs, t, sources):
    found = set()
    participants = 1 + bin(mask).count("1")
    if t == 24:
        if any(sources):
            found.add("terminal_not_cleared")
        if runs > participants:
            found.add("too_many_participants")
        return found
    dest = t % 8
    if t // 8 < outs:
        found.add("outs_decrease")
    if runs + bin(dest).count("1") > participants:
        found.add("too_many_participants")
    placed = []
    for base, source in enumerate(sources, 1):
        occupied = bool(dest >> (base - 1) & 1)
        if occupied != (source != 0):
            found.add("destination_mismatch")
        if source in (1, 2, 3):
            if not mask >> (source - 1) & 1:
                found.add("origin_empty")
            if source > base:
                found.add("backward_move")
        if source > 0:
            placed.append((base, source))
    resolved = [source for _, source in placed]
    if len(set(resolved)) < len(resolved):
        found.add("duplicate_source")
    for i, (base, source) in enumerate(placed):
        for other, later in placed[i + 1 :]:
            # A surviving runner may not end up behind one who started behind it.
            if _position(source) > _position(later):
                found.add("passing")
    return found


def validate_assignment(s, item, sources):
    """Return the sorted tuple of reason codes for one row; () means complete and legal."""
    state = _integer(s, 0, 23)
    joint = _integer(item, 0, 124)
    if len(sources) != 3:
        raise ValueError("Expected three destination sources")
    codes = [_integer(value, -1, 4) for value in sources]
    found = set()
    if state is None:
        found.add("state_out_of_range")
    if joint is None:
        found.add("item_out_of_range")
    if None in codes:
        found.add("source_out_of_range")
    if found:
        return tuple(code for code in REASONS if code in found)
    mask, outs, runs, t = state % 8, state // 8, joint // 25, joint % 25
    found = _structure(mask, outs, runs, t, codes)
    if -1 in codes:
        found.add("unresolved")
        if not found & IMPOSSIBLE:
            gaps = [i for i, value in enumerate(codes) if value == -1]
            legal = False
            for fill in np.ndindex(*(4,) * len(gaps)):
                trial = list(codes)
                for i, value in zip(gaps, fill):
                    trial[i] = value + 1
                if not _structure(mask, outs, runs, t, trial):
                    legal = True
                    break
            if not legal:
                found.add("no_legal_completion")
    return tuple(code for code in REASONS if code in found)


def row_reasons(frame):
    """Reason tuples aligned with frame.index. Columns are read raw, never cast first."""
    values = zip(frame["s"].tolist(), frame["item"].tolist(), *(frame[c].tolist() for c in COLUMNS))
    reasons = [validate_assignment(s, item, sources) for s, item, *sources in values]
    return pd.Series(reasons, index=frame.index, dtype=object, name="reasons")


def audit(frame):
    """Summarise a training frame. Reason counts overlap; affected counts each row once.

    The result depends only on the multiset of rows, so sorting cannot change it.
    """
    reasons = row_reasons(frame)
    counts = Counter(code for row in reasons for code in row)
    impossible = reasons.map(lambda row: bool(IMPOSSIBLE.intersection(row)))
    unresolved = reasons.map(lambda row: "unresolved" in row)
    summary = {
        "rows": int(len(frame)),
        "affected_rows": int(reasons.map(bool).sum()),
        "impossible_rows": int(impossible.sum()),
        "unresolved_only_rows": int((unresolved & ~impossible).sum()),
        "reasons": {code: int(counts[code]) for code in REASONS},
    }
    if "valid" in frame:
        valid = frame["valid"].astype(bool)
        summary["valid_impossible_rows"] = int((valid & impossible).sum())
        summary["valid_unresolved_rows"] = int((valid & unresolved).sum())
    return summary


def pack_sources(frame):
    """Return the (N, 3) int8 source matrix after checking every value is a legal code."""
    bad = [
        i
        for i, row in enumerate(zip(*(frame[c].tolist() for c in COLUMNS)))
        if any(_integer(value, -1, 4) is None for value in row)
    ]
    if bad:
        raise ValueError(f"Source codes outside -1..4 in {len(bad)} rows, first position {bad[0]}")
    return np.array(frame[COLUMNS].to_numpy(), dtype=np.int64).astype(np.int8)


def main():
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("frame", help="Training frame as .parquet, .csv or .json")
    parser.add_argument("--examples", type=int, default=0, help="Print this many affected rows")
    args = parser.parse_args()
    suffix = args.frame.rsplit(".", 1)[-1]
    read = {"csv": pd.read_csv, "json": pd.read_json}.get(suffix, pd.read_parquet)
    frame = read(args.frame)
    print(json.dumps(audit(frame), indent=2))
    if args.examples:
        reasons = row_reasons(frame)
        flagged = frame.assign(reasons=reasons)[reasons.map(bool)]
        print(flagged.head(args.examples).to_string())


if __name__ == "__main__":
    main()
