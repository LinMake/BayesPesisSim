"""Audit joint runner assignments for impossible movement before fitting.

A row is (s, item, src1, src2, src3). State s = 8 * outs + occupancy mask, item = 25 * runs + t
with t = 24 ending the half. Source codes per destination base: 0 empty, 1-3 pre-play base,
4 batter, -1 unresolved. Optional evidence per row: kunnari (verified batter kunnari runs, 0 or 1)
and technical (the appearance has a technical out). The checker is deliberately independent of
the extraction and fitting code so that it can catch errors in either.
"""
import json
import math
from argparse import ArgumentParser
from collections import Counter
import numpy as np
import pandas as pd

# Stable codes, in reporting order. IMPOSSIBLE codes prove the row cannot happen as recorded,
# even allowing the supplied evidence. EXCEPTIONS are legal only with evidence that is missing,
# contradicted or needs review. "unresolved" alone means some completion is legal.
REASONS = (
    "state_out_of_range",
    "item_out_of_range",
    "source_out_of_range",
    "evidence_out_of_range",
    "outs_decrease",
    "terminal_not_cleared",
    "destination_mismatch",
    "origin_empty",
    "duplicate_source",
    "backward_move",
    "passing",
    "excess_runs",
    "excess_outs",
    "no_legal_completion",
    "kunnari_inconsistent",
    "needs_evidence",
    "technical_review",
    "unresolved",
)
IMPOSSIBLE = frozenset(REASONS[:14])
EXCEPTIONS = frozenset(REASONS[14:17])
# Codes that depend on run and out accounting; broken down by evidence in the frame audit.
ACCOUNTING = ("excess_runs", "excess_outs") + REASONS[14:17]
COLUMNS = ["src1", "src2", "src3"]
OPTIONAL = ("kunnari", "technical", "evidence", "marker")
EVIDENCE = ("none", "kunnari", "unaligned", "contradicted")
# #1 reasons that are claims about run and out accounting, so checkable without sources.
COUNTED = (
    "runs_exceed_departures",
    "outs_exceed_departures",
    "kunnari_unverified",
    "kunnari_contradicted",
    "technical_out",
)
VERDICTS = (
    "accept",
    "feasible",
    "needs_evidence",
    "technical_review",
    "kunnari_inconsistent",
    "impossible",
)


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


def _flag(value):
    """Return value as bool when it is a boolean or 0/1, else None."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    value = _integer(value, 0, 1)
    return None if value is None else bool(value)


def _position(source):
    # The batter starts behind every original runner.
    return 0 if source == 4 else source


def _count(mask, outs, runs, t, sources, kunnari, technical):
    """Run and out accounting. Each run, added out and survivor needs its own participant;
    a verified kunnari batter both scores and survives on third, so it adds one."""
    found = set()
    participants = 1 + bin(mask).count("1")
    if t == 24:
        if kunnari:
            found.add("kunnari_inconsistent")
        if runs > participants:
            found.add("excess_runs")
        return found
    # Supplied evidence counts only where the row can carry it: run credited, batter on third.
    eligible = runs >= 1 and sources[2] in (4, -1)
    if kunnari and not eligible:
        found.add("kunnari_inconsistent")
    have, best = int(kunnari and eligible), int(eligible)
    used = bin(t % 8).count("1") + runs
    added = max(t // 8 - outs, 0)
    if used + added <= participants + have:
        return found
    if used > participants + best:
        found.add("excess_runs")
    elif used + added > participants + best:
        found.add("technical_review" if technical else "excess_outs")
        if technical and used > participants + have:
            found.add("needs_evidence")
    else:
        found.add("needs_evidence")
    return found


def _structure(mask, outs, runs, t, sources, kunnari=0, technical=False):
    found = _count(mask, outs, runs, t, sources, kunnari, technical)
    if t == 24:
        if any(sources):
            found.add("terminal_not_cleared")
        return found
    dest = t % 8
    if t // 8 < outs:
        found.add("outs_decrease")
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


def _ordered(found):
    return tuple(code for code in REASONS if code in found)


def validate_assignment(s, item, sources, kunnari=0, technical=False):
    """Return the sorted tuple of reason codes for one row; () means complete and legal.

    kunnari is the number (0 or 1) of verified batter kunnari runs; technical marks an
    appearance with a technical out. Neither waives any ordinary movement check.
    """
    state = _integer(s, 0, 23)
    joint = _integer(item, 0, 124)
    if len(sources) != 3:
        raise ValueError("Expected three destination sources")
    codes = [_integer(value, -1, 4) for value in sources]
    k, tech = _integer(kunnari, 0, 1), _flag(technical)
    found = set()
    if state is None:
        found.add("state_out_of_range")
    if joint is None:
        found.add("item_out_of_range")
    if None in codes:
        found.add("source_out_of_range")
    if k is None or tech is None:
        found.add("evidence_out_of_range")
    if found:
        return _ordered(found)
    row = (state % 8, state // 8, joint // 25, joint % 25)
    found = _structure(*row, codes, k, tech)
    if -1 in codes:
        found.add("unresolved")
        if not found & IMPOSSIBLE:
            gaps = [i for i, value in enumerate(codes) if value == -1]
            legal, review = False, set()
            for fill in np.ndindex(*(4,) * len(gaps)):
                trial = list(codes)
                for i, value in zip(gaps, fill):
                    trial[i] = value + 1
                result = _structure(*row, trial, k, tech)
                if not result:
                    legal = True
                    break
                if not result & IMPOSSIBLE:
                    review |= result
            # Exceptions are judged on completions: drop those of the partial row.
            found -= EXCEPTIONS
            if not legal:
                found |= review if review else {"no_legal_completion"}
    return _ordered(found)


def _missing(value):
    flag = pd.isna(value)
    return isinstance(flag, (bool, np.bool_)) and bool(flag)


def _column(frame, name, default):
    """Raw values of an optional column; default where the column or a value is missing."""
    if name not in frame:
        return [default] * len(frame)
    return [default if _missing(v) else v for v in frame[name].tolist()]


def evidence_labels(frame):
    """#1 evidence label per row: "missing" without an evidence column, "none" for a gap."""
    default = "none" if "evidence" in frame else "missing"
    values = [str(v) for v in _column(frame, "evidence", default)]
    return pd.Series(values, index=frame.index, dtype=object, name="evidence")


def row_reasons(frame, columns=COLUMNS):
    """Reason tuples aligned with frame.index. Columns are read raw, never cast first.

    Optional kunnari and technical columns are passed through; a missing column or missing
    value means no evidence (kunnari 0, technical False).
    """
    values = zip(
        frame["s"].tolist(),
        frame["item"].tolist(),
        _column(frame, "kunnari", 0),
        _column(frame, "technical", False),
        *(frame[c].tolist() for c in columns),
    )
    reasons = [
        validate_assignment(s, item, sources, kunnari, technical)
        for s, item, kunnari, technical, *sources in values
    ]
    return pd.Series(reasons, index=frame.index, dtype=object, name="reasons")


def _conflicts(frame):
    """Rows whose evidence columns disagree with each other, per the shared contract."""
    if "evidence" not in frame:
        return None
    label = evidence_labels(frame)
    bad = ~label.isin(EVIDENCE)
    if "kunnari" in frame:
        k = pd.Series(_column(frame, "kunnari", 0), index=frame.index)
        bad |= (k == 1) != (label == "kunnari")
    if "marker" in frame:
        m = pd.Series(_column(frame, "marker", False), index=frame.index).astype(bool)
        bad |= m == (label == "none")
    return int(bad.sum())


def audit(frame, columns=COLUMNS):
    """Summarise a training frame. Reason counts overlap; affected counts each row once.

    The result depends only on the multiset of rows, so sorting cannot change it.
    """
    reasons = row_reasons(frame, columns)
    counts = Counter(code for row in reasons for code in row)
    impossible = reasons.map(lambda row: bool(IMPOSSIBLE.intersection(row)))
    exception = reasons.map(lambda row: bool(EXCEPTIONS.intersection(row))) & ~impossible
    unresolved = reasons.map(lambda row: "unresolved" in row)
    label = evidence_labels(frame)
    summary = {
        "rows": int(len(frame)),
        "affected_rows": int(reasons.map(bool).sum()),
        "impossible_rows": int(impossible.sum()),
        "exception_rows": int(exception.sum()),
        "unresolved_only_rows": int((reasons.map(lambda row: row == ("unresolved",))).sum()),
        "reasons": {code: int(counts[code]) for code in REASONS},
        "evidence_columns": [c for c in OPTIONAL if c in frame],
        "evidence_conflicts": _conflicts(frame),
        "accounting_by_evidence": {
            code: dict(sorted(Counter(label[[code in r for r in reasons]]).items()))
            for code in ACCOUNTING
        },
    }
    if "valid" in frame:
        valid = frame["valid"].astype(bool)
        summary["valid_impossible_rows"] = int((valid & impossible).sum())
        summary["valid_exception_rows"] = int((valid & exception).sum())
        summary["valid_unresolved_rows"] = int((valid & unresolved).sum())
    return summary


def verdict(reasons):
    """One label per reason tuple, worst first: impossible, then exceptions, then success."""
    if IMPOSSIBLE.intersection(reasons):
        return "impossible"
    for code in ("kunnari_inconsistent", "technical_review", "needs_evidence"):
        if code in reasons:
            return code
    return "feasible" if reasons else "accept"


def unmask(frame, columns=COLUMNS):
    """Copy of frame where rows with every source -1 get 0 on bases the item leaves empty.

    #1 writes -1 to every source of an invalid row. Occupancy still follows from the item,
    so only the identities on occupied destination bases stay unresolved. Also returns the
    boolean Series of masked rows.
    """
    out = frame.copy()
    src = np.column_stack([pd.to_numeric(frame[c], errors="coerce").to_numpy() for c in columns])
    item = pd.to_numeric(frame["item"], errors="coerce").to_numpy()
    masked = (src == -1).all(1) & np.isfinite(item)
    t = np.where(masked, item, 0).astype(np.int64) % 25
    for base, column in enumerate(columns):
        empty = masked & ((t == 24) | ((t >> base) & 1 == 0))
        out.loc[empty, column] = 0
    return out, pd.Series(masked, index=frame.index)


def excluded_verdicts(frame, columns=COLUMNS):
    """Excluded rows (valid False) after unmask, with verdict and potential false exclusion.

    A potential false exclusion is an excluded row this checker accepts as recorded, or whose
    masked identities admit a legal completion under its own evidence while #1 excluded it
    for run or out accounting (a COUNTED reason, which depends only on s, item and evidence).
    """
    rows, masked = unmask(frame, columns)
    rows = rows[~frame["valid"].astype(bool)]
    verdicts = row_reasons(rows, columns).map(verdict)
    reason = rows["reason"].astype(str)
    false = (verdicts == "accept") | ((verdicts == "feasible") & reason.isin(COUNTED))
    return rows.assign(masked=masked[rows.index], verdict=verdicts, false_exclusion=false)


def prefilter(frame, columns=COLUMNS):
    """Audit every #1 row, excluded ones included, to look for false exclusions.

    Needs valid and reason besides the row columns. Accepted rows get the ordinary audit.
    Excluded rows are grouped by #1 reason, marker and evidence with one verdict each.
    """
    valid = frame["valid"].astype(bool)
    rows = excluded_verdicts(frame, columns)
    keys = [
        rows["reason"].astype(str).rename("reason"),
        pd.Series(
            [str(v) for v in _column(rows, "marker", "missing")], index=rows.index, name="marker"
        ),
        evidence_labels(rows),
    ]
    table = pd.crosstab(keys, rows["verdict"]).reindex(columns=list(VERDICTS), fill_value=0)
    table["rows"] = table.sum(1)
    table["potential_false_exclusions"] = rows["false_exclusion"].groupby(keys).sum()
    groups = [
        {k: (int(v) if isinstance(v, (np.integer, int)) else v) for k, v in r.items()}
        for r in table.rename_axis(columns=None).reset_index().to_dict("records")
    ]
    return {
        "rows": int(len(frame)),
        "accepted": int(valid.sum()),
        "excluded": int(len(rows)),
        "excluded_masked": int(rows["masked"].sum()),
        "accepted_audit": audit(frame[valid], columns),
        "excluded_verdicts": {v: int((rows["verdict"] == v).sum()) for v in VERDICTS},
        "potential_false_exclusions": int(rows["false_exclusion"].sum()),
        "excluded_groups": groups,
    }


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--accepted", action="store_true", help="Audit only rows with valid True")
    mode.add_argument(
        "--prefilter", action="store_true", help="Audit every row, excluded ones by #1 reason"
    )
    parser.add_argument("--sources", nargs=3, default=COLUMNS, help="Source columns to check")
    parser.add_argument("--examples", type=int, default=0, help="Print this many flagged rows")
    args = parser.parse_args()
    suffix = args.frame.rsplit(".", 1)[-1]
    read = {"csv": pd.read_csv, "json": pd.read_json}.get(suffix, pd.read_parquet)
    frame = read(args.frame)
    if args.prefilter:
        print(json.dumps(prefilter(frame, args.sources), indent=2))
        rows = excluded_verdicts(frame, args.sources)
        flagged = rows[rows["false_exclusion"]]
    else:
        if args.accepted:
            frame = frame[frame["valid"].astype(bool)]
        print(json.dumps(audit(frame, args.sources), indent=2))
        reasons = row_reasons(frame, args.sources)
        flagged = frame.assign(reasons=reasons)[reasons.map(bool)]
    if args.examples:
        print(flagged.head(args.examples).to_string())


if __name__ == "__main__":
    main()
