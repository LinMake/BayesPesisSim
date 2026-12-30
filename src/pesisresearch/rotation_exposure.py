"""Trace where batting rotations lose opportunities.

Diagnostic only. ``trace`` reconstructs the order clock of ``order_clock.replay``
for observed and simulated appearance rows. ``summarize`` turns the trace into
depth exposure, exact flows and exclusions. ``compare`` attributes differences in
reached depth to omitted halves, earlier endings, jumps and pair resets on matched
fixtures. Nothing here fits a model or reads files.

Depth is ``left``: eligible batters including the current one, after charging
skips and before the outcome, counting unused jokers (1-12).
"""
import numpy as np
import pandas as pd

HALF = ["game_id", "period", "inning", "turn"]
KEY = ["source", "draw"] + HALF + ["appearance"]
REQUIRED = KEY + ["year", "slot", "runs", "made", "outs", "s", "end"]
DEPTHS = np.arange(1, 13)
START = 13
# Exit precedence of a row. Earlier labels win when several apply.
PRECEDENCE = ["third_out", "winning_turn", "exhaustion", "unresolved", "quarantined"]
MOVES = ["step", "jump", "reset"]
CONTRADICTIONS = ["after_third", "after_exhaustion", "outs", "overrun",
                  "repeat_joker", "skip_conflict"]
COMPONENTS = ["started", "reset_up", "reset_land"] + PRECEDENCE + ["jump"]
HALF_STRATA = ("year", "period", "inning", "turn")
_BOUNDS = dict(period=(0, 1), inning=(0, 3), turn=(0, 1), slot=(1, 12), outs=(0, 2),
               s=(0, 23), runs=(0, 4), made=(0, 3), draw=(0, None), appearance=(1, None),
               game_id=(1, None))


def _integers(d, col):
    v = pd.to_numeric(d[col], errors="coerce")
    if v.isna().any() or not np.array_equal(v, np.round(v)):
        raise ValueError(f"{col} must be integral and present")
    low, high = _BOUNDS.get(col, (None, None))
    if (low is not None and (v < low).any()) or (high is not None and (v > high).any()):
        raise ValueError(f"{col} out of range")
    return v.astype(np.int64)


def _validate(rows):
    missing = [c for c in REQUIRED if c not in rows.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}")
    d = pd.DataFrame({c: rows[c].to_numpy() for c in REQUIRED})
    if d.source.isna().any():
        raise ValueError("source must be present")
    d["source"] = d.source.astype(str)
    for c in REQUIRED:
        if c not in ("source", "end"):
            d[c] = _integers(d, c).to_numpy()
    if not d.s.floordiv(8).eq(d.outs).all():
        raise ValueError("s must equal 8*outs + mask")
    if d.draw[d.source.eq("observed")].ne(0).any():
        raise ValueError("observed rows use draw 0")
    d["end"] = d.end.where(d.end.notna(), "").astype(str)
    if "skip" in rows.columns:
        # Nullable (Int64/Float64/object) markers: pd.NA and None mean not observed.
        skip = pd.to_numeric(pd.Series(rows["skip"].to_numpy(), dtype=object), errors="coerce")
        skip = skip.astype("Float64").to_numpy(dtype=float, na_value=np.nan)
        given = ~np.isnan(skip)
        if rows["skip"].notna().to_numpy().sum() != given.sum():
            raise ValueError("skip must be numeric or missing")
        if ((skip[given] != np.round(skip[given])) | (skip[given] < 0) | (skip[given] > 8)).any():
            raise ValueError("skip must be an integer distance 0-8")
        d["skip"] = skip
    else:
        d["skip"] = np.nan
    d["_row"] = np.arange(len(d))
    d = d.sort_values(KEY, kind="mergesort").reset_index(drop=True)
    if d.duplicated(KEY).any():
        raise ValueError("Duplicate appearance key")
    halves = d.groupby(["source", "draw"] + HALF, sort=False)
    if not d.appearance.eq(halves.cumcount() + 1).all():
        raise ValueError("Appearances must be contiguous from 1 within each half")
    if halves.year.nunique().gt(1).any():
        raise ValueError("year must be constant within a half")
    return d


def _half(x, out):
    """Replay one half in appearance order. Pre-turn fields never read later rows."""
    n = len(x["slot"])
    cursor, regular, used, prior = -1, 9, 0, 0
    previous = None  # (third, exhausted, outs after)
    quarantined = False
    for k in range(n):
        slot, runs, made, outs, s = (int(x[c][k]) for c in ("slot", "runs", "made", "outs", "s"))
        marker = x["skip"][k]
        final = k == n - 1
        reason = ""
        if previous is not None:
            if previous[0]:
                reason = "after_third"
            elif previous[1]:
                reason = "after_exhaustion"
            elif outs != previous[2]:
                reason = "outs"
        cursor_before, used_before = cursor, used
        unused = 3 - bin(used).count("1")
        gap, skipped, unknown = 0, (), False
        if slot <= 9:
            i = slot - 1
            if cursor < 0:
                unknown = True
            else:
                gap = (i - cursor) % 9
                skipped = tuple((cursor + j) % 9 + 1 for j in range(gap))
            positions = regular - gap
            if positions < 1:
                reason = reason or "overrun"
            cursor = (i + 1) % 9
            regular = positions - 1
        else:
            bit = 1 << (slot - 10)
            if used & bit:
                reason = reason or "repeat_joker"
            used |= bit
            positions = regular
        has_marker = not np.isnan(marker)
        if unknown:
            status = "unknown_offset"
        elif has_marker and int(marker) != gap:
            status = "conflict"
            reason = reason or "skip_conflict"
        elif gap and has_marker:
            status = "confirmed"
        elif gap:
            status = "inferred"
        else:
            status = "none"
        left = positions + unused
        pairs = (prior + runs) // 2 - prior // 2
        before_reset = regular + 3 - bin(used).count("1")
        if pairs:
            regular = 9
        capacity = regular + 3 - bin(used).count("1")
        third = outs + made >= 3
        winning = final and x["end"][k] == "winning_turn"
        exhausted = capacity == 0
        unresolved = final and not (third or winning or exhausted)
        note = ""
        if final and x["end"][k] in ("three_outs", "too_many_outs") and not third:
            note = "code_without_third"
        elif final and x["end"][k] == "rotation_candidate" and not exhausted:
            note = "candidate_not_exhausted"
        quarantined = quarantined or bool(reason)
        out.append((cursor_before, positions, used_before, unused, prior, gap, skipped, status,
                    unknown, bool(gap and s % 8), left, int(positions == 0), pairs, bool(pairs),
                    capacity, bool(pairs and before_reset == 0), third, winning, exhausted,
                    unresolved, not final, reason, quarantined, note))
        prior += runs
        previous = (third, exhausted, outs + made)


TRACE = ["cursor", "regular", "used", "unused", "prior", "gap", "skipped", "skip_status",
         "offset_unknown", "occupied_gap", "left", "joker_only", "pairs", "reset", "capacity",
         "pair_extension", "third_out", "winning_turn", "exhaustion", "unresolved", "continued",
         "contradiction", "quarantined", "end_note"]


def trace(rows):
    """Reconstruct the pre-turn order clock for every appearance.

    rows has one row per (source, draw, game_id, period, inning, turn, appearance) with
    year, slot, runs, made, outs, s and end, plus an optional explicitly observed skip
    distance ``skip`` (missing when not observed). Only the final row's end is read.

    Pre-turn fields: cursor (regular cursor 0-8, -1 before the first regular), regular
    (regular positions left including the current regular, after skips), used (joker
    mask), unused, prior (runs before this appearance), gap and skipped (inferred
    skipped positions), left. capacity is eligible batters after the play and any
    pair reset. Outcome flags overlap; ending applies PRECEDENCE, or reports a move
    (continue) or a quarantined successor. The first contradiction and the rest of
    its half are quarantined. Returns a new frame in the input row order.
    """
    d = _validate(rows)
    out = []
    cols = ["slot", "runs", "made", "outs", "s", "skip", "end"]
    arrays = {c: d[c].to_numpy() for c in cols}
    bounds = d.groupby(["source", "draw"] + HALF, sort=False).size().cumsum().to_numpy()
    start = 0
    for stop in bounds:
        _half({c: a[start:stop] for c, a in arrays.items()}, out)
        start = stop
    t = pd.concat([d, pd.DataFrame(out, columns=TRACE)], axis=1)
    same = t[["source", "draw"] + HALF].eq(t[["source", "draw"] + HALF].shift(-1)).all(axis=1)
    nxt_q = t.quarantined.shift(-1, fill_value=False).astype(bool) & same
    t["next_left"] = np.where(same & ~nxt_q, t.left.shift(-1).fillna(0), 0).astype(np.int64)
    ending = np.select([t.third_out, t.winning_turn, t.exhaustion, t.unresolved, nxt_q],
                       PRECEDENCE, "continue")
    t["ending"] = ending
    t = t.sort_values("_row").drop(columns="_row").reset_index(drop=True)
    return t


def _flows(t, by=("year", "inning")):
    """Transitions between depths within half-level strata, START=13 for half starts."""
    group = ["source"] + list(by)
    halves = t.drop_duplicates(["source", "draw"] + HALF)
    usable = t[~t.quarantined]
    entered = usable.drop_duplicates(["source", "draw"] + HALF)
    starts = halves.assign(from_depth=START, to_depth=0, kind="quarantined")
    lost = ~halves.set_index(["source", "draw"] + HALF).index.isin(
        entered.set_index(["source", "draw"] + HALF).index)
    rows = [starts[lost], entered.assign(from_depth=START, to_depth=12, kind="start")]
    move = usable.ending.eq("continue")
    kind = np.where(usable.reset, "reset",
                    np.where(usable.next_left.eq(usable.left - 1), "step", "jump"))
    rows.append(usable.assign(from_depth=usable.left,
                              to_depth=np.where(move, usable.next_left, 0),
                              kind=np.where(move, kind, usable.ending)))
    f = pd.concat(rows)[group + ["from_depth", "to_depth", "kind"]]
    f["turns"] = 1
    return f.groupby(group + ["from_depth", "to_depth", "kind"], as_index=False).turns.sum()


def _components(f, keys):
    """Exact entry identity per depth d.

    entries = started + reset_up + reset_land - endings above d - jumps landing below d.
    """
    out = []
    for d in DEPTHS:
        fr, to = f.from_depth, f.to_depth
        moving = to > 0
        x = pd.DataFrame({k: f[k] for k in keys})
        x["depth"] = d
        x["entries"] = f.turns * (to == d)
        x["started"] = f.turns * (fr == START)
        x["reset_up"] = f.turns * (moving & (fr <= d) & (to > d))
        x["reset_land"] = f.turns * (moving & (fr <= d) & (to == d))
        for p in PRECEDENCE:
            x[p] = f.turns * (f.kind.eq(p) & (fr > d))
        x["jump"] = f.turns * (moving & (fr > d) & (to < d))
        out.append(x)
    c = pd.concat(out).groupby(keys + ["depth"], as_index=False).sum()
    identity = c.started + c.reset_up + c.reset_land - c[PRECEDENCE].sum(axis=1) - c.jump
    if not identity.eq(c.entries).all():
        raise RuntimeError("Depth identity does not balance")
    return c


def summarize(trace):
    """Return (exposure, flows, exclusions) from a trace.

    exposure has every (source, year, inning) present and depths 1-12, with raw counts
    summed over draws, draws, weight=1/draws for per-draw means, started halves and
    per-100-started-halves rates (``*_per100``). Conditional rates are blank (NaN) at
    depths without support. flows lists each transition (from_depth START=13 for a
    half start, to_depth 0 for a termination). Entries and exits balance exactly.
    """
    t = trace
    group = ["source", "year", "inning"]
    draws = t.groupby("source").draw.nunique()
    halves = t.drop_duplicates(["source", "draw"] + HALF)
    started = halves.groupby(group).size().rename("started")
    flows = _flows(t)
    u = t[~t.quarantined].copy()
    if not u.left.between(1, 12).all():
        raise RuntimeError("Usable depth outside 1-12")
    u["turns"] = 1
    u["first"] = ~u.duplicated(["source", "draw"] + HALF + ["left"])
    u["revisits"] = ~u["first"]
    u["outs_made"] = u.made.gt(0)
    u["scoring"] = u.runs.gt(0)
    u["depth"] = u.left
    counts = ["turns", "first", "revisits", "outs_made", "third_out", "scoring", "runs",
              "reset", "pair_extension", "joker_only", "occupied_gap", "gap"]
    a = u.groupby(group + ["depth"])[counts].sum()
    a["halves"] = u.drop_duplicates(["source", "draw"] + HALF + ["left"]).groupby(
        group + ["depth"]).size()
    a = a.rename(columns={"reset": "pair_resets", "third_out": "third_outs",
                          "gap": "skipped_positions"})
    exits = flows[flows.from_depth < START].pivot_table(
        index=group + ["from_depth"], columns="kind", values="turns", aggfunc="sum")
    exits.index = exits.index.set_names(group + ["depth"])
    inflow = flows.groupby(group + ["to_depth"]).turns.sum()
    inflow.index = inflow.index.set_names(group + ["depth"])
    comp = _components(flows, group).set_index(group + ["depth"])
    grid = pd.MultiIndex.from_tuples(
        [(*g, d) for g in started.index for d in DEPTHS], names=group + ["depth"])
    e = pd.DataFrame(index=grid)
    e = e.join(a).join(exits.reindex(columns=MOVES + PRECEDENCE)).join(
        inflow.rename("entries")).join(comp.jump.rename("bypassed"))
    e = e.fillna(0).astype(np.int64)
    e = e.join(started, on=group)
    e["draws"] = e.index.get_level_values("source").map(draws).to_numpy()
    e["weight"] = 1 / e.draws
    if not e.entries.eq(e.turns).all() or not e[MOVES + PRECEDENCE].sum(axis=1).eq(e.turns).all():
        raise RuntimeError("Flows do not reconcile")
    exits_total = flows[flows.kind.isin(PRECEDENCE)].groupby(group).turns.sum()
    if not exits_total.reindex(started.index, fill_value=0).eq(started).all():
        raise RuntimeError("Each started half must terminate once")
    rated = ["turns", "halves", "first", "revisits", "bypassed", "pair_resets", "outs_made",
             "third_outs", "scoring", "runs", "joker_only"] + MOVES + PRECEDENCE
    for c in rated:
        e[c + "_per100"] = 100 * e[c] / e.started
    with np.errstate(invalid="ignore", divide="ignore"):
        for c, name in (("outs_made", "out_rate"), ("third_outs", "third_rate"),
                        ("scoring", "score_rate"), ("joker_only", "joker_only_rate")):
            e[name] = np.where(e.turns > 0, e[c] / e.turns.where(e.turns > 0, 1), np.nan)
    exposure = e.reset_index()
    exclusions = _exclusions(t, halves, group)
    return exposure, flows, exclusions


def _exclusions(t, halves, group):
    pieces = []

    def add(reason, mask, positions=None):
        x = t[mask]
        g = x.groupby(group)
        z = pd.DataFrame({"rows": g.size(),
                          "halves": x.drop_duplicates(["source", "draw"] + HALF).groupby(
                              group).size(),
                          "positions": (positions[mask] if positions is not None
                                        else pd.Series(0, index=t.index)[mask]).groupby(
                              [x[c] for c in group]).sum()})
        pieces.append(z.reset_index().assign(reason=reason))

    for r in CONTRADICTIONS:
        add(r, t.contradiction.eq(r))
    add("quarantined", t.quarantined)
    first = t.drop_duplicates(["source", "draw"] + HALF)
    add("fully_quarantined", t.index.isin(first.index[first.quarantined]))
    add("unresolved", t.unresolved & ~t.quarantined)
    add("offset_unknown", t.offset_unknown)
    add("skip_inferred", t.skip_status.eq("inferred"), t.gap)
    add("skip_confirmed", t.skip_status.eq("confirmed"), t.gap)
    add("occupied_gap", t.occupied_gap, t.gap)
    for note in ("code_without_third", "candidate_not_exhausted"):
        add(note, t.end_note.eq(note))
    z = pd.concat(pieces, ignore_index=True)
    z[["rows", "halves", "positions"]] = z[["rows", "halves", "positions"]].fillna(0).astype(
        np.int64)
    return z[group + ["reason", "rows", "halves", "positions"]].sort_values(
        group + ["reason"]).reset_index(drop=True)


def compare(trace, reference="observed", by=("inning",)):
    """Attribute differences in reached depth on matched fixtures.

    Fixtures are game_ids present in every (source, draw). Rates are per 100 expected
    halves: the reference halves of the group times the source's number of draws, so
    omitted halves reduce ``started``. For every other source, depth and group,
    delta = value - reference = sum of the signed COMPONENTS: started (omissions),
    reset_up and reset_land (pair resets), minus earlier endings by cause, minus jumps
    landing below the depth. Returns (contrast, omissions); omissions lists halves of
    matched fixtures missing from, or extra in, each source draw, with ``referenced``
    False for an extra half whose ``by`` stratum has no reference halves. Such strata
    have no denominator and are excluded from contrast (no NaN or zero rows), so a
    comparison is only reported where it is defined. A source with no starts in any
    referenced stratum contributes zero entries there (not an undefined denominator).
    The by argument may contain distinct half-constant fields year, period, inning and turn.
    Appearance-level states such as outs or prior runs need separate rate tables,
    not this half-entry accounting identity. Raises ValueError when no game_id
    is shared by every (source, draw), when matched fixture years disagree, or on
    unsupported grouping fields.
    """
    t = trace
    by = [by] if isinstance(by, str) else list(by)
    if not by or any(c not in HALF_STRATA for c in by) or len(set(by)) != len(by):
        raise ValueError(f"by must contain distinct half-level fields from {HALF_STRATA}")
    keys = ["source", "draw"]
    if reference not in set(t.source):
        raise ValueError("Unknown reference source")
    games = None
    for _, g in t.groupby(keys):
        games = set(g.game_id) if games is None else games & set(g.game_id)
    if not games:
        sizes = ", ".join(f"{s}/{d}: {sorted(set(g.game_id))[:5]}"
                          for (s, d), g in t.groupby(keys))
        raise ValueError(f"No matched fixtures: the game_id intersection across every "
                         f"(source, draw) is empty ({sizes})")
    unmatched = t.game_id.nunique() - len(games)
    t = t[t.game_id.isin(games)]
    if t.groupby("game_id").year.nunique().gt(1).any():
        raise ValueError("Matched fixture years disagree across sources/draws")
    halves = t.drop_duplicates(keys + HALF)
    ref = halves[halves.source.eq(reference)].drop_duplicates(HALF)
    ref_set = set(map(tuple, ref[HALF].to_numpy()))
    expected = ref.groupby(by).size()
    strata = set(expected.index)
    miss = []
    for (source, draw), g in halves.groupby(keys):
        stratum = dict(zip(map(tuple, g[HALF].to_numpy()), g[by].itertuples(index=False)))
        have = set(stratum)
        for h in sorted(ref_set - have):
            miss.append((source, draw, *h, "missing", True))
        for h in sorted(have - ref_set):
            v = tuple(stratum[h])
            miss.append((source, draw, *h, "extra", (v[0] if len(v) == 1 else v) in strata))
    omissions = pd.DataFrame(miss, columns=keys + HALF + ["status", "referenced"])
    f = _flows(t, by)
    c = _components(f, ["source"] + by).set_index(["source"] + by + ["depth"])
    # Reference strata define the denominator. Include every source at each of
    # these strata/depths, even a source with no referenced starts at all.
    # Unreferenced extras have no denominator and remain in omissions only.
    draws = t.groupby("source").draw.nunique()
    groups = [(g,) if len(by) == 1 else g for g in expected.index]
    grid = pd.MultiIndex.from_tuples(
        [(source, *g, depth) for source in draws.index for g in groups for depth in DEPTHS],
        names=["source"] + by + ["depth"])
    c = c.reindex(grid, fill_value=0)
    denom = (c.index.get_level_values("source").map(draws).to_numpy()
             * expected.reindex(c.reset_index().set_index(by).index).to_numpy())
    cols = ["entries"] + COMPONENTS
    r = c[cols].mul(100 / denom, axis=0)
    base = r.xs(reference, level="source")
    rows = []
    for source in sorted(set(t.source) - {reference}):
        x = r.xs(source, level="source")
        b = base.reindex(x.index.union(base.index), fill_value=0)
        x = x.reindex(b.index, fill_value=0)
        diff = x - b
        z = pd.DataFrame({"reference": b.entries, "value": x.entries, "delta": diff.entries})
        sign = {p: -1 for p in PRECEDENCE + ["jump"]}
        for col in COMPONENTS:
            z[col] = sign.get(col, 1) * diff[col] + 0.0
        z["residual"] = z.delta - z[COMPONENTS].sum(axis=1)
        rows.append(z.reset_index().assign(source=source))
    contrast = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(contrast):
        contrast["fixtures"] = len(games)
        contrast["unmatched_fixtures"] = unmatched
        contrast = contrast[["source"] + by + ["depth", "reference", "value", "delta"]
                            + COMPONENTS + ["residual", "fixtures", "unmatched_fixtures"]]
    return contrast, omissions
