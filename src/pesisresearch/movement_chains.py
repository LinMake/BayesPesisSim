"""Feed runner identity estimates forward through each half-inning and score the drift.

Rows are regulation appearances keyed by game_id, period, inning, turn and appearance with
year, s, item, src1-3 and valid (the movement rows export). State s = 8 * outs + occupancy
mask, item = 25 * runs + t and t=24 ends the half. Source codes per destination base are
0 empty, 1-3 the pre-play base, 4 the batter and -1 unresolved.

Batters are identified by their appearance number, unique within a half. Three paths run
side by side and every one clears at the half boundary:

* truth applies the observed source labels of valid rows only (optionally also censoring rows
  an injected audit calls malformed);
* sampled sees only the accepted (s, item) sequence and its own previous estimates. It draws a
  complete joint assignment from the lookup with a half-specific seed and falls back to
  conservative next_owners for a missing key;
* next_owners is conservative tracking throughout.

Extra export columns (kunnari, marker, technical, evidence, ...) are dropped before tracking;
only the audit callable may read them, and it feeds the truth path alone. compare() sets two
record sets (e.g. before and after extraction fixes) side by side on their common rows;
diverge() traces each changed common unit to its first divergence and matched() repeats the
comparison over several seeds and draw schemes.

Scoring conditions on the accepted items, so it is diagnostic only: see
docs/studies/runner-chains.md.
"""
from argparse import ArgumentParser
from hashlib import blake2b
from pathlib import Path
import numpy as np
import pandas as pd

HALF = ["game_id", "period", "inning", "turn"]
KEYS = HALF + ["appearance"]
SOURCES = ["src1", "src2", "src3"]
COLUMNS = KEYS + ["year", "s", "item", *SOURCES, "valid"]
OPTIONAL = ["reason", "audit"]
METHODS = ["sampled", "next_owners"]
OUTCOMES = ["correct", "wrong", "unknown"]
YEARS = (2023, 2024, 2025, 2026)
SEED = 42
MIN_SUPPORT = 5
DEPTH_CAP = 5
UNKNOWN, EMPTY = -1, -2
KNOWN = np.array([1, 2, 3], np.int64)
RECORDS = KEYS + ["year", "s", "item", "base", "depth", "truth", *METHODS, "covered"]
EXCLUSIONS = KEYS + ["year", "base", "reason"]
STEPS = KEYS + ["year", "s", "item", "covered", "status"]
# Draw schemes: "row" (default) uses the i-th uniform of the half's stream for its i-th row;
# "appearance" is counter-based, one generator per (half, appearance).
DRAWS = ("row", "appearance")
CODES, EST_IN, EST_OUT = ["c1", "c2", "c3"], ["e1", "e2", "e3"], ["o1", "o2", "o3"]
LOG = KEYS + ["year", "status", "s", "item", "draw", "u", "covered", "entry"]
LOG += CODES + EST_IN + EST_OUT
PAIRS = [f"{b}_{a}" for b in OUTCOMES for a in OUTCOMES]
CAUSES = ["upstream", "lookup", "sample", "desync", "sequence", "truth"]
UNITS = KEYS + ["year", "base", "s", "item", "truth_changed", "truth", "before", "after"]
UNITS += ["transition", "cause", "root", "support", "first_appearance", "first_s"]
UNITS += ["first_item", "lag", "draw_shift"]


def order(rows):
    """Sort by the appearance keys and keep COLUMNS plus optional reason/audit.

    Missing, non-integer, negative or duplicate keys raise. Every other column (kunnari,
    marker, technical, evidence, ...) is dropped so it cannot reach either path.
    """
    missing = set(COLUMNS) - set(rows.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}")
    raw = rows[KEYS]
    if raw.isna().any(axis=None):
        raise ValueError("Missing appearance keys")
    keys = raw.astype(np.int64)
    if (keys.to_numpy() != raw.to_numpy(np.float64)).any() or (keys < 0).any(axis=None):
        raise ValueError("Appearance keys must be non-negative integers")
    dup = keys.duplicated(keep=False)
    if dup.any():
        raise ValueError(f"Duplicate appearance keys in {int(dup.sum())} rows")
    out = rows.assign(**{k: keys[k] for k in KEYS})
    out = out[COLUMNS + [c for c in OPTIONAL if c in out.columns]]
    return out.sort_values(KEYS, kind="mergesort").reset_index(drop=True)


def half_seed(seed, game_id, period, inning, turn):
    """Deterministic per-half generator, independent of which other halves are present."""
    return np.random.default_rng(np.random.SeedSequence([seed, game_id, period, inning, turn]))


def appearance_draw(seed, game_id, period, inning, turn, appearance):
    """Counter-based uniform for one appearance, independent of every other row in the half."""
    seq = np.random.SeedSequence([seed, game_id, period, inning, turn, appearance])
    return np.random.default_rng(seq).random()


def fingerprint(entry):
    """Short hash of a lookup entry's assignments and CDF; "" for a missing key."""
    if entry is None:
        return ""
    sources, cdf = entry
    sources = np.ascontiguousarray(sources, np.int64)
    h = blake2b(np.asarray(sources.shape, np.int64).tobytes(), digest_size=8)
    h.update(sources.tobytes())
    h.update(np.ascontiguousarray(cdf, np.float64).tobytes())
    return h.hexdigest()


def problem(s, item, codes):
    """Why source codes cannot describe (s, item), or an empty string."""
    mask, t = s % 8, item % 25
    if t == 24:
        return "" if not any(codes) else "terminal"
    for b, c in enumerate(codes):
        if c < -1 or c > 4:
            return "code"
        if bool(t & (1 << b)) != (c != 0):
            return "occupancy"
        if 1 <= c <= 3 and not mask & (1 << (c - 1)):
            return "empty source"
    known = [c for c in codes if c > 0]
    return "duplicate" if len(set(known)) < len(known) else ""


def conservative(s, item, owners_fn):
    """next_owners as source codes: 12 on an occupied destination becomes -1."""
    result = owners_fn(s % 8, item, 4, KNOWN, np.empty(3, np.int64))
    t = item % 25
    return [
        0 if t == 24 or not t & (1 << b) else (-1 if result[b] == 12 else int(result[b]))
        for b in range(3)
    ]


def draw(entry, u):
    """Right-sided inverse CDF over complete joint assignments."""
    sources, cdf = entry
    k = min(int(np.searchsorted(cdf, u, side="right")), len(cdf) - 1)
    return [int(c) for c in sources[k]]


def move(owners, codes, batter):
    return [
        EMPTY if c == 0 else batter if c == 4 else UNKNOWN if c < 0 else owners[c - 1]
        for c in codes
    ]


def occupied(item):
    t = int(item) % 25
    return [b for b in range(3) if t < 24 and t & (1 << b)]


def half(group, lookup, seed, owners_fn, draws="row", log=None):
    """Track one half. Returns record, exclusion and step dicts; appends LOG dicts to log."""
    if draws not in DRAWS:
        raise ValueError(f"Unknown draw scheme {draws!r}")
    key = [int(group[k].iloc[0]) for k in HALF]
    years = group.year.unique()
    if len(years) != 1:
        raise ValueError(f"Half {key} spans years {sorted(years)}")
    year = int(years[0])
    rng = half_seed(seed, *key)
    truth, why = [EMPTY] * 3, [""] * 3
    est, cons = [EMPTY] * 3, [EMPTY] * 3
    previous, last, broken = 0, None, ""
    records, exclusions, steps = [], [], []
    has_reason = "reason" in group
    has_audit = "audit" in group
    for i, row in enumerate(group.itertuples(index=False)):
        # "row": one draw per row in order, so the i-th row always uses the i-th uniform.
        # "appearance": the uniform depends only on (half, appearance).
        if draws == "row":
            u, index = rng.random(), i
        else:
            u, index = appearance_draw(seed, *key, int(row.appearance)), int(row.appearance)
        ids = dict(zip(HALF, key), appearance=int(row.appearance), year=year)
        s, item = row.s, row.item
        usable = pd.notna(s) and pd.notna(item) and float(s) == int(s) and float(item) == int(item)
        if usable:
            s, item = int(s), int(item)
            usable = 0 <= s < 24 and 0 <= item < 125 and item % 25 <= 24
        if not broken:
            if not usable:
                broken = "bad_state"
            elif last is not None and row.appearance != last + 1:
                broken = "gap"
            elif previous == 24:
                broken = "after_terminal"
            elif s != previous:
                broken = "start" if last is None else "discontinuity"
        if broken:
            # Censor the rest of the half. The next half is the documented reset.
            for b in occupied(item) if usable else [-1]:
                exclusions.append(dict(ids, base=b + 1, reason=broken))
            steps.append(dict(ids, s=s, item=item, covered=False, status=broken))
            if log is not None:
                pad = dict(zip(CODES + EST_IN + EST_OUT, [-9] * 3 + est + est))
                log.append(
                    dict(ids, status=broken, s=s, item=item, draw=index, u=u, covered=False,
                         entry="", **pad)
                )
            continue
        batter = int(row.appearance)
        entry = lookup.get((s, item))
        if entry is not None:
            codes = draw(entry, u)
            bad = problem(s, item, codes)
            if bad:
                raise ValueError(f"Lookup assignment {codes} for {(s, item)}: {bad}")
        else:
            codes = conservative(s, item, owners_fn)
        if log is not None:
            fields = dict(zip(CODES, codes), **dict(zip(EST_IN, est)))
            fields.update(covered=entry is not None, entry=fingerprint(entry))
            log.append(dict(ids, status="tracked", s=s, item=item, draw=index, u=u, **fields))
        est = move(est, codes, batter)
        if log is not None:
            log[-1].update(zip(EST_OUT, est))
        cons = move(cons, conservative(s, item, owners_fn), batter)
        origin = ""
        if bool(row.valid):
            labels = [getattr(row, c) for c in SOURCES]
            if any(pd.isna(c) for c in labels):
                raise ValueError(f"Missing labels in valid row {ids}")
            labels = [int(c) for c in labels]
            bad = problem(s, item, labels)
            origin = f"malformed:{bad}" if bad else ""
            if not origin and has_audit and str(row.audit).startswith("malformed"):
                origin = f"audit:{row.audit}"
        else:
            origin = f"invalid:{row.reason}" if has_reason else "invalid"
        if origin:
            truth = [UNKNOWN if b in occupied(item) else EMPTY for b in range(3)]
            why = [origin] * 3
        else:
            why = [why[c - 1] if 1 <= c <= 3 else ("unresolved" if c < 0 else "") for c in labels]
            truth = move(truth, labels, batter)
        for b in occupied(item):
            if truth[b] == UNKNOWN:
                exclusions.append(dict(ids, base=b + 1, reason=why[b]))
                continue
            records.append(
                dict(
                    ids,
                    s=s,
                    item=item,
                    base=b + 1,
                    depth=batter - truth[b],
                    truth=truth[b],
                    sampled=est[b],
                    next_owners=cons[b],
                    covered=entry is not None,
                )
            )
        steps.append(dict(ids, s=s, item=item, covered=entry is not None, status="tracked"))
        previous, last = item % 25, batter
    return records, exclusions, steps


def track(rows, lookup, seed=SEED, owners_fn=None, audit_fn=None, draws="row", log=None):
    """Run the three paths over every half.

    Returns records (one per occupied destination with traceable truth; tokens are
    appearance numbers, -1 unknown; depth is appearances since the true runner batted),
    exclusions (keys, year, base, reason; base 0 when the row has no usable state) and
    steps (one per row: covered by the lookup and status tracked or the break reason).
    audit_fn(rows) -> per-row labels (e.g. movement_model.audit); a valid row labelled
    "malformed..." censors truth as "audit:<label>". It may read evidence columns, but its
    labels reach the truth path only. draws is "row" (default, the benchmark) or the opt-in
    counter-based "appearance". If log is a list, one LOG dict per row is appended: draw index
    and uniform, lookup entry fingerprint, the sampled codes and the estimate before (e1-e3)
    and after (o1-o3) the row.
    """
    if owners_fn is None:
        from .conditional import next_owners as owners_fn
    if audit_fn is not None:
        rows = rows.assign(audit=np.asarray(audit_fn(rows), dtype=object))
    rows = order(rows)
    records, exclusions, steps = [], [], []
    for _, group in rows.groupby(HALF, sort=True):
        r, e, s = half(group, lookup, seed, owners_fn, draws, log)
        records += r
        exclusions += e
        steps += s
    return (
        pd.DataFrame(records, columns=RECORDS),
        pd.DataFrame(exclusions, columns=EXCLUSIONS),
        pd.DataFrame(steps, columns=STEPS),
    )


def margins(frame, by, counts):
    """Sum counts by `by` with base and depth "all" margins added."""
    parts = []
    for b in (False, True):
        for d in (False, True):
            g = frame.assign(**{k: "all" for k, on in (("base", b), ("depth", d)) if on})
            parts.append(g.groupby(by)[counts].sum().reset_index())
    return pd.concat(parts, ignore_index=True)


def depths(depth):
    depth = np.asarray(depth)
    return np.where(depth >= DEPTH_CAP, f"{DEPTH_CAP}+", depth.astype(np.int64).astype(str))


def outcome(pred, truth):
    """correct, wrong or unknown per prediction. An unknown prediction is never correct."""
    pred, truth = np.asarray(pred), np.asarray(truth)
    return np.where(pred < 0, "unknown", np.where(pred == truth, "correct", "wrong"))


def summarize(records):
    """Known, correct, confidently wrong and unknown by year, method, base and depth.

    Margins use base or depth "all". Depth f"{DEPTH_CAP}+" pools longer chains. The eligible
    denominator only holds traceable truth, so unknown truth is never scored, and an unknown
    estimate is never correct. covered counts eligible records whose key was in the lookup;
    uncovered_unknown counts unknown predictions on rows the lookup did not cover (the
    fallback abstained there or carried an earlier abstention).
    """
    counts = ["eligible", "known", "correct", "wrong", "covered", "uncovered_unknown"]
    columns = ["year", "method", "base", "depth", *counts]
    parts = []
    for method in METHODS:
        pred = records[method].to_numpy()
        known = pred >= 0
        covered = records.covered.to_numpy(bool)
        frame = pd.DataFrame(
            dict(
                year=records.year.to_numpy(),
                method=method,
                base=records.base.astype(str).to_numpy(),
                depth=depths(records.depth),
                eligible=1,
                known=known,
                correct=known & (pred == records.truth.to_numpy()),
                covered=covered,
                uncovered_unknown=~known & ~covered,
            )
        )
        frame["wrong"] = frame.known & ~frame.correct
        parts.append(margins(frame, ["year", "method", "base", "depth"], counts))
    table = pd.concat(parts, ignore_index=True) if len(records) else pd.DataFrame(columns=columns)
    table = table.reindex(columns=columns)
    for c in counts:
        table[c] = table[c].astype(np.int64)
    n = table.eligible.astype(np.float64)
    table["unknown"] = table.eligible - table.known
    table["coverage"] = table.known / n
    table["correct_rate"] = table.correct / n
    table["wrong_rate"] = table.wrong / n
    table["accuracy"] = table.correct / table.known.astype(np.float64).where(table.known > 0)
    return table.sort_values(["year", "method", "base", "depth"]).reset_index(drop=True)


def lookups(rows, years=YEARS, min_support=MIN_SUPPORT, fit=None):
    """{year: lookup fitted strictly before year}. fit receives the full rows."""
    if fit is None:
        # Sibling estimate module, imported only when the CLI runs.
        from .movement_model import fit_lookup as fit
    return {year: fit(rows, year, min_support) for year in years}


def tracked(
    rows,
    years=YEARS,
    seed=SEED,
    min_support=MIN_SUPPORT,
    fit=None,
    owners_fn=None,
    audit_fn=None,
    draws="row",
    fitted=None,
    log=None,
):
    """Fit a lookup strictly before each year and track that year's halves.

    Returns records, exclusions and steps over all years and {year: lookup size}. fit receives
    the full rows (it may use evidence columns to vet its training rows); track does not.
    fitted ({year: lookup}, from lookups()) skips fitting; log is passed on to track().
    """
    if fitted is None:
        fitted = lookups(rows, years, min_support, fit)
    records, exclusions, steps, keys = [], [], [], {}
    for year in years:
        lookup = fitted[year]
        keys[year] = len(lookup)
        rec, exc, st = track(
            rows[rows.year == year], lookup, seed, owners_fn, audit_fn, draws, log
        )
        records.append(rec)
        exclusions.append(exc)
        steps.append(st)
    return (
        pd.concat(records, ignore_index=True),
        pd.concat(exclusions, ignore_index=True),
        pd.concat(steps, ignore_index=True),
        keys,
    )


def evaluate(
    rows, years=YEARS, seed=SEED, min_support=MIN_SUPPORT, fit=None, owners_fn=None, audit_fn=None
):
    """Fit a lookup strictly before each year and summarize the tracked halves.

    Returns summary (summarize() plus keys), exclusions (year, base, reason, n) and steps
    (year, status, rows, covered, halves).
    """
    rec, exc, st, keys = tracked(rows, years, seed, min_support, fit, owners_fn, audit_fn)
    return aggregate(rec, exc, st, keys)


def aggregate(rec, exc, st, keys):
    summary = summarize(rec)
    summary["keys"] = summary.year.map(keys).astype(np.int64)
    exclusions = exc.groupby(["year", "base", "reason"]).size().rename("n").reset_index()
    st = st.assign(halves=list(zip(*[st[k] for k in HALF])))
    steps = (
        st.groupby(["year", "status"])
        .agg(rows=("covered", "size"), covered=("covered", "sum"), halves=("halves", "nunique"))
        .reset_index()
    )
    return summary, exclusions, steps


def compare(before, after):
    """Separate eligibility changes from accuracy changes between two record sets.

    A unit is an occupied destination (appearance keys + base) with traceable truth. Units in
    both sets are common; before_only lost eligibility and after_only gained it. Outcome
    counts before_* and after_* are taken on common units only, so their difference is an
    accuracy change on a fixed denominator (common). truth_changed counts common units whose
    true runner differs. Depth is the after depth (the before depth for before_only).

    Returns (table, flows). table: year, method, base, depth, before_eligible,
    after_eligible, common, before_only, after_only, truth_changed, before_/after_ correct,
    wrong, unknown, with base/depth "all" margins. flows: year, method, before, after, n with
    outcomes correct/wrong/unknown or "ineligible".
    """
    unit = KEYS + ["base"]
    keep = unit + ["year", "depth", "truth", *METHODS]
    m = before[keep].merge(
        after[keep], on=unit, how="outer", suffixes=("_b", "_a"), indicator=True
    )
    if (m._merge.eq("both") & m.year_b.ne(m.year_a)).any():
        raise ValueError("Common units disagree on year")
    on_b, on_a = m._merge.ne("right_only").to_numpy(), m._merge.ne("left_only").to_numpy()
    common = on_b & on_a
    year = m.year_a.where(on_a, m.year_b).astype(np.int64).to_numpy()
    depth = depths(m.depth_a.where(on_a, m.depth_b))
    counts = ["before_eligible", "after_eligible", "common", "before_only", "after_only"]
    counts += ["truth_changed"] + [f"{w}_{o}" for w in ("before", "after") for o in OUTCOMES]
    parts, flows = [], []
    for method in METHODS:
        ob = np.where(on_b, outcome(m[f"{method}_b"].fillna(-1), m.truth_b.fillna(-1)), "")
        oa = np.where(on_a, outcome(m[f"{method}_a"].fillna(-1), m.truth_a.fillna(-1)), "")
        frame = pd.DataFrame(
            dict(
                year=year,
                method=method,
                base=m.base.astype(str).to_numpy(),
                depth=depth,
                before_eligible=on_b,
                after_eligible=on_a,
                common=common,
                before_only=on_b & ~on_a,
                after_only=on_a & ~on_b,
                truth_changed=common & m.truth_b.ne(m.truth_a).to_numpy(),
                **{f"before_{o}": common & (ob == o) for o in OUTCOMES},
                **{f"after_{o}": common & (oa == o) for o in OUTCOMES},
            )
        )
        parts.append(margins(frame, ["year", "method", "base", "depth"], counts))
        flows.append(
            pd.DataFrame(
                dict(
                    year=year,
                    method=method,
                    before=np.where(on_b, ob, "ineligible"),
                    after=np.where(on_a, oa, "ineligible"),
                )
            )
            .groupby(["year", "method", "before", "after"])
            .size()
            .rename("n")
            .reset_index()
        )
    columns = ["year", "method", "base", "depth", *counts]
    if not len(m):
        return pd.DataFrame(columns=columns), pd.DataFrame(
            columns=["year", "method", "before", "after", "n"]
        )
    table = pd.concat(parts, ignore_index=True).reindex(columns=columns)
    for c in counts:
        table[c] = table[c].astype(np.int64)
    table = table.sort_values(["year", "method", "base", "depth"]).reset_index(drop=True)
    return table, pd.concat(flows, ignore_index=True)


def _halves(log, keys):
    """{half key: {appearance: row}} for the halves in keys."""
    if not len(log) or not keys:
        return {}
    want = pd.DataFrame(sorted(keys), columns=HALF)
    sub = log.merge(want, on=HALF)
    return {
        tuple(int(v) for v in k): {int(r.appearance): r for r in g.itertuples(index=False)}
        for k, g in sub.groupby(HALF, sort=False)
    }


def lineage(steps, appearance, base):
    """[(appearance, position)] the estimate at (appearance, base) was carried along."""
    out, p = [], base - 1
    while appearance in steps:
        r = steps[appearance]
        out.append((appearance, p))
        c = int(getattr(r, CODES[p]))
        if not 1 <= c <= 3 or r.status != "tracked":
            break
        appearance, p = appearance - 1, c - 1
    return out


def cause_at(rb, ra):
    """(root cause, lookup support) of a divergent step present in both logs, or sequence."""
    if rb is None or ra is None or (rb.status, rb.s, rb.item) != (ra.status, ra.s, ra.item):
        return "sequence", ""
    if rb.entry != ra.entry:
        support = "gained" if not rb.entry else "lost" if not ra.entry else "changed"
        return "lookup", support
    if rb.draw != ra.draw:
        return "desync", ""
    if rb.u != ra.u:
        return "sample", ""
    return "other", ""


def diverge(before, after, log_before, log_after):
    """Trace each common unit whose sampled outcome changed to its first divergence.

    before/after are track() records; log_before/log_after the matching LOG frames (track(...,
    log=[]) as a DataFrame). The lineage of a unit is the chain of (appearance, base) its
    estimate was carried along in either run, back to where that runner batted. The first
    divergence is the earliest lineage step whose estimate after the step differs (or which
    is missing or has another state in one run). Its root cause is
    lookup (the (s, item) entry differs; support gained, lost or changed), desync (same entry,
    different draw index), sample (same entry and draw index, different uniform: other seeds)
    or sequence (the step is missing or differs). cause is root at the unit's own step and
    upstream when an earlier step diverged; truth when only the truth changed.
    Returns UNITS rows: before/after are the sampled estimates, transition "<before>_<after>"
    outcomes, lag the appearances from the first divergence, draw_shift the draw index change
    there (after - before).
    """
    unit = KEYS + ["base"]
    keep = unit + ["year", "s", "item", "truth", "sampled"]
    m = before[keep].merge(after[keep], on=unit, suffixes=("_b", "_a"))
    ob, oa = outcome(m.sampled_b, m.truth_b), outcome(m.sampled_a, m.truth_a)
    m = m.assign(transition=np.char.add(np.char.add(ob.astype(str), "_"), oa.astype(str)))
    m = m[ob != oa].reset_index(drop=True)
    keys = {tuple(int(v) for v in k) for k in m[HALF].itertuples(index=False)}
    hb, ha = _halves(log_before, keys), _halves(log_after, keys)
    out = []
    for r in m.itertuples(index=False):
        k = tuple(int(getattr(r, c)) for c in HALF)
        lb, la = hb.get(k, {}), ha.get(k, {})
        app, base = int(r.appearance), int(r.base)
        steps = sorted(set(lineage(lb, app, base)) | set(lineage(la, app, base)))
        first, root, support, shift = None, "truth", "", 0
        for a, p in steps:
            rb, ra = lb.get(a), la.get(a)
            same = rb is not None and ra is not None and (rb.s, rb.item) == (ra.s, ra.item)
            if same and getattr(rb, EST_OUT[p]) == getattr(ra, EST_OUT[p]):
                continue
            first = a
            root, support = cause_at(rb, ra)
            if rb is not None and ra is not None:
                shift = int(ra.draw) - int(rb.draw)
            break
        ref = (lb.get(first) or la.get(first)) if first is not None else None
        out.append(
            dict(
                {c: getattr(r, c) for c in KEYS},
                year=int(r.year_a),
                base=base,
                s=int(r.s_a),
                item=int(r.item_a),
                truth_changed=bool(r.truth_b != r.truth_a),
                truth=int(r.truth_a),
                before=int(r.sampled_b),
                after=int(r.sampled_a),
                transition=r.transition,
                cause=root if first in (None, app) else "upstream",
                root=root,
                support=support,
                first_appearance=-1 if first is None else first,
                first_s=-1 if ref is None else int(ref.s),
                first_item=-1 if ref is None else int(ref.item),
                lag=0 if first is None else app - first,
                draw_shift=shift,
            )
        )
    return pd.DataFrame(out, columns=UNITS)


def _flows(before, after):
    """Common units with their sampled before_after outcome pair."""
    unit = KEYS + ["base"]
    keep = unit + ["year", "truth", "sampled"]
    m = before[keep].merge(after[keep], on=unit, suffixes=("_b", "_a"))
    ob, oa = outcome(m.sampled_b, m.truth_b), outcome(m.sampled_a, m.truth_a)
    pair = np.char.add(np.char.add(ob.astype(str), "_"), oa.astype(str))
    return pd.DataFrame(dict(year=m.year_a.to_numpy(), base=m.base.astype(str), pair=pair))


def transitions(flows):
    """Common-unit counts per before_after outcome pair by draws, seed, year and base.

    flows has draws, seed, year, base and pair. Year and base get "all" margins and seed a
    "pooled" margin that sums over seeds (each seed counts every common unit once).
    """
    columns = ["draws", "seed", "year", "base", "common", *PAIRS]
    if not len(flows):
        return pd.DataFrame(columns=columns)
    f = flows.assign(seed=flows.seed.astype(str), year=flows.year.astype(str), common=1)
    f = pd.concat([f, pd.get_dummies(f.pair).reindex(columns=PAIRS, fill_value=0)], axis=1)
    parts = []
    for s in (False, True):
        for y in (False, True):
            for b in (False, True):
                on = (("seed", s, "pooled"), ("year", y, "all"), ("base", b, "all"))
                g = f.assign(**{k: v for k, flag, v in on if flag})
                parts.append(g.groupby(["draws", "seed", "year", "base"])[["common", *PAIRS]].sum())
    table = pd.concat(parts).reset_index().reindex(columns=columns)
    for c in ["common", *PAIRS]:
        table[c] = table[c].astype(np.int64)
    return table.sort_values(["draws", "seed", "year", "base"]).reset_index(drop=True)


def causes(units):
    """Changed units by draws, seed, base, transition, cause, root and support (n).

    seed gets a "pooled" margin and base an "all" margin.
    """
    by = ["draws", "seed", "base", "transition", "cause", "root", "support"]
    if not len(units):
        return pd.DataFrame(columns=by + ["n"])
    u = units.assign(seed=units.seed.astype(str), base=units.base.astype(str))
    parts = []
    for s in (False, True):
        for b in (False, True):
            g = u.assign(**({"seed": "pooled"} if s else {}), **({"base": "all"} if b else {}))
            parts.append(g.groupby(by).size().rename("n"))
    return pd.concat(parts).reset_index().sort_values(by).reset_index(drop=True)


def matched(
    before_rows,
    after_rows,
    seeds,
    years=YEARS,
    min_support=MIN_SUPPORT,
    draws=("row",),
    fit=None,
    owners_fn=None,
    audit_fn=None,
    fitted=None,
):
    """Matched-seed before/after comparison on common destinations.

    Each export uses its own lookups (fitted=(before, after) from lookups() to reuse them).
    For every draw scheme and seed both exports are tracked with the same seed and scheme.
    Returns (transitions(), units): units are diverge() rows with draws and seed columns.
    """
    if fitted is None:
        fitted = tuple(lookups(r, years, min_support, fit) for r in (before_rows, after_rows))
    flows, units = [], []
    for scheme in draws:
        for seed in seeds:
            runs = []
            for rows, lk in zip((before_rows, after_rows), fitted):
                log = []
                args = (years, seed, min_support, None, owners_fn, audit_fn, scheme, lk, log)
                rec = tracked(rows, *args)[0]
                runs.append((rec, pd.DataFrame(log, columns=LOG)))
            (rb, logb), (ra, loga) = runs
            flows.append(_flows(rb, ra).assign(draws=scheme, seed=seed))
            units.append(diverge(rb, ra, logb, loga).assign(draws=scheme, seed=seed))
    return transitions(pd.concat(flows, ignore_index=True)), pd.concat(units, ignore_index=True)


def read(path):
    path = Path(path)
    rows = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = set(COLUMNS) - set(rows.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}")
    return rows.reset_index(drop=True)


def write(out, prefix, summary, exclusions, steps):
    summary.to_csv(out / f"{prefix}chains.csv", index=False)
    exclusions.to_csv(out / f"{prefix}exclusions.csv", index=False)
    steps.to_csv(out / f"{prefix}steps.csv", index=False)


def main(argv=None):
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rows", help="Movement rows export (.parquet or .csv), 'after' if --before")
    parser.add_argument("--before", help="Earlier export to compare on common rows")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--min-support", type=int, default=MIN_SUPPORT)
    parser.add_argument("--years", type=int, nargs="+", default=list(YEARS))
    parser.add_argument(
        "--no-audit", action="store_true", help="Do not censor truth on movement_model.audit"
    )
    parser.add_argument(
        "--draws", choices=DRAWS, default="row", help="Draw scheme of the main run (default row)"
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="With --before: matched seeds (default --seed)"
    )
    parser.add_argument(
        "--diagnose-draws",
        choices=DRAWS,
        nargs="+",
        help="With --before: draw schemes for the matched-seed diagnostic (default --draws)",
    )
    args = parser.parse_args(argv)
    audit_fn = None
    if not args.no_audit:
        # Sibling estimate module, imported only when the CLI runs.
        from .movement_model import audit as audit_fn
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read(args.rows)
    fitted = lookups(rows, args.years, args.min_support)
    run = dict(audit_fn=audit_fn, draws=args.draws)
    after = tracked(rows, args.years, args.seed, args.min_support, fitted=fitted, **run)
    summary, exclusions, steps = aggregate(*after)
    write(out, "", summary, exclusions, steps)
    print(f"Conditioned on accepted items (diagnostic only). seed={args.seed} draws={args.draws}")
    cols = ["year", "method", "base", "eligible", "known", "correct", "wrong", "unknown"]
    print(summary[summary.depth.eq("all")][cols + ["accuracy"]].round(4).to_string(index=False))
    print(exclusions.groupby(["year", "reason"]).n.sum().to_string())
    print(steps.to_string(index=False))
    if args.before:
        earlier = read(args.before)
        fitted_b = lookups(earlier, args.years, args.min_support)
        before = tracked(earlier, args.years, args.seed, args.min_support, fitted=fitted_b, **run)
        write(out, "before_", *aggregate(*before))
        table, flows = compare(before[0], after[0])
        table.to_csv(out / "compare.csv", index=False)
        flows.to_csv(out / "flows.csv", index=False)
        print("Before/after on common rows (outcome counts are common rows only)")
        cols = ["year", "method", "base", "before_eligible", "after_eligible", "common"]
        cols += ["before_only", "after_only", "truth_changed"]
        cols += [f"{w}_{o}" for w in ("before", "after") for o in OUTCOMES]
        print(table[table.depth.eq("all")][cols].to_string(index=False))
        seeds = args.seeds or [args.seed]
        schemes = args.diagnose_draws or [args.draws]
        diagnose = (seeds, args.years, args.min_support, schemes)
        both = (fitted_b, fitted)
        trans, units = matched(earlier, rows, *diagnose, audit_fn=audit_fn, fitted=both)
        trans.to_csv(out / "seeds.csv", index=False)
        units.to_csv(out / "divergence.csv", index=False)
        why = causes(units)
        why.to_csv(out / "causes.csv", index=False)
        print("Sampled transitions on common rows, all years (pooled sums over seeds)")
        cols = ["draws", "seed", "base", "common", "unknown_correct", "unknown_wrong"]
        cols += ["correct_wrong", "correct_unknown", "wrong_correct", "wrong_unknown"]
        print(trans[trans.year.eq("all")][cols].to_string(index=False))
        print("Changed common units by first-divergence cause (pooled over seeds, all bases)")
        pooled = why[why.seed.eq("pooled") & why.base.eq("all")]
        print(pooled.drop(columns=["seed", "base"]).to_string(index=False))

if __name__ == "__main__":
    main()
