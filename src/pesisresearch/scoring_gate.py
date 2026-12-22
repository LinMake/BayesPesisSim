"""Pre-turn probability of a scoring attempt from a lone runner on third, separate from holds.

Training-label audit and a pooled rate model, never a match feature by itself. Rows come from
runner_outcomes.link() (one record per starting runner, joined to states.parquet). Only a lone
starting runner on third (origin=3, mask=4) is supported.

Labels (runner_outcomes vocabulary):
  * attempt "confirmed" + resolution "score"         -> attempt_y=1, success_y=1
  * attempt "confirmed" + resolution "wound" or "out" -> attempt_y=1, success_y=0
    (a wound is a failed attempt without necessarily being an out)
  * attempt "non-attempt" + resolution "hold"         -> attempt_y=0, success_y=NA
Everything else (unknown attempts such as pickoffs, unresolved movements, missing, unaligned or
contradicted evidence, conflicting actors) stays outside both fits with exactly one audit reason.
A batter's kunnari never credits the starting runner: success needs the runner's own confirmed
attempt, and runs on the turn are never read. Holds are classified here directly and never go
through the success-only joint_advance.adapt filter.

The attempt model is fitted on seasons strictly before `cutoff_year`:
  global  = (attempts + 0.5) / (n + 1)                      (Jeffreys mean)
  outs    = (attempts_o + 20 * global) / (n_o + 20)
  role    = (attempts_or + 40 * outs) / (n_or + 40),   role = (slot - 1) // 3
An unseen cell equals its parent. The fit reports `positives` (attempts), `negatives` (holds)
and a `status`: "supported" only when the in-scope training seasons hold both classes; otherwise
"no_training", "no_holds" or "no_attempts". predict() returns the supplied baseline unchanged for
any status other than "supported", so a one-class history (for example a replay export whose
non-attempt holds are nearly all unclassified) never yields a near-certain attempt forecast.
Unknown attempts, pickoffs and unresolved rows keep their own audit reasons and are never
converted into holds to create support. Both fit() and predict() also guard explicit context
(origin, mask, s, period, inning when present): out-of-scope training rows are excluded from
support, and out-of-scope query rows keep their baseline. The confirmed success labels
(success_y) in classify() output do not depend on the fit and stay available whatever its
status.

`redistribute` turns P(attempt | attempt or hold) and P(success | attempt) into four masses
(other, hold, failure, success) that keep the supplied `other` mass. The "other" category is
not a verified hold: credit_tables category 2 mixes holds with every unconfirmed appearance, so
local integration needs tagged subgroups before it can use this split.
"""
import numpy as np
import pandas as pd
from .joint_advance import flags
from .runner_outcomes import ATTEMPTS, CLASSES, EVIDENCE

D = ["game_id", "period", "inning", "turn", "appearance", "origin"]
BOOLS = ["isolated", "linked", "usable", "quarantined", "unaligned"]
LABELS = ["attempt", "resolution", "evidence"]
NUMBERS = ["year", "outs", "s", "slot", "mask"]
IDS = ["batter", "state_batter"]
REQUIRED = D + ["year", "outs", "s", "slot", "mask"] + BOOLS + ["evidence"] + IDS
REQUIRED += ["attempt", "resolution"]
ORIGIN, MASK = 3, 4
# Exclusion checks in order; the first failing one is the row's single reason.
REASONS = [
    "missing_key",            # a D column is missing
    "duplicate_key",          # D occurs more than once in the input
    "not_linked",             # no states.parquet join
    "missing_value",          # a required value is missing
    "invalid_id",             # batter, state_batter or a supplied runner not a positive integer
    "non_regulation",         # period not 0-1, inning not 0-3 or appearance < 1
    "unsupported_origin",     # origin other than third
    "invalid_context",        # outs not 0-2, slot not 1-12 or a non-integer year
    "multi_runner",           # not isolated or mask != 4
    "invalid_state",          # s != 8 * outs + mask
    "not_usable",
    "quarantined",
    "flagged",                # joint_advance.flags flag, batters > 1, or a non-empty reason
                              # on a row whose resolution is not "unresolved"
    "batter_mismatch",        # replay batter differs from the state batter
    "actor_conflict",         # runner missing or equal to the batter (when runner is supplied)
    "unknown_label",          # attempt, resolution or evidence outside the vocabulary
    "unaligned_evidence",
    "contradicted_evidence",
    "unresolved",
    "unknown_attempt",        # e.g. a pickoff or a live hold
    "label_conflict",         # any other attempt/resolution combination
]
KEPT = ["attempt", "hold"]
CLASSIFIED = D + ["year", "outs", "s", "slot", "role", "batter", "attempt_y", "success_y"]
AUDIT = D + ["year", "reason"]
OUTS_STRENGTH, ROLE_STRENGTH = 20.0, 40.0
ROLES = 4


def _bool(r, c):
    """(values, missing) of a boolean column; anything but True/False/0/1/NA is invalid.

    Works through object values so nullable dtypes (pandas "boolean", "Int64") with pd.NA are
    reported as missing instead of failing in a dtype-specific fill.
    """
    v = r[c].astype(object)
    missing = v.isna().to_numpy(dtype=bool)
    present = v[~missing]
    ok = present.map(lambda x: isinstance(x, (bool, np.bool_, int, np.integer, float))
                     and x in (0, 1))
    if not ok.all():
        raise ValueError(f"Inconsistent boolean encoding in {c}")
    values = np.zeros(len(v), bool)
    values[~missing] = [bool(x) for x in present]
    return values, missing


def _number(v, c):
    """Float array of a numeric column; non-numeric present values are invalid."""
    x = pd.to_numeric(v, errors="coerce")
    if (x.isna() & v.notna()).any():
        raise ValueError(f"Inconsistent numeric encoding in {c}")
    return x.astype("Float64").to_numpy(dtype=float, na_value=np.nan)


def _integer(x):
    with np.errstate(invalid="ignore"):
        return np.isfinite(x) & (x == np.round(x))


def _text(v):
    return v.astype(object).where(v.notna(), None).map(lambda x: None if x is None else str(x))


def classify(linked):
    """Classify runner_outcomes.link() rows into attempt and hold training labels.

    Returns (classified, audit). `audit` has one row per input row in input order with the D
    keys, year and exactly one `reason`: a REASONS entry or "attempt"/"hold" for kept rows.
    `classified` keeps the "attempt" and "hold" rows in input order with D, year, outs, s, slot,
    role, batter, attempt_y (int8) and success_y (Float64, NA for holds). Missing columns or
    inconsistent encodings raise ValueError; row-level problems become audit reasons. The input
    is not modified and its index is never used as a key.
    """
    missing = [c for c in REQUIRED if c not in linked.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}")
    r = linked.reset_index(drop=True)
    n = len(r)
    fail = {}
    key_missing = r[D].isna().any(axis=1).to_numpy()
    fail["missing_key"] = key_missing
    fail["duplicate_key"] = ~key_missing & r[D].duplicated(keep=False).to_numpy()
    bools = {c: _bool(r, c) for c in BOOLS}
    num = {c: _number(r[c], c) for c in NUMBERS + ["period", "inning", "appearance", "origin"]}
    ids = {c: _number(r[c], c) for c in IDS}
    text = {c: _text(r[c]) for c in LABELS}
    linked_ok, linked_na = bools["linked"]
    fail["not_linked"] = ~linked_ok & ~linked_na
    na = np.zeros(n, bool)
    for c in NUMBERS:
        na |= np.isnan(num[c])
    for c in IDS:
        na |= np.isnan(ids[c])
    for c in BOOLS:
        na |= bools[c][1]
    for c in LABELS:
        na |= text[c].isna().to_numpy()
    fail["missing_value"] = na
    bad_id = np.zeros(n, bool)
    for c in IDS:
        bad_id |= ~(_integer(ids[c]) & (ids[c] > 0))
    runner = _number(r["runner"], "runner") if "runner" in r else None
    if runner is not None:
        # A supplied runner ID must be a positive whole number; missing is an actor conflict.
        bad_id |= ~np.isnan(runner) & ~(_integer(runner) & (runner > 0))
    fail["invalid_id"] = bad_id
    period, inning, app = num["period"], num["inning"], num["appearance"]
    fail["non_regulation"] = ~(
        np.isin(period, [0, 1]) & np.isin(inning, [0, 1, 2, 3]) & _integer(app) & (app >= 1)
    )
    fail["unsupported_origin"] = num["origin"] != ORIGIN
    outs, slot, year, mask, s = (num[c] for c in ["outs", "slot", "year", "mask", "s"])
    fail["invalid_context"] = ~(
        np.isin(outs, [0, 1, 2]) & np.isin(slot, np.arange(1, 13)) & _integer(year)
    )
    fail["multi_runner"] = ~bools["isolated"][0] | (mask != MASK)
    fail["invalid_state"] = s != 8 * outs + mask
    fail["not_usable"] = ~bools["usable"][0]
    fail["quarantined"] = bools["quarantined"][0]
    flagged = flags(r).any(axis=1).to_numpy(bool)
    if "reason" in r:
        # An unresolved record's reason explains it; any other non-empty reason is a flag.
        why = r["reason"].fillna("").astype(str).str.strip().ne("")
        flagged |= (why & r["resolution"].ne("unresolved")).to_numpy()
    if "batters" in r:
        flagged |= np.nan_to_num(_number(r["batters"], "batters")) > 1
    fail["flagged"] = flagged
    fail["batter_mismatch"] = ids["batter"] != ids["state_batter"]
    actor = np.zeros(n, bool)
    if runner is not None:
        actor = np.isnan(runner) | (runner == ids["state_batter"]) | (runner == ids["batter"])
    fail["actor_conflict"] = actor
    attempt, resolution, evidence = (text[c] for c in LABELS)
    fail["unknown_label"] = ~(
        attempt.isin(ATTEMPTS) & resolution.isin(CLASSES) & evidence.isin(EVIDENCE)
    ).to_numpy()
    fail["unaligned_evidence"] = bools["unaligned"][0] | evidence.eq("unaligned").to_numpy()
    fail["contradicted_evidence"] = evidence.eq("contradicted").to_numpy()
    fail["unresolved"] = resolution.eq("unresolved").to_numpy()
    fail["unknown_attempt"] = attempt.eq("unknown").to_numpy()
    confirmed = attempt.eq("confirmed").to_numpy()
    hit = confirmed & resolution.eq("score").to_numpy()
    miss = confirmed & resolution.isin(["wound", "out"]).to_numpy()
    hold = attempt.eq("non-attempt").to_numpy() & resolution.eq("hold").to_numpy()
    fail["label_conflict"] = ~(hit | miss | hold)
    reason = np.select([fail[c] for c in REASONS], REASONS, "")
    reason = np.where(reason != "", reason, np.where(hold, "hold", "attempt"))
    audit = r[D + ["year"]].assign(reason=reason)[AUDIT]
    keep = np.isin(reason, KEPT)
    c = r.loc[keep, D + ["year"]].copy()
    c["year"] = year[keep].astype("int64")
    c["outs"] = outs[keep].astype("int64")
    c["s"] = s[keep].astype("int64")
    c["slot"] = slot[keep].astype("int64")
    c["role"] = (c["slot"] - 1) // 3
    c["batter"] = ids["state_batter"][keep].astype("int64")
    c["attempt_y"] = (hit | miss)[keep].astype("int8")
    c["success_y"] = pd.array(np.where(hold, np.nan, hit.astype(float))[keep], dtype="Float64")
    return c[CLASSIFIED].reset_index(drop=True), audit.reset_index(drop=True)


def counts(audit):
    """Exclusion and label counts by year and reason (sample report for an audit)."""
    return audit.groupby(["year", "reason"], dropna=False).size().rename("n").reset_index()


def _context(frame, what):
    missing = [c for c in ("outs", "slot") if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing {what} columns {missing}")
    outs, slot = _number(frame["outs"], "outs"), _number(frame["slot"], "slot")
    if not (np.isin(outs, [0, 1, 2]).all() and np.isin(slot, np.arange(1, 13)).all()):
        raise ValueError(f"Invalid {what} outs or slot")
    return outs.astype(int), ((slot.astype(int) - 1) // 3)


SCOPE = ["origin", "mask", "s", "period", "inning"]


def _in_scope(frame, outs):
    """True where every explicit context column present in `frame` is a supported lone-third state.

    origin must be 3, mask 4, s = 8 * outs + 4, period 0-1 and inning 0-3. Absent columns are
    not checked (a minimal outs/slot query stays valid); a missing value is out of scope.
    Non-numeric values raise ValueError.
    """
    ok = np.ones(len(frame), bool)
    for c in SCOPE:
        if c not in frame.columns:
            continue
        v = _number(frame[c], c)
        if c == "origin":
            ok &= v == ORIGIN
        elif c == "mask":
            ok &= v == MASK
        elif c == "s":
            ok &= v == 8 * outs + MASK
        elif c == "period":
            ok &= np.isin(v, [0, 1])
        else:
            ok &= np.isin(v, [0, 1, 2, 3])
    return ok


def _cutoff(cutoff_year):
    """The cutoff as an int; booleans, non-numbers and non-integral values are invalid."""
    ok = isinstance(cutoff_year, (int, np.integer, float, np.floating)) and not isinstance(
        cutoff_year, (bool, np.bool_))
    if not ok or not np.isfinite(cutoff_year) or cutoff_year != int(cutoff_year):
        raise ValueError(f"cutoff_year must be an integral season, got {cutoff_year!r}")
    return int(cutoff_year)


def fit(history, cutoff_year):
    """Fit P(attempt | attempt or hold) on classified rows with year < cutoff_year.

    Rows of cutoff_year and later are dropped before any validation, support or prior, so
    future labels cannot change the model. Raises ValueError on a non-integral cutoff_year,
    missing columns, a missing or non-integer year, duplicate training D keys, attempt_y outside
    {0, 1} or invalid outs/slot. Training rows whose explicit context (origin, mask, s, period,
    inning, whichever columns are present) is outside the lone-third regulation scope are
    excluded before support and counted in `out_of_scope` (and in `excluded`, which also counts
    rows at or after the cutoff). Returns a dict with the global Jeffreys mean, pooled `outs` (3,)
    and `role` (3, 4) arrays, `support` (n and attempts per outs x role cell), sample counts,
    `positives` and `negatives` (training attempts and holds) and `status`: "supported" when both
    classes are present, else "no_training", "no_holds" or "no_attempts". `supported` is True
    only for "supported"; predict() falls back to the baseline otherwise.
    """
    cutoff_year = _cutoff(cutoff_year)
    missing = [c for c in D + ["year", "outs", "slot", "attempt_y"] if c not in history.columns]
    if missing:
        raise ValueError(f"Missing history columns {missing}")
    year = _number(history["year"], "year")
    if not _integer(year).all():
        raise ValueError("Missing or non-integer year")
    train = history.loc[year < cutoff_year].reset_index(drop=True)
    if train[D].isna().to_numpy().any() or train[D].duplicated().any():
        raise ValueError("Missing or duplicate training D keys")
    y = _number(train["attempt_y"], "attempt_y")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("attempt_y must be 0 or 1")
    outs, role = _context(train, "history")
    # Labeled rows outside the lone-third regulation scope never count toward support.
    scope = _in_scope(train, outs)
    out_of_scope = int((~scope).sum())
    y, outs, role = y[scope], outs[scope], role[scope]
    n = len(y)
    hits = float(y.sum())
    base = (hits + 0.5) / (n + 1)
    n_o = np.bincount(outs, minlength=3).astype(float)
    h_o = np.bincount(outs, y, minlength=3)
    p_o = (h_o + OUTS_STRENGTH * base) / (n_o + OUTS_STRENGTH)
    cell = outs * ROLES + role
    n_r = np.bincount(cell, minlength=3 * ROLES).reshape(3, ROLES).astype(float)
    h_r = np.bincount(cell, y, minlength=3 * ROLES).reshape(3, ROLES)
    p_r = (h_r + ROLE_STRENGTH * p_o[:, None]) / (n_r + ROLE_STRENGTH)
    grid = np.indices((3, ROLES)).reshape(2, -1)
    support = pd.DataFrame(
        dict(outs=grid[0], role=grid[1], n=n_r.ravel().astype(int),
             attempts=h_r.ravel().astype(int), p=p_r.ravel(),
             outs_n=n_o[grid[0]].astype(int), outs_p=p_o[grid[0]])
    )
    positives, negatives = int(hits), n - int(hits)
    if n == 0:
        status = "no_training"
    elif negatives == 0:
        status = "no_holds"
    elif positives == 0:
        status = "no_attempts"
    else:
        status = "supported"
    return dict(cutoff_year=cutoff_year, n=n, attempts=positives, excluded=len(history) - n,
                out_of_scope=out_of_scope, positives=positives, negatives=negatives,
                status=status, supported=status == "supported", global_p=base, outs=p_o, role=p_r,
                support=support)


def predict(model, query, baseline, enabled=False):
    """P(attempt | attempt or hold) per query row as a float64 vector in query order.

    With enabled=False, or a model whose status is not "supported" (no training rows, or no
    attempts or no holds before the cutoff), the baseline (scalar or one value per row) is
    returned unchanged. Otherwise outs and slot select the pooled (outs, role) cell. A row
    whose explicit context (origin, mask, s, period, inning, whichever columns are present) is
    outside the lone-third regulation scope, or missing, keeps its own baseline value, so a
    mixed batch moves only the supported rows. Labels in the query are ignored; the query is
    not modified. With enabled=True invalid outs/slot and non-numeric context raise, including
    on the fallback path.
    """
    base = np.asarray(baseline, dtype=np.float64)
    if base.ndim == 0:
        base = np.full(len(query), base, dtype=np.float64)
    elif base.shape != (len(query),):
        raise ValueError("Baseline must be a scalar or one value per query row")
    else:
        base = base.copy()
    if not enabled:
        return base
    # An enabled call validates the query even when the model falls back, so an invalid query
    # is never mistaken for a valid sparse fallback.
    outs, role = _context(query, "query")
    scope = _in_scope(query, outs)
    if not model["supported"]:
        return base
    base[scope] = model["role"][outs[scope], role[scope]]
    return base


def redistribute(attempt_p, success_p, other_p):
    """(n, 4) masses ordered other, hold, failure, success.

    other is kept; the remainder 1 - other splits into hold (1 - a), failure a (1 - q) and
    success a q. Inputs broadcast to one dimension and must be finite probabilities.
    """
    a, q, o = np.broadcast_arrays(*(np.atleast_1d(np.asarray(x, dtype=np.float64))
                                    for x in (attempt_p, success_p, other_p)))
    if a.ndim != 1:
        raise ValueError("Probabilities must be scalars or one-dimensional")
    for x in (a, q, o):
        if not (np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all()):
            raise ValueError("Probabilities must lie in [0, 1]")
    rest = 1.0 - o
    return np.column_stack([o, rest * (1 - a), rest * a * (1 - q), rest * a * q])
