"""Joint runner, batter, pitcher and defense effects on classified runner resolutions.

Offline event experiment, never a match feature. For each origin base (1-3) a logistic model of
success among classified resolutions (advance or score = 1, out or wound = 0) starts from an
outs x batting slot context and adds batter, runner, pitcher and defense (opp) random intercepts
one at a time. All terms share one likelihood.

Estimation is MAP, not a posterior approximation: L-BFGS-B on the mean penalized negative log
likelihood with an analytic gradient. Priors are independent Gaussians with the fixed scales in
SCALES (logit units). A fit that misses the gradient tolerance raises ValueError. `sd` reports a
diagonal Laplace curvature, 1/sqrt(H_jj), which ignores posterior correlation (notably between
pitcher and defense) and is descriptive only.

Identifiability: after the fit every block (context and each field) is centred on its training
row-weighted mean and the shift moves to the intercept. Training predictions do not change.
An unseen context or player then gets zero, the exposure-weighted average training level. The
data cannot separate effects that always co-occur. A pitcher who only throws for one team is
split from that defense purely by the prior variances (MAP ratio s_p^2 / (s_p^2 + s_d^2)), so
only their sum is identified. The same holds for a runner who is always followed by one batter.
Effects are associations with classified success, including tactics and selection into
attempts, not causal speed or arm strength.
"""
from argparse import ArgumentParser
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit
from .metrics import binary

FIELDS = ["batter", "runner", "pitcher", "opp"]
# Cumulative joint models. "Defense" contains all four fields.
MODELS = ["Context", "Batter", "Runner", "Pitcher", "Defense"]
# Fixed prior standard deviations on the logit scale.
INTERCEPT = 5.0
SCALES = dict(ctx=1.0, batter=0.25, runner=0.35, pitcher=0.2, opp=0.2)
YEARS = [2023, 2024, 2025, 2026]
GTOL = 1e-6
MAXITER = 5000
COLUMNS = ["year", "game_id", "origin", "outs", "slot", "ctx", *FIELDS, "outcome"]
# runner_outcomes.link() columns used by adapt.
KEYS = ["game_id", "period", "inning", "turn", "appearance"]
ROW = KEYS + ["origin"]
EXPORT = KEYS + ["origin", "runner", "resolution", "quarantined", "isolated", "linked"]
EXPORT += ["year", "outs", "slot", "pitcher", "opp", "usable"]
LABELS = dict(advance=1, score=1, out=0, wound=0, hold=None, unresolved=None)
# Exclusion checks in sequential order. "kept" rows pass all of them.
REASONS = ["not_linked", "not_usable", "multi_runner", "quarantined", "flagged", "unresolved"]
REASONS += ["hold", "batter_mismatch", "missing_id", "invalid_context"]
# Columns of runner_outcomes 53b3f4b and 9666902 (RECORD, JOIN, link). marker, kunnari,
# evidence and batters are audit columns: a verified kunnari is an accepted play, and
# contradicted kunnari evidence or a batter change already quarantines the record. Any other
# column whose name matches FLAG is an unknown quarantine or ambiguity flag: a set value
# excludes the row as "flagged".
KNOWN = set(EXPORT) | {"sequence", "batter", "outs_start", "start_mask", "attempt", "dest"}
KNOWN |= {"reason", "evidence", "labels", "third_out", "unaligned", "marker", "kunnari"}
KNOWN |= {"batters", "state_batter", "date", "team", "offense", "home", "s", "t", "runs"}
KNOWN |= {"made", "mask"}
# Trailing-skip normalization audit of runner_outcomes (round 3): `skips` (int8) trimmed skip
# plays and `normalized` (bool) = skips > 0. A normalized record passed every other check.
KNOWN |= {"skips", "normalized"}
# Label classes of the comparison report: classified success / failure and the unclassified rest.
CLASSES = ["success", "failure", "hold", "unresolved", "absent"]
# Test sets of the eligibility design (see `eligibility`).
SHIFT_KEYS = ["year", "origin", "status", "reason", "detail", "normalized"]
TESTS = ["common", "export", "other", "only_export", "only_other", "recovered"]
# Appearance-level kunnari evidence reported (overlapping only) in the funnel.
EVIDENCE = ["unaligned", "contradicted"]
FLAG = re.compile(r"quarantin|ambig|flag|conflict|suspect|chang|mismatch|attribut|kunnari|warn")


def flags(records):
    """Boolean frame of set unknown flags: True, nonzero or a non-empty string other than
    false/0/none. Columns are the unknown export columns whose names match FLAG."""
    out = {}
    for c in records.columns:
        if c in KNOWN or not FLAG.search(str(c)):
            continue
        v = records[c]
        if pd.api.types.is_bool_dtype(v) or pd.api.types.is_numeric_dtype(v):
            out[c] = pd.to_numeric(v, errors="coerce").fillna(0).ne(0)
        else:
            text = v.fillna("").astype(str).str.strip().str.lower()
            out[c] = ~text.isin(["", "false", "0", "none", "nan", "<na>"])
    return pd.DataFrame(out, index=records.index, dtype=bool)


def screen(records):
    """Validate an export and evaluate every exclusion check on every row.

    Returns (records with a fresh index, failures: boolean DataFrame with one column per REASONS
    entry, unknown flags from `flags`, batter ids, outs, slot). A labelled row (advance, score,
    out, wound) with a non-empty `reason`, or any row whose appearance has more than one batter
    ID (`batters` > 1), also counts as flagged; runner_outcomes quarantines both itself.
    """
    missing = [c for c in EXPORT if c not in records.columns]
    if missing or not {"state_batter", "batter"} & set(records.columns):
        raise ValueError(f"Missing export columns {missing or ['state_batter']}")
    r = records.reset_index(drop=True)
    unknown = set(r.resolution.dropna()) - set(LABELS)
    if unknown or r.resolution.isna().any():
        raise ValueError(f"Unknown resolutions {sorted(map(str, unknown))}")
    if r.duplicated(ROW).any():
        raise ValueError("Duplicate runner records")
    state = r["state_batter"] if "state_batter" in r else r["batter"]
    replay = r["batter"] if "batter" in r else state
    batter = state.astype("Float64").fillna(replay.astype("Float64"))
    ids = pd.DataFrame(dict(batter=batter, runner=r.runner, pitcher=r.pitcher, opp=r.opp))
    outs, slot = pd.to_numeric(r.outs, errors="coerce"), pd.to_numeric(r.slot, errors="coerce")
    flag = lambda c: r[c].fillna(False).astype(bool).to_numpy()
    extra = flags(r)
    labelled = r.resolution.map(LABELS).notna()
    if "reason" in r:
        text = r["reason"].fillna("").astype(str).str.strip()
        extra["reason"] = labelled & text.ne("")
    if "batters" in r:
        extra["batters"] = pd.to_numeric(r["batters"], errors="coerce").fillna(0).gt(1)
    mismatch = state.notna() & replay.notna() & state.astype("Float64").ne(replay.astype("Float64"))
    valid = outs.isin([0, 1, 2]) & slot.isin(range(1, 13)) & r.origin.isin([1, 2, 3])
    failures = pd.DataFrame(
        dict(
            not_linked=~flag("linked"),
            not_usable=~flag("usable"),
            multi_runner=~flag("isolated"),
            quarantined=flag("quarantined"),
            flagged=extra.any(axis=1).to_numpy(bool),
            unresolved=r.resolution.eq("unresolved").to_numpy(),
            hold=r.resolution.eq("hold").to_numpy(),
            batter_mismatch=mismatch.fillna(False).to_numpy(bool),
            missing_id=ids.isna().any(axis=1).to_numpy(),
            invalid_context=~valid.to_numpy(),
        ),
        index=r.index,
    )
    return r, failures[REASONS], extra, ids, outs, slot


def first_failure(failures):
    """The first failing check per row in REASONS order, else "kept"."""
    return np.select([failures[c].to_numpy() for c in REASONS], REASONS, "kept")


def reasons(records):
    """Per-record eligibility: ROW keys, year and the first failing reason (or "kept")."""
    r, failures, *_ = screen(records)
    return r[ROW + ["year"]].assign(reason=first_failure(failures))


def adapt(records):
    """Map runner_outcomes.link() rows to the joint frame. Returns (frame, exclusions).

    Keeps linked, usable, isolated, unquarantined, unflagged advance/score (1) and out/wound (0)
    rows. The batter is `state_batter` (states.parquet), checked against the replay `batter`.
    Extra columns are ignored unless they are unknown flags (see `flags`). Exclusions are
    counted by year, origin and the first failing reason in REASONS order. `kept` counts the
    rows returned.
    """
    r, failures, _, ids, outs, slot = screen(records)
    reason = first_failure(failures)
    exclusions = (
        r[["year", "origin"]]
        .assign(reason=reason)
        .groupby(["year", "origin", "reason"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
    )
    keep = reason == "kept"
    a = r.loc[keep, KEYS + ["year", "origin"]].copy()
    a["outs"], a["slot"] = outs[keep].astype(int), slot[keep].astype(int)
    a["ctx"] = a.outs * 12 + a.slot - 1
    for c in FIELDS:
        v = ids.loc[keep, c]
        a[c] = v.astype("int64") if c != "opp" and pd.api.types.is_numeric_dtype(v) else v
    a["year"] = a.year.astype(int)
    a["origin"] = a.origin.astype(int)
    a["outcome"] = r.resolution[keep].map(LABELS).astype(int)
    return a[COLUMNS + KEYS[1:]].reset_index(drop=True), exclusions


def funnel(records):
    """Eligibility funnel by year and origin. Long table with columns year, origin, step,
    sequential, overlapping, remaining.

    Steps are "total", each REASONS check in order, then "kept". `sequential` counts rows removed
    at that step after all earlier ones, so the steps sum to total. `overlapping` counts rows
    failing that check regardless of order. `remaining` is what is left after the step.
    Breakdown rows (overlapping only, sequential NaN) follow their step: "flagged:<column>" per
    unknown flag, "quarantined:<reason>" and "unresolved:<reason>" per export `reason`, and
    after "kept", "evidence:<value>" counts all rows (any step) whose appearance has unaligned
    or contradicted kunnari evidence.
    """
    r, failures, extra, *_ = screen(records)
    first = pd.Series(first_failure(failures), index=r.index)
    why = r["reason"].fillna("").astype(str) if "reason" in r else None
    detail = {"flagged": {f: extra[f] for f in extra.columns}}
    for c in ["quarantined", "unresolved"]:
        if why is not None:
            hit = why[failures[c]]
            detail[c] = {v or "none": failures[c] & why.eq(v) for v in sorted(hit.unique())}
    if "evidence" in r:
        detail["kept"] = {v: r["evidence"].eq(v) for v in EVIDENCE}
    rows = []
    for (year, origin), g in r.groupby(["year", "origin"], dropna=False, sort=True):
        left, at = len(g), dict(year=year, origin=origin)
        rows.append(dict(at, step="total", sequential=left, overlapping=left, remaining=left))
        for c in [*REASONS, "kept"]:
            if c == "kept":
                n = over = left
            else:
                n = int((first[g.index] == c).sum())
                left -= n
                over = int(failures.loc[g.index, c].sum())
            rows.append(dict(at, step=c, sequential=n, overlapping=over, remaining=left))
            prefix = "evidence" if c == "kept" else c
            for k, mask in detail.get(c, {}).items():
                over = int(mask[g.index].sum())
                rows.append(dict(at, step=f"{prefix}:{k}", sequential=np.nan, overlapping=over))
    columns = ["year", "origin", "step", "sequential", "overlapping", "remaining"]
    return pd.DataFrame(rows, columns=columns)


def _normal(a, b, columns=ROW):
    """Copies of the given (default ROW key) columns of a and b with comparable dtypes."""
    a, b = a[columns].copy(), b[columns].copy()
    for c in columns:
        x, y = pd.to_numeric(a[c], errors="coerce"), pd.to_numeric(b[c], errors="coerce")
        if x.notna().eq(a[c].notna()).all() and y.notna().eq(b[c].notna()).all():
            a[c], b[c] = x.astype(float), y.astype(float)
        else:
            a[c], b[c] = a[c].astype(str), b[c].astype(str)
    return a, b


def common(frame, other):
    """Restrict an adapted frame to the rows also present in `other`, keyed by ROW.

    `other` is a second adapted frame (e.g. the same archive before a runner_outcomes change) or
    any key list with the ROW columns. Returns (restricted frame, report). The report has one
    row per year and origin: export (rows in frame), other, common, only_export (rows in frame
    but not in other) and only_other; with --export AFTER and other BEFORE, only_export rows
    enter and only_other rows leave. When other carries them, outcome_changed and
    batter_id_changed count common rows whose label or batter ID differs.
    """
    if other[ROW].duplicated().any():
        raise ValueError("Duplicate keys in the comparison rows")
    a, b = _normal(frame, other)
    a["_a"], b["_b"] = np.arange(len(a)), np.arange(len(b))
    z = a.merge(b, on=ROW, how="outer", validate="1:1")
    ia, ib = z["_a"], z["_b"]
    year = pd.Series(np.nan, index=z.index)
    year[ia.notna()] = frame.year.to_numpy()[ia[ia.notna()].astype(int)]
    if "year" in other:
        miss = year.isna() & ib.notna()
        year[miss] = pd.to_numeric(other.year, errors="coerce").to_numpy()[ib[miss].astype(int)]
    both = ia.notna() & ib.notna()
    z = z.assign(
        year=year,
        export=ia.notna(),
        other=ib.notna(),
        common=both,
        only_export=ia.notna() & ib.isna(),
        only_other=ia.isna() & ib.notna(),
    )
    counts = ["export", "other", "common", "only_export", "only_other"]
    for c, name in [("outcome", "outcome_changed"), ("batter", "batter_id_changed")]:
        if c in other and c in frame:
            x, y = _normal(frame.assign(_v=frame[c]), other.assign(_v=other[c]), ["_v"])
            x = x._v.to_numpy()[ia[both].astype(int)]
            y = y._v.to_numpy()[ib[both].astype(int)]
            z[name] = False
            z.loc[both, name] = x != y
            counts.append(name)
    report = z.groupby(["year", "origin"], dropna=False)[counts].sum().astype(int).reset_index()
    report["year"] = report.year.astype("Int64")
    kept = np.sort(ia[both].astype(int).to_numpy())
    return frame.iloc[kept].reset_index(drop=True), report


def transitions(records, other):
    """Reason before and after for every record in either export, keyed by ROW. Columns year,
    origin, reason_export, reason_other, n; "absent" marks a record missing from one side."""
    x, y = reasons(records), reasons(other)
    a, b = _normal(x, y)
    a["reason_export"], b["reason_other"] = x.reason.to_numpy(), y.reason.to_numpy()
    a["year"], b["year_other"] = x.year.to_numpy(), y.year.to_numpy()
    z = a.merge(b, on=ROW, how="outer", validate="1:1")
    z["year"] = z.year.fillna(z.year_other)
    z[["reason_export", "reason_other"]] = z[["reason_export", "reason_other"]].fillna("absent")
    by = ["year", "origin", "reason_export", "reason_other"]
    return z.groupby(by, dropna=False).size().rename("n").reset_index()


def _states(records):
    """Per record: ROW, year, adapter reason, export `reason` text (detail), label class and
    `normalized` (False without the column)."""
    r, failures, *_ = screen(records)
    detail = r["reason"].fillna("").astype(str).str.strip() if "reason" in r else ""
    norm = r["normalized"].fillna(False).astype(bool) if "normalized" in r else False
    cls = r.resolution.map(dict(LABELS, hold="hold", unresolved="unresolved"))
    cls = cls.replace({1: "success", 0: "failure"})
    detail = pd.Series(detail, index=r.index).replace("", "none")
    return r[ROW + ["year"]].assign(
        reason=first_failure(failures), detail=detail, label=cls, normalized=norm
    )


def shifts(records, other):
    """Gained and lost eligible records with success rates, keyed by ROW.

    With --export AFTER and other BEFORE: status is retained (eligible in both), gained (only in
    export), lost (only in other) or neither. `reason` and `detail` (export `reason` text, "none"
    if empty) are taken from the side that excludes the record ("kept" for retained, "absent" if
    the record is missing there). `normalized` comes from the export, else from other. One row per
    year, origin, status, reason, detail, normalized with n and, for each export, label counts
    `<side>_<class>` over CLASSES (success = advance/score, failure = out/wound, hold,
    unresolved, absent = no record), which sum to n, and `<side>_rate` = success / (success +
    failure), NaN without classified rows. `success`, `failure` and `rate` count the label that
    made the record eligible: the export label for retained and gained, the prior (other) label
    for lost; zero and NaN for neither. Counts sum over groups; aggregate with `summary`.
    """
    x, y = _states(records), _states(other)
    a, b = _normal(x, y)
    cols = ["year", "reason", "detail", "label", "normalized"]
    a = a.assign(**{f"{c}_export": x[c].to_numpy() for c in cols})
    b = b.assign(**{f"{c}_other": y[c].to_numpy() for c in cols})
    z = a.merge(b, on=ROW, how="outer", validate="1:1")
    kx, ky = z.reason_export.eq("kept"), z.reason_other.eq("kept")
    status = np.select([kx & ky, kx & ~ky, ~kx & ky], ["retained", "gained", "lost"], "neither")
    # The side whose reason explains the status: other for gained (and for neither if the
    # record is missing from the export), else the export.
    side = (status == "gained") | ((status == "neither") & z.reason_export.isna())
    pick = lambda c: z[f"{c}_other"].where(side, z[f"{c}_export"])
    out = pd.DataFrame(
        dict(
            year=z.year_export.fillna(z.year_other),
            origin=z.origin,
            status=status,
            reason=pick("reason").fillna("absent"),
            detail=pick("detail").fillna("none").where(status != "retained", "none"),
            normalized=z.normalized_export.fillna(z.normalized_other).astype(bool),
        )
    )
    for s in ["export", "other"]:
        label = z[f"label_{s}"].fillna("absent")
        for c in CLASSES:
            out[f"{s}_{c}"] = label.eq(c).astype(int)
    # Eligible-side label: the prior (other) label for lost records, none for neither.
    for c in ["success", "failure"]:
        out[c] = out[f"export_{c}"].where(status != "lost", out[f"other_{c}"])
        out[c] = out[c].where(status != "neither", 0)
    by = SHIFT_KEYS
    g = out.assign(n=1).groupby(by, dropna=False).sum().reset_index()
    g["year"] = g.year.astype("Int64")
    if pd.api.types.is_float_dtype(g.origin):
        g["origin"] = g.origin.astype("Int64")
    counts = [f"{s}_{c}" for s in ["export", "other"] for c in CLASSES]
    return _rates(g[by + ["n", *counts, "success", "failure"]].copy())


def _rates(table):
    rate = lambda s, f: (s / (s + f)).where(s + f > 0)
    for s in ["export", "other"]:
        table[f"{s}_rate"] = rate(table[f"{s}_success"], table[f"{s}_failure"])
    table["rate"] = rate(table.success, table.failure)
    return table


def summary(table, by=("status",)):
    """Sum a `shifts` table over the given columns (e.g. ["year", "status"] or ["origin",
    "status", "reason"]) and recompute the rates from the summed counts."""
    by = list(by)
    counts = [c for c in table.columns if c not in SHIFT_KEYS and not c.endswith("rate")]
    return _rates(table.groupby(by, dropna=False)[counts].sum()).reset_index()


def design(frame, levels):
    """Sparse one-hot design: intercept, then each block. Unseen levels get an all-zero row."""
    n = len(frame)
    rows, cols, offset = [np.arange(n)], [np.zeros(n, int)], 1
    for key, index in levels.items():
        ix = index.get_indexer(frame[key].to_numpy())
        seen = ix >= 0
        rows.append(np.flatnonzero(seen))
        cols.append(offset + ix[seen])
        offset += len(index)
    r, c = np.concatenate(rows), np.concatenate(cols)
    return sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, offset))


def fit(train, fields=FIELDS, scales=None, maxiter=MAXITER, strict=True):
    """MAP fit of context plus the given random-intercept fields in one likelihood.

    Returns a dict with intercept, coef / sd / count Series per block ("ctx" and each field),
    the convergence diagnostics and the training size. Raises ValueError without history or,
    when strict, if the projected gradient norm misses GTOL.
    """
    if train.empty:
        raise ValueError("No training history")
    scales = {**SCALES, **(scales or {})}
    blocks = ["ctx", *fields]
    levels = {k: pd.Index(pd.unique(train[k])).sort_values() for k in blocks}
    x = design(train, levels)
    y = train.outcome.to_numpy(float)
    n = len(y)
    precision = np.concatenate(
        [[INTERCEPT ** -2.0]] + [np.full(len(levels[k]), scales[k] ** -2.0) for k in blocks]
    )

    def objective(w):
        eta = x @ w
        loss = (np.logaddexp(0, eta) - y * eta).sum() + 0.5 * (precision * w * w).sum()
        return loss / n, (x.T @ (expit(eta) - y) + precision * w) / n

    start = np.zeros(x.shape[1])
    start[0] = logit((y.sum() + 0.5) / (n + 1))
    res = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=maxiter, maxfun=2 * maxiter, ftol=1e-15, gtol=GTOL),
    )
    grad = float(np.abs(objective(res.x)[1]).max())
    converged = grad <= 10 * GTOL
    if strict and not converged:
        raise ValueError(f"MAP fit did not converge: {res.message}, gradient {grad:.2e}")
    w = res.x
    p = expit(x @ w)
    sd = 1 / np.sqrt(x.T @ (p * (1 - p)) + precision)
    model = dict(fields=list(fields), intercept=float(w[0]), coef={}, sd={}, count={})
    offset = 1
    for k in blocks:
        m = len(levels[k])
        count = np.bincount(levels[k].get_indexer(train[k].to_numpy()), minlength=m)
        coef = w[offset : offset + m]
        shift = float(count @ coef / n)
        model["intercept"] += shift
        model["coef"][k] = pd.Series(coef - shift, index=levels[k])
        model["sd"][k] = pd.Series(sd[offset : offset + m], index=levels[k])
        model["count"][k] = pd.Series(count, index=levels[k])
        offset += m
    model.update(
        n=n,
        converged=converged,
        gradient=grad,
        iterations=int(res.nit),
        objective=float(res.fun),
        message=str(res.message),
    )
    return model


def predict(model, frame):
    """Success probabilities. Unseen contexts and players contribute zero."""
    eta = np.full(len(frame), model["intercept"])
    for k, coef in model["coef"].items():
        eta += coef.reindex(frame[k].to_numpy()).fillna(0).to_numpy()
    return expit(eta)


def unseen(model, frame):
    """Fraction of rows per block whose level had no training rows."""
    return {k: float((~frame[k].isin(c.index)).mean()) for k, c in model["coef"].items()}


def marginal(train):
    """Separate marginal batter, runner and pitcher effects exactly as in matchups.fit.

    Context is the smoothed outs x slot rate with two pseudo-observations at the pooled rate.
    Each field is estimated alone against that background, so the sum double-counts shared
    variation; this is the comparison the brief asks for, not a joint model.
    """
    from .matchups import fit as separate

    a = train.assign(advanced=train.outcome)
    effects, scales = separate(a)
    x, y = a.ctx.to_numpy(), a.advanced.to_numpy()
    p = (np.bincount(x, weights=y, minlength=36) + 2 * y.mean()) / (
        np.bincount(x, minlength=36) + 2
    )
    coef = {"ctx": pd.Series(logit(p))}
    coef.update(zip(["batter", "runner", "pitcher"], effects))
    return dict(intercept=0.0, coef=coef, scales=scales)


def forecast(frame, year, origin, fields=FIELDS, scales=None, compare=True):
    """Fit on origin rows strictly before year and predict that year's rows.

    Returns (test rows with one probability column per model, fit diagnostics, unseen rates,
    joint effects of the full model). Raises ValueError without history.
    """
    rows = frame[frame.origin == origin]
    train, test = rows[rows.year < year], rows[rows.year == year].copy()
    fits, effects = [], None
    for k in range(len(fields) + 1):
        name = MODELS[k] if fields == FIELDS else "+".join(["Context", *fields[:k]])
        model = fit(train, fields[:k], scales)
        test[name] = predict(model, test)
        fits.append(
            dict(
                year=year,
                origin=origin,
                model=name,
                n=model["n"],
                iterations=model["iterations"],
                gradient=model["gradient"],
                converged=model["converged"],
                objective=model["objective"],
                intercept=model["intercept"],
                **{f"{c}_levels": len(model["coef"][c]) for c in fields[:k]},
                **{f"{c}_spread": float(model["coef"][c].std(ddof=0)) for c in fields[:k]},
            )
        )
        if k == len(fields):
            rates = dict(year=year, origin=origin, train=len(train), test=len(test))
            rates.update({f"unseen_{c}": v for c, v in unseen(model, test).items()})
            effects = pd.concat(
                [
                    pd.DataFrame(
                        dict(
                            field=c,
                            id=model["coef"][c].index,
                            effect=model["coef"][c].to_numpy(),
                            sd=model["sd"][c].to_numpy(),
                            n=model["count"][c].to_numpy(),
                        )
                    )
                    for c in model["coef"]
                ]
            ).assign(year=year, origin=origin)
    if compare:
        test["Marginal"] = predict(marginal(train), test)
    return test, fits, rates, effects


def score(y, p, bins=10):
    """metrics.binary plus counts. Empty samples give NaN; one-class samples give NaN AUC."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if not len(y):
        return dict(n=0, positives=0, log_loss=np.nan, brier=np.nan, auc=np.nan), None
    row, curve = binary(y, p, bins)
    return dict(positives=int(y.sum()), **row), curve


def evaluate(frame, years=YEARS, fields=FIELDS, scales=None, bins=10, compare=True):
    """Score identical eligible folds per origin and year, plus a pooled "all" row.

    Every model in a fold is scored on the same test rows. A fold without history is listed
    in `skipped` and contributes to no model. Returns a dict of DataFrames: metrics,
    calibration, fits, coverage, effects, skipped.
    """
    metrics, curves, fits, coverage, effects, skipped = [], [], [], [], [], []
    for origin in sorted(frame.origin.unique()):
        pooled = []
        for year in years:
            rows = frame[(frame.origin == origin) & (frame.year == year)]
            if rows.empty:
                continue
            if not ((frame.origin == origin) & (frame.year < year)).any():
                skipped.append(dict(year=year, origin=origin, n=len(rows), reason="no_history"))
                continue
            test, f, rates, e = forecast(frame, year, origin, fields, scales, compare)
            fits += f
            coverage.append(rates)
            effects.append(e)
            pooled.append(test.assign(fold=year))
        if not pooled:
            continue
        both = pd.concat(pooled)
        names = [c for c in both.columns if c not in frame.columns and c != "fold"]
        for year, g in [*both.groupby("fold"), ("all", both)]:
            for name in names:
                row, curve = score(g.outcome, g[name], bins)
                metrics.append(dict(year=year, origin=origin, model=name, **row))
                if curve is not None:
                    curves.append(curve.assign(year=year, origin=origin, model=name))
    tables = dict(metrics=metrics, fits=fits, coverage=coverage)
    result = {k: pd.DataFrame(v) for k, v in tables.items()}
    result["calibration"] = pd.concat(curves) if curves else pd.DataFrame()
    result["effects"] = pd.concat(effects) if effects else pd.DataFrame()
    result["skipped"] = pd.DataFrame(skipped, columns=["year", "origin", "n", "reason"])
    return result


def _member(frame, keys):
    """Boolean array: rows of frame whose ROW key occurs in keys."""
    if keys is None or not len(keys) or frame.empty:
        return np.zeros(len(frame), bool)
    a, b = _normal(frame, keys)
    return pd.MultiIndex.from_frame(a).isin(pd.MultiIndex.from_frame(b))


def eligibility(frame, other, years=YEARS, fields=FIELDS, scales=None, recovered=None, bins=10):
    """Separate the effect of training eligibility from that of evaluation eligibility.

    frame and other are two adapted exports (with --export AFTER, other BEFORE). For each origin
    and fold year, the Context and full models are fitted on frame's earlier rows (train
    "export") and on other's earlier rows (train "other"), and both fits score every test set
    (TESTS) of that fold: common (keys eligible in both with the same outcome; frame's row),
    export, other, only_export, only_other, and recovered (frame rows in only_export or whose
    key is in `recovered`, e.g. records with `normalized`). A fold is used only when both
    training sets have history, so both fits always score identical rows. Train effect: compare
    trains on one test set; evaluation effect: compare test sets under one train.

    Returns (metrics, skipped). metrics: year (fold or "all"), origin, train, test, model,
    train_n (rows fitted; summed over folds for "all") and the `score` columns; empty test sets
    have n = 0 and NaN metrics. skipped: year, origin, export, other (history rows), reason.
    """
    a, b = _normal(frame, other)
    b = b.assign(_y=other.outcome.to_numpy())
    m = a.merge(b, on=ROW, how="left", validate="1:1")
    in_other = m._y.notna().to_numpy()
    same = in_other & (m._y.to_numpy() == frame.outcome.to_numpy())
    in_frame = _member(other, frame)
    sets = dict(
        common=frame[same],
        export=frame,
        other=other,
        only_export=frame[~in_other],
        only_other=other[~in_frame],
        recovered=frame[~in_other | _member(frame, recovered)],
    )
    full = MODELS[len(fields)] if list(fields) == FIELDS else "+".join(["Context", *fields])
    models = [("Context", []), (full, list(fields))]
    trains = dict(export=frame, other=other)
    rows, skipped, pooled = [], [], {}
    for origin in sorted(set(frame.origin) | set(other.origin)):
        for year in years:
            hist = {k: t[(t.origin == origin) & (t.year < year)] for k, t in trains.items()}
            if any(h.empty for h in hist.values()):
                n = {k: len(h) for k, h in hist.items()}
                skipped.append(dict(year=year, origin=origin, **n, reason="no_history"))
                continue
            for train, h in hist.items():
                for name, f in models:
                    model = fit(h, f, scales)
                    for test, t in sets.items():
                        t = t[(t.origin == origin) & (t.year == year)]
                        key = (origin, train, test, name)
                        p = predict(model, t)
                        y = t.outcome.to_numpy()
                        rows.append((year, *key, len(h), y, p))
                        old = pooled.get(key, (0, [], []))
                        pooled[key] = (old[0] + len(h), old[1] + [y], old[2] + [p])
    for (origin, train, test, name), (n, y, p) in pooled.items():
        rows.append(("all", origin, train, test, name, n, np.concatenate(y), np.concatenate(p)))
    out = []
    for year, origin, train, test, name, n, y, p in rows:
        head = dict(year=year, origin=origin, train=train, test=test, model=name, train_n=n)
        out.append(dict(head, **score(y, p, bins)[0]))
    skipped = pd.DataFrame(skipped, columns=["year", "origin", "export", "other", "reason"])
    return pd.DataFrame(out), skipped


def read(path):
    """A parquet or CSV table."""
    path = Path(path)
    return pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)


def main(argv=None):
    """Offline run on a local runner_outcomes export (outcomes.parquet). No replay reads."""
    parser = ArgumentParser()
    parser.add_argument("--export", required=True, help="RunnerOutcomes_<stamp>/outcomes.parquet")
    parser.add_argument("--first", type=int, default=YEARS[0])
    parser.add_argument("--last", type=int, default=YEARS[-1])
    parser.add_argument("--out", help="Plain output folder instead of a research snapshot")
    parser.add_argument("--no-marginal", action="store_true")
    parser.add_argument(
        "--common-with",
        help="Second export, or a parquet/CSV key list with game_id, period, inning, turn, "
        "appearance, origin: score only the eligible rows present in both",
    )
    parser.add_argument(
        "--no-design",
        action="store_true",
        help="With a second export: skip the training x evaluation eligibility design",
    )
    args = parser.parse_args(argv)
    years = range(args.first, args.last + 1)
    records = pd.read_parquet(args.export)
    frame, exclusions = adapt(records)
    extra = dict(exclusions=exclusions, funnel=funnel(records))
    if args.common_with:
        other = read(args.common_with)
        if "resolution" in other:
            extra["transitions"] = transitions(records, other)
            extra["shifts"] = shifts(records, other)
            prior = adapt(other)[0]
            recovered = None
            if "normalized" in records:
                recovered = records.loc[records["normalized"].fillna(False).astype(bool), ROW]
            if not args.no_design:
                extra["design"], extra["design_skipped"] = eligibility(
                    frame, prior, years, recovered=recovered
                )
            other = prior
        frame, extra["common"] = common(frame, other)
    result = evaluate(frame, years, compare=not args.no_marginal)
    result.update(extra)
    if args.out:
        folder = Path(args.out)
        folder.mkdir(parents=True, exist_ok=True)
        for name, table in result.items():
            table.to_csv(folder / f"{name}.csv", index=False)
        return result
    from .common import Snapshot

    out = Snapshot("JointAdvance")
    out.source(Path(args.export))
    if args.common_with:
        out.source(Path(args.common_with))
    for name, table in result.items():
        out.write(name, table)
    m = result["metrics"]
    table = m[m.year.astype(str) == "all"].pivot(index="model", columns="origin", values="log_loss")
    scope = "Common eligible rows only.\n\n" if args.common_with else ""
    text = "# Joint runner advancement (MAP)\n\n" + scope + "Pooled log loss by origin\n\n"
    text += table.to_string() + "\n"
    if "shifts" in result:
        text += "\nEligibility shifts (rate of the eligible label; prior label for lost)\n\n"
        text += summary(result["shifts"]).to_string() + "\n"
    if "design" in result:
        d = result["design"]
        d = d[d.year.astype(str).eq("all") & d.model.ne("Context")]
        pivot = d.pivot_table(index=["origin", "test"], columns="train", values="log_loss")
        text += "\nFull-model pooled log loss by training eligibility (columns) and test set\n\n"
        text += pivot.to_string() + "\n"
    out.finish(
        text + "\nSuccess among classified resolutions. Exploratory, not a match feature.\n"
        "Provisional; restricting evaluation to retained cases selects on later events.\n"
    )
    return result


if __name__ == "__main__":
    main()
