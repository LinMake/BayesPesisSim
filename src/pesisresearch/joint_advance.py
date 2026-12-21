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
EXPORT = KEYS + ["origin", "runner", "resolution", "quarantined", "isolated", "linked"]
EXPORT += ["year", "outs", "slot", "pitcher", "opp", "usable"]
LABELS = dict(advance=1, score=1, out=0, wound=0, hold=None, unresolved=None)


def adapt(records):
    """Map runner_outcomes.link() rows to the joint frame. Returns (frame, exclusions).

    Keeps linked, usable, isolated, unquarantined advance/score (1) and out/wound (0) rows.
    The batter is `state_batter` (states.parquet), checked against the replay `batter`.
    Exclusions are counted by year, origin and the first failing reason, in this order:
    not_linked, not_usable, multi_runner, quarantined, unresolved, hold, batter_mismatch,
    missing_id, invalid_context. `kept` counts the rows returned.
    """
    missing = [c for c in EXPORT if c not in records.columns]
    if missing or not {"state_batter", "batter"} & set(records.columns):
        raise ValueError(f"Missing export columns {missing or ['state_batter']}")
    r = records.reset_index(drop=True)
    unknown = set(r.resolution.dropna()) - set(LABELS)
    if unknown or r.resolution.isna().any():
        raise ValueError(f"Unknown resolutions {sorted(map(str, unknown))}")
    if r.duplicated(KEYS + ["origin"]).any():
        raise ValueError("Duplicate runner records")
    state = r["state_batter"] if "state_batter" in r else r["batter"]
    replay = r["batter"] if "batter" in r else state
    batter = state.astype("Float64").fillna(replay.astype("Float64"))
    ids = pd.DataFrame(dict(batter=batter, runner=r.runner, pitcher=r.pitcher, opp=r.opp))
    outs, slot = pd.to_numeric(r.outs, errors="coerce"), pd.to_numeric(r.slot, errors="coerce")
    flag = lambda c: r[c].fillna(False).astype(bool).to_numpy()
    reason = np.select(
        [
            ~flag("linked"),
            ~flag("usable"),
            ~flag("isolated"),
            flag("quarantined"),
            r.resolution.eq("unresolved").to_numpy(),
            r.resolution.eq("hold").to_numpy(),
            (state.notna() & replay.notna() & state.astype("Float64").ne(replay.astype("Float64")))
            .fillna(False)
            .to_numpy(bool),
            ids.isna().any(axis=1).to_numpy(),
            ~(outs.isin([0, 1, 2]) & slot.isin(range(1, 13)) & r.origin.isin([1, 2, 3])).to_numpy(),
        ],
        [
            "not_linked",
            "not_usable",
            "multi_runner",
            "quarantined",
            "unresolved",
            "hold",
            "batter_mismatch",
            "missing_id",
            "invalid_context",
        ],
        "kept",
    )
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


def main(argv=None):
    """Offline run on a local runner_outcomes export (outcomes.parquet). No replay reads."""
    parser = ArgumentParser()
    parser.add_argument("--export", required=True, help="RunnerOutcomes_<stamp>/outcomes.parquet")
    parser.add_argument("--first", type=int, default=YEARS[0])
    parser.add_argument("--last", type=int, default=YEARS[-1])
    parser.add_argument("--out", help="Plain output folder instead of a research snapshot")
    parser.add_argument("--no-marginal", action="store_true")
    args = parser.parse_args(argv)
    records = pd.read_parquet(args.export)
    frame, exclusions = adapt(records)
    result = evaluate(
        frame, range(args.first, args.last + 1), compare=not args.no_marginal
    )
    result["exclusions"] = exclusions
    if args.out:
        folder = Path(args.out)
        folder.mkdir(parents=True, exist_ok=True)
        for name, table in result.items():
            table.to_csv(folder / f"{name}.csv", index=False)
        return result
    from .common import Snapshot

    out = Snapshot("JointAdvance")
    out.source(Path(args.export))
    for name, table in result.items():
        out.write(name, table)
    m = result["metrics"]
    table = m[m.year.astype(str) == "all"].pivot(index="model", columns="origin", values="log_loss")
    out.finish(
        "# Joint runner advancement (MAP)\n\nPooled log loss by origin\n\n"
        + table.to_string()
        + "\n\nSuccess among classified resolutions. Exploratory, not a match feature.\n"
    )
    return result


if __name__ == "__main__":
    main()
