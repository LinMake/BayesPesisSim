"""Offline context-dependent third-out comparisons on the #46 panel."""
import numpy as np
import pandas as pd

from . import joint_reply as jr
from . import reply_pooling as rp

CELL = ["band", "depth"]
MATCH = CELL + ["phase", "tier"]
METRICS = ("brier", "logloss", "third_brier", "third_logloss")
PAIRS = [("joint_30", "empty_30")]
for k in rp.STRENGTHS:
    PAIRS.extend([(f"depth_{k}", "empty_30"), (f"context_{k}", "empty_30"),
                  (f"context_{k}", "joint_30"), (f"context_{k}", f"depth_{k}")])


def _features(rows):
    x = rp._features(rows, True)
    left = rows.get("left", pd.Series(np.nan, index=rows.index))
    if not (left.isna() | left.isin(range(1, 13))).all():
        raise ValueError("Expected pre-play left in 1..12 or missing")
    x["depth"] = np.select([left.isna(), left.isin(range(1, 4)), left.isin(range(4, 7))],
                           ["unknown", "1-3", "4-6"], "7+")
    return x


def _vector(x, name):
    return x[[name + "_" + c for c in jr.CLASSES]].to_numpy(float)


def _fold(h, x):
    if not h.period.isin([0, 1]).all():
        raise ValueError("Require regulation history")
    labels = jr.classify(h)
    past = _features(h)
    past["hit"] = labels.outcome.eq("third_out")
    past = past[labels.reason.eq("") & past.depth.ne("unknown")]
    for name, rows in [("depth", past), ("fourth", past[past.inning.eq(3)])]:
        counts = rows.groupby(CELL).hit.agg(["size", "sum"])
        cols = [name+"_n", name+"_outs"]
        counts.columns = cols
        x = x.join(counts, on=CELL)
        x[cols] = x[cols].fillna(0).astype(int)
    controls = past[past.inning.lt(3) & past.tier.ne("missing")]
    x = x.join(controls.groupby(MATCH).size().rename("matched_n"), on=MATCH)
    x["matched_n"] = x.matched_n.fillna(0).astype(int)

    base = _vector(x, "empty_30")
    t = base[:, 0]
    x["fallback"] = np.select(
        [np.isnan(t), (t == 0) | (t == 1), x.depth.eq("unknown"),
         x.depth_n.eq(0), x.fourth_n.eq(0)],
        ["unsupported", "boundary", "unknown_depth", "no_cell", "depth_only"], "fourth")
    for k in rp.STRENGTHS:
        depth = (x.depth_outs + k*t)/(x.depth_n+k)
        fourth = (x.fourth_outs + k*depth)/(x.fourth_n+k)
        for name, rate in [("depth", depth), ("context", fourth.where(x.fourth_n.gt(0), depth))]:
            p = base.copy()
            use = x.fallback.isin(["depth_only", "fourth"]).to_numpy()
            p[use, 0] = rate.to_numpy()[use]
            p[use, 1:] *= ((1-p[use, 0]) / (1-t[use]))[:, None]
            jr._put(x, f"{name}_{k}", p)
    return x


def predict(history, heldout):
    """Require regulation reply starts. Only earlier seasons supply counts."""
    if not heldout.period.isin([0, 1]).all():
        raise ValueError("Require regulation starts")
    x = jr.predict(history, heldout)
    features = _features(heldout.reset_index(drop=True))
    x[["depth", "tier"]] = features[["depth", "tier"]]
    return pd.concat([_fold(history[history.year.lt(year)].reset_index(drop=True), fold.copy())
                      for year, fold in x.groupby("year")]).sort_index()


def _report(group, repeats, seed):
    eligible = group[group.reason.eq("")]
    x = eligible[eligible.level.ne("unsupported")]
    y = (x.outcome.to_numpy()[:, None] == np.array(jr.CLASSES)).astype(float)
    info = dict(starts=len(group), quarantined=len(group)-len(eligible), eligible=len(eligible),
                live=int(eligible.live_scoreless.sum()), n=len(x), games=x.game_id.nunique(),
                depth_supported=int(x.depth_n.gt(0).sum()), fourth_supported=int(x.fourth_n.gt(0).sum()))
    for reason in ("unsupported", "boundary", "unknown_depth", "no_cell", "depth_only", "fourth"):
        info["n_"+reason] = int(eligible.fallback.eq(reason).sum())
    losses, calibration = {}, {}
    for name in sorted({m for pair in PAIRS for m in pair}):
        p = _vector(x, name)
        if not ((p >= 0).all() and (p <= 1).all()
                and np.allclose(p.sum(1), 1, atol=1e-12, rtol=0)):
            raise ValueError("Invalid probabilities")
        realized = (p*y).sum(1)
        binary = rp._loss(p[:, 0], y[:, 0])
        losses[name] = (np.square(p-y).sum(1), -np.log(np.maximum(realized, 1e-15)), *binary)
        stats = {"zero_hits": int((realized == 0).sum())}
        for j, c in enumerate(jr.CLASSES):
            stats["observed_"+c] = int(y[:, j].sum())
            stats["mean_"+c] = p[:, j].mean() if len(x) else np.nan
        calibration[name] = stats
    deltas = {(a,b,i): losses[a][i]-losses[b][i] for a,b in PAIRS for i in range(4)}
    ci = rp._intervals(x, deltas, repeats, seed) if len(x) else {}
    for a,b in [("empty_30", "empty_30"), *PAIRS]:
        row = dict(variant=a, reference=b, **info, **calibration[a])
        for i, metric in enumerate(METRICS):
            score = losses[a][i].mean() if len(x) else np.nan
            row[metric] = score
            row[metric+"_delta"] = (score-losses[b][i].mean()) if len(x) else np.nan
            bounds = (0., 0.) if a == b and len(x) else (np.nan, np.nan)
            row[metric+"_low"], row[metric+"_high"] = ci.get((a,b,i), bounds)
        yield row


def evaluate(predictions, outcomes, *, repeats=2000, seed=270037):
    """Return scores and #46 audit. Matched subsets use only earlier controls."""
    jr._starts(predictions, fourth=True)
    audit = jr.classify(outcomes)
    d = predictions.merge(audit, on=jr.KEY+["s"], how="outer", validate="1:1", indicator=True)
    if repeats < 1 or not d._merge.eq("both").all():
        raise ValueError("Unmatched starts or invalid repeats")
    d = d.sort_values(jr.KEY)
    rows = []
    for year, fold in [("all", d), *d.groupby("year")]:
        views = [({}, fold), ({"band":"2-6"}, fold[fold.band.isin(["2-3","4-6"])])]
        for field in MATCH:
            views.extend(({field:v}, g) for v,g in fold.groupby(field))
        views.extend((dict(zip(MATCH, keys)), g) for keys,g in fold.groupby(MATCH))
        for minimum in (1, 5):
            views.append(({"min_controls": minimum}, fold[fold.matched_n.ge(minimum)]))
        for keys, group in views:
            if len(group):
                labels = dict(year=year, min_controls=0, **dict.fromkeys(MATCH, "all"))
                labels.update(keys)
                rows.extend({**labels, **r} for r in _report(group, repeats, seed))
    return pd.DataFrame(rows), audit
