"""Offline exact remaining opportunities diagnostic on the frozen #48 panel."""
import numpy as np
import pandas as pd

from . import context_outs as co
from . import joint_reply as jr
from . import reply_pooling as rp

CELL = ["band", "left"]
CONTROLS = ("depth_30", "context_30")
ARMS = CONTROLS + tuple(f"short_{k}" for k in rp.STRENGTHS)
PAIRS = [("context_30", "depth_30")] + [(m, b) for m in ARMS[2:] for b in CONTROLS]
STATUS = ("outside", "unknown", "unsupported", "boundary", "no_cell", "adjusted")


def _left(rows):
    return rows.get("left", pd.Series(np.nan, index=rows.index)).astype(float)


def predict(history, heldout):
    """Private prediction rows. Pass pre-play fields only for held-out starts."""
    x = co.predict(history, heldout)
    x["left"] = _left(heldout.reset_index(drop=True))
    folds = []
    for year, fold in x.groupby("year"):
        earlier = history[history.year.lt(year) & history.inning.lt(3)].reset_index(drop=True)
        a = jr.classify(earlier)
        earlier = co._features(earlier).assign(left=_left(earlier),
                                              hit=a.outcome.eq("third_out"))
        valid = earlier[a.reason.eq("") & earlier.left.isin([1, 2, 3])]
        counts = valid.groupby(CELL).hit.agg(exact_n="size", exact_outs="sum")
        d = fold.join(counts, on=CELL)
        for col in counts:
            d[col] = d[col].fillna(0).astype(int)
        if (d.exact_n > d.depth_n-d.fourth_n).any():
            raise ValueError("Exact counts exceed earlier-inning depth history")
        folds.append(d)
    x = pd.concat(folds).sort_index()
    base = co._vector(x, "context_30")
    t = base[:, 0]
    x["status"] = np.select([x.left.gt(3), x.left.isna(), ~np.isfinite(t),
                             (t <= 0) | (t >= 1), x.exact_n.eq(0)], STATUS[:-1], STATUS[-1])
    use = x.status.eq("adjusted").to_numpy()
    for k in rp.STRENGTHS:
        p = base.copy()
        p[use, 0] = ((x.exact_outs + k*t)/(x.exact_n+k)).to_numpy()[use]
        p[use, 1:] *= ((1-p[use, 0]) / (1-t[use]))[:, None]
        jr._put(x, f"short_{k}", p)
    return x


def _counts(g):
    e = g[g.reason.eq("")]
    x = e[e.level.ne("unsupported")]
    short = e[e.depth.eq("1-3")]
    cells = short.drop_duplicates(["year", *CELL])
    info = dict(starts=len(g), quarantined=len(g)-len(e), eligible=len(e),
                live=int(e.live_scoreless.sum()), n=len(x), games=x.game_id.nunique(),
                eligible_thirds=int(e.third_out.sum()), scoring=int(e.runs.gt(0).sum()),
                scoring_thirds=int(e.scoring_third.sum()), exhausted=int(e.exhaustion.sum()),
                exhausted_thirds=int((e.exhaustion.eq(True) & e.third_out.eq(True)).sum()),
                cells=len(cells), sparse_cells=int(cells.exact_n.lt(5).sum()),
                missing_cells=int(cells.exact_n.eq(0).sum()),
                overlap=int(cells.exact_n.sum()), overlap_fourth=0,
                sparse_starts=int(short.exact_n.lt(5).sum()))
    info.update({f"n_{s}": int(e.status.eq(s).sum()) for s in STATUS})
    return x, info


def _scores(g, repeats, seed):
    x, info = _counts(g)
    y = (x.outcome.to_numpy()[:, None] == np.array(jr.CLASSES)).astype(float)
    losses = {}
    for m in ARMS:
        p = co._vector(x, m)
        if not ((p >= 0).all() and (p <= 1).all()
                and np.allclose(p.sum(1), 1, atol=1e-12, rtol=0)):
            raise ValueError("Invalid six-class probabilities")
        losses[m] = (np.square(p-y).sum(1), -np.log(np.maximum((p*y).sum(1), 1e-15)),
                     *rp._loss(p[:, 0], y[:, 0]))
    delta = {(a,b,j): losses[a][j]-losses[b][j] for a,b in PAIRS for j in range(4)}
    ci = rp._intervals(x, delta, repeats, seed) if len(x) else {}
    for a,b in PAIRS:
        row = dict(variant=a, reference=b, **info)
        for j,metric in enumerate(co.METRICS):
            row[metric] = losses[a][j].mean() if len(x) else np.nan
            row[metric+"_reference"] = losses[b][j].mean() if len(x) else np.nan
            row[metric+"_delta"] = delta[a,b,j].mean() if len(x) else np.nan
            row[metric+"_low"], row[metric+"_high"] = ci.get((a,b,j), (np.nan,np.nan))
        yield row


def evaluate(predictions, outcomes, *, repeats=2000, seed=270037):
    """Return aggregate scores and calibration only, with no fixture identifiers."""
    jr._starts(predictions, fourth=True)
    audit = jr.classify(outcomes)
    d = predictions.merge(audit, how="outer", on=jr.KEY+["s"], validate="1:1", indicator=True)
    if repeats < 1 or not d._merge.eq("both").all():
        raise ValueError("Unmatched starts or invalid repeats")
    d = d.sort_values(jr.KEY)
    d["remaining"] = d.left.astype("Int64").astype("string").fillna("unknown")
    scores, calibration = [], []
    for year, fold in [("all", d), *d.groupby("year")]:
        for scope, panel in [("all", fold), ("short", fold[fold.depth.eq("1-3")])]:
            scores.extend(dict(year=year, scope=scope, **r) for r in _scores(panel, repeats, seed))
        for keys in [[], ["remaining"], ["band"], ["tier"], ["remaining","band"],
                     ["remaining","tier"], ["remaining","band","tier"]]:
            groups = [((), fold)] if not keys else fold.groupby(keys[0] if len(keys)==1 else keys)
            for values,g in groups:
                labels = dict(remaining="all", band="all", tier="all")
                labels.update(zip(keys, (values,) if len(keys)==1 else values))
                x, info = _counts(g)
                row = dict(year=year, **labels, **info, observed=int(x.third_out.sum()),
                           observed_rate=x.third_out.mean() if len(x) else np.nan)
                for m in ARMS:
                    rate = x[m+"_third_out"]
                    row[m+"_expected"] = rate.sum()
                    row[m+"_rate"] = rate.mean()
                calibration.append(row)
    return pd.DataFrame(scores), pd.DataFrame(calibration)
