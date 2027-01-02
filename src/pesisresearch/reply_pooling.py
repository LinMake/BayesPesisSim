"""Offline binary challenger for live fourth-reply destinations (#27/#30)."""
import numpy as np
import pandas as pd

KEY = ["year", "game_id", "period", "inning", "turn", "appearance"]
STRENGTHS = (10, 30, 100)
PRIMARY = 30
MODELS = ("CleanClock", "FourthOpen")


def _check_keys(d):
    if d[KEY].isna().any().any() or d.duplicated(KEY).any():
        raise ValueError("Missing or repeated appearance key")
    if d.groupby("game_id").year.nunique().gt(1).any():
        raise ValueError("Fixture spans multiple seasons")
    for k in KEY:
        v = d[k]
        if not (np.isfinite(v) & v.eq(v.round()) & v.ge(int(k in ("year", "game_id", "appearance")))).all():
            raise ValueError(k)


def _features(d, margin):
    # Explicit whitelist. No run total, destination, end code or final score.
    x = d[KEY + ["slot", "s"]].copy()
    if not x.slot.isin(range(1, 13)).all() or not x.s.isin([17, 23]).all():
        raise ValueError("Invalid slot or origin")
    x["slot"] = x.slot.astype(int)
    x["appearance"] = x.appearance.astype(int)
    x["role"] = (x.slot - 1) // 3
    x["band"] = np.select([x.slot.eq(1), x.slot.le(3), x.slot.le(6), x.slot.le(9)],
                          ["1", "2-3", "4-6", "7-9"], "joker")
    x["phase"] = np.select([x.appearance.lt(5), x.appearance.le(8)], ["1-4", "5-8"], "9+")
    x["tier"] = "unused"
    if margin:
        scores = []
        for field in ("batting_before", "fielding_before"):
            v = d.get(field, pd.Series(np.nan, index=d.index)).astype(float)
            if not (v.isna() | (np.isfinite(v) & v.ge(0) & v.eq(v.round()))).all():
                raise ValueError(field)
            scores.append(v)
        m = scores[0] - scores[1]
        x["tier"] = np.select([m.isna(), m.le(-3), m.lt(0), m.eq(0)],
                              ["missing", "down3+", "down1-2", "tied"], "ahead")
    return x


def _live(d):
    return d.t.lt(24) & ((d.s.eq(17) & d.runs.eq(0)) | (d.s.eq(23) & d.runs.eq(1)))


def _support(x, past, keys, prefix):
    table = past.groupby(keys, observed=True).empty_hit.agg(["sum", "size"])
    names = [prefix + "_empty", prefix + "_n"]
    table.columns = names
    x = x.join(table, on=keys)
    x[names] = x[names].fillna(0).astype(int)
    return x


def _fold(h, x, model, margin):
    _check_keys(h)
    if not h.usable.isin([True, False]).all():
        raise ValueError("Invalid usability flag")
    d = h[h.usable.eq(True) & h.s.isin([17, 23])].copy()
    if (not d.t.isin(range(16, 25)).all() or not d.runs.isin(range(5)).all()
            or not d.slot.isin(range(1, 13)).all()):
        raise ValueError("Invalid two-out history")
    if model == "CleanClock" and d.loc[d.t.eq(24), "end"].isna().any():
        raise ValueError("Missing terminal reason")
    excluded = d.t.eq(24) & d.end.eq("rotation_candidate") & (model == "CleanClock")
    x["rotation_excluded"] = x.s.map(d[excluded].groupby("s").size()).fillna(0).astype(int)
    d = d[~excluded].copy()
    d["role"] = (d.slot-1)//3
    d["live_hit"] = _live(d)
    d["empty_hit"] = d.live_hit & d.t.eq(16)
    # #43 adds 120 common JOINT observations, then conditions on the target band.
    for prefix, keys in [("state", ["s"]), ("role", ["s", "role"])]:
        counts = d.groupby(keys).agg(total=("s", "size"), live=("live_hit", "sum"),
                                     empty=("empty_hit", "sum")).add_prefix(prefix + "_")
        x = x.join(counts, on=keys)
        x[counts.columns] = x[counts.columns].fillna(0).astype(int)
    prior = 120 / x.state_total.replace(0, np.nan)
    denom = x.role_live + prior*x.state_live
    x["baseline"] = (x.role_empty + prior*x.state_empty) / denom.replace(0, np.nan)
    replies = d[d.live_hit & d.inning.eq(3) & d.turn.eq(1)]
    history = _features(replies, margin)
    history["empty_hit"] = replies.empty_hit
    keys = ["s", "band"]
    x = _support(x, history, keys, "reply")
    if margin:
        x = _support(x, history[history.tier.ne("missing")], keys + ["tier"], "tier")
    else:
        x["tier_n"] = x["tier_empty"] = 0
    x["level"] = np.select([x.baseline.isna(), x.tier_n.gt(0), x.reply_n.gt(0),
                            x.role_live.eq(0)], ["unsupported", "margin", "reply", "common"], "role")
    for k in STRENGTHS:
        reply = (x.reply_empty + k*x.baseline)/(x.reply_n+k)
        x[f"reply_{k}"] = reply.where(x.reply_n.gt(0), x.baseline)
        if margin:
            adjusted = (x.tier_empty + k*reply)/(x.tier_n+k)
            x[f"margin_{k}"] = adjusted.where(x.tier_n.gt(0), x[f"reply_{k}"])
    return x


def predict(history, heldout, model, *, margin=False):
    """Private one-row-per-appearance estimates. Held-out labels are never read."""
    if model not in MODELS or heldout.empty:
        raise ValueError("Invalid model or empty held-out panel")
    _check_keys(heldout)
    if not (heldout.inning.eq(3) & heldout.turn.eq(1)).all():
        raise ValueError("Require fourth replies")
    if history.year.isna().any() or not history.year.isin(range(1, 10000)).all():
        raise ValueError("Invalid history season")
    x = _features(heldout.reset_index(drop=True), margin)
    folds = []
    for year, test in x.groupby("year"):
        h = history[history.year.lt(year)].reset_index(drop=True)
        if h.game_id.isin(test.game_id).any():
            raise ValueError("Held-out fixture in history")
        folds.append(_fold(h, test.copy(), model, margin))
    return pd.concat(folds).sort_index().assign(model=model)


def _loss(p, y):
    z = np.clip(p, 1e-15, 1-1e-15)
    return (p-y)**2, -y*np.log(z)-(1-y)*np.log1p(-z)


def _intervals(x, deltas, repeats, seed):
    # All rows within a game receive the same multiplicity across challengers.
    rng = np.random.default_rng(seed)
    sums = pd.DataFrame(deltas).groupby([x.year.to_numpy(), x.game_id.to_numpy()])
    counts = sums.size()
    totals = sums.sum()
    draws = np.zeros((repeats, totals.shape[1]+1))
    for year, block in totals.groupby(level=0):
        matrix = np.column_stack([counts.loc[year].to_numpy(), block.to_numpy()])
        n = len(block)
        for start in range(0, repeats, 128):
            batch = draws[start:start+128]
            batch += rng.multinomial(n, np.full(n, 1/n), len(batch)) @ matrix
    limits = np.quantile(draws[:, 1:]/draws[:, :1], [.025, .975], axis=0)
    return dict(zip(totals.columns, limits.T))


def evaluate(predictions, outcomes, *, repeats=2000, seed=270037):
    """Aggregate paired scores for one model, on matched live outcomes only."""
    _check_keys(predictions)
    _check_keys(outcomes)
    if predictions.model.nunique() != 1 or repeats < 1:
        raise ValueError("Require one model and positive bootstrap count")
    d = predictions.merge(outcomes[KEY + ["s", "runs", "t"]], on=KEY + ["s"],
                          how="outer", validate="1:1", indicator=True)
    if (not d._merge.eq("both").all() or not d.t.isin(range(16, 25)).all()
            or not d.runs.isin(range(5)).all()):
        raise ValueError("Unmatched or invalid outcomes")
    d = d[_live(d)].sort_values(KEY)
    if d.empty:
        raise ValueError("No live target-band outcomes")
    variants = ["baseline"] + [f"{family}_{k}" for family in ("reply", "margin")
                               for k in STRENGTHS if f"{family}_{k}" in d]
    rows = []
    for period, fold in [("all", d), *d.groupby("year")]:
        for by in (["s"], ["s", "band"], ["s", "band", "phase"]):
            view = fold
            if "band" in by:
                combined = fold[fold.band.isin(["2-3", "4-6"])].assign(band="2-6")
                view = pd.concat([fold, combined], ignore_index=True)
            for _, group in view.groupby(by if len(by) > 1 else "s"):
                x = group[group.baseline.notna()]
                y = x.t.eq(16).to_numpy(float)
                scores = {m: _loss(x[m].to_numpy(float), y) for m in variants}
                delta = {(m, i): pair[i]-scores["baseline"][i]
                         for m, pair in scores.items() for i in range(2)}
                ci = _intervals(x, delta, repeats, seed) if len(x) else {}
                for m in variants:
                    row = dict(model=group.model.iloc[0], year=period, s=group.s.iloc[0],
                               band=group.band.iloc[0] if "band" in by else "all",
                               phase=group.phase.iloc[0] if "phase" in by else "all",
                               variant=m, eligible=len(group), n=len(x), games=x.game_id.nunique(),
                               empty=int(y.sum()), reply_supported=int(x.reply_n.gt(0).sum()),
                               tier_supported=int(x.tier_n.gt(0).sum()), mean=x[m].mean())
                    for i, name in enumerate(("brier", "logloss")):
                        row[name] = scores[m][i].mean() if len(x) else np.nan
                        row[name+"_delta"] = delta[m, i].mean() if len(x) else np.nan
                        row[name+"_low"], row[name+"_high"] = ci.get((m, i), (np.nan, np.nan))
                    rows.append(row)
    return pd.DataFrame(rows)
