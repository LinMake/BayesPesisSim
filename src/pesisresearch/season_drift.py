"""Aggregate-only diagnostics for frozen #47 forecast and price panels."""
import numpy as np
import pandas as pd

from .bankroll import describe, settle

MODELS = ["TrackRun2", "CleanClock", "CleanClock47", "FourthOpen", "FourthOpen47"]
PAIRS = [(2, 1), (4, 3)]
BANDS = ["low", "middle", "high"]
META = ["year", "day", "cutoff_day", "result"]
ODDS = ["odds_home", "odds_away"]


def _panel(forecasts, prices):
    keys = ["game_id", "stream", "model"]
    f = forecasts[keys + META + ["probability"]].copy()
    o = prices[["game_id"] + ODDS].copy()
    if (f.empty or f.isna().any().any() or o.isna().any().any()
            or f.duplicated(keys).any() or o.game_id.duplicated().any()
            or not f.stream.isin(range(4)).all() or not f.model.isin(MODELS).all()
            or not f.result.isin([0, 1]).all() or not f.year.isin(range(2023, 2027)).all()):
        raise ValueError("Invalid fixture keys or metadata")
    for col in ["day", "cutoff_day"]:
        f[col] = pd.to_datetime(f[col], errors="raise")
        if not f[col].eq(f[col].dt.normalize()).all():
            raise ValueError("Expected calendar dates")
    if (not f.year.eq(f.day.dt.year).all() or not f.cutoff_day.le(f.day).all()
            or not f.probability.between(0, 1).all()
            or not np.isfinite(o[ODDS].to_numpy(float)).all() or not (o[ODDS] > 1).all().all()):
        raise ValueError("Invalid dates, probabilities or prices")
    meta = f[["game_id"]+META].drop_duplicates().set_index("game_id")
    if (not meta.index.is_unique or len(f) != 20*len(meta)
            or not o.game_id.isin(meta.index).all()
            or not meta.loc[o.game_id, "year"].isin([2025, 2026]).all()):
        raise ValueError("Unmatched fixtures or conflicting metadata")
    d = meta.join(o.set_index("game_id")).sort_index().sort_values("day", kind="stable")
    d["market"] = (1/d.odds_home) / (1/d.odds_home + 1/d.odds_away)
    d["band"] = np.select([d.market.lt(.35), d.market.gt(.65), d.market.notna()],
                          ["low", "high", "middle"], "unpriced")
    wide = f.pivot(index="game_id", columns=["stream","model"], values="probability")
    p = np.stack([wide[i].loc[d.index, MODELS].to_numpy(float) for i in range(4)])
    return d, np.concatenate([p.mean(axis=0, keepdims=True), p])


def _ledger(d, p, stream, subset):
    for year, g in [("continuous", d), *d.groupby("year")]:
        bets = {}
        for j, model in enumerate(MODELS):
            home = p.loc[g.index, model]
            b, path = settle(g, home, 1-home, .10, .05, .25, 1000)
            bets[j] = b
            row = describe(b, path, 1000)
            if j in (2, 4):
                parent = bets[j-1]
                same = b.index.intersection(parent.index)
                same = same[b.loc[same,"home"].eq(parent.loc[same,"home"])]
                selection = b.drop(same).profit.sum()-parent.drop(same).profit.sum()
                stake = b.loc[same,"profit"].sum()-parent.loc[same,"profit"].sum()
                delta = b.profit.sum()-parent.profit.sum()
                if not np.isclose(selection+stake, delta):
                    raise ValueError("Profit decomposition failed")
                row.update(changed=len(b.index.union(parent.index))-len(same),
                           selection=selection, stake_effect=stake, profit_delta=delta)
            yield dict(stream=stream, subset=subset, year=year, model=model, **row)


def _values(g, p, priced=None):
    names = MODELS.copy()
    if priced is None:
        priced = g.market.notna().all()
    if priced:
        names.append("market")
        p = np.column_stack([p, g.market])
    y = g.result.to_numpy(float)[:, None]
    loss = -np.log(np.clip(np.where(y == 1, p, 1-p), 1e-15, 1))
    v = np.stack([loss, (p-y)**2, p-y, p, np.broadcast_to(y, p.shape)], axis=-1)
    pairs = PAIRS + ([(i,5) for i in range(5)] if priced else [])
    names += [names[i]+"-"+names[j] for i,j in pairs]
    return names, np.concatenate([v, np.stack([v[:,i]-v[:,j] for i,j in pairs], axis=1)], axis=1)


def _sample(g, v, repeats, rng, *, counts=False):
    # Day sums and counts share multiplicities across every model and contrast.
    codes, days = pd.factorize(g.day, sort=True)
    n = len(days)
    totals = np.zeros((n, v.shape[1]*v.shape[2]))
    np.add.at(totals, codes, v.reshape(len(g), -1))
    w = rng.multinomial(n, np.full(n, 1/n), repeats)
    sizes = (w @ np.bincount(codes))[:,None,None]
    means = (w @ totals).reshape(repeats, *v.shape[1:]) / sizes
    return (means, sizes) if counts else means


def _scores(d, p, repeats, seed):
    for band in ["all"] + (BANDS if d.market.notna().all() else []):
        panel = d if band == "all" else d[d.band.eq(band)]
        years = {}
        total = sizes = 0
        for year, g in panel.groupby("year"):
            names, v = _values(g, p.loc[g.index].to_numpy(), d.market.notna().all())
            rng = np.random.default_rng([seed, int(year)])
            draws, count = _sample(g, v, repeats, rng, counts=True)
            total = total + draws*count
            sizes = sizes + count
            years[year] = (len(g), g.day.nunique(), v.mean(0), draws)
        if years:
            pooled = sum(n*m for n,_,m,_ in years.values()) / len(panel)
            years["combined"] = (len(panel), panel.day.nunique(), pooled, total/sizes)
        if 2025 in years and 2026 in years:
            a,b = years[2025], years[2026]
            years["change"] = (a[0]+b[0], min(a[1],b[1]), b[2]-a[2], b[3]-a[3])
        for year,(n,days,means,draws) in years.items():
            low,high = np.quantile(draws, [.025,.975], axis=0)
            for i,name in enumerate(names):
                row = dict(year=year, band=band, series=name, n=n, days=days, sparse=days<5)
                for j,metric in enumerate(["logloss","brier","bias","prediction","observed"]):
                    row[metric] = means[i,j]
                    row[metric+"_low"] = low[i,j]
                    row[metric+"_high"] = high[i,j]
                yield row


def _mix(scores):
    cells = scores[scores.band.ne("all") & scores.year.isin([2025,2026])]
    for (stream,subset,series), g in cells.groupby(["stream","subset","series"]):
        a,b = [g[g.year.eq(y)].set_index("band") for y in (2025,2026)]
        shared = a.index.intersection(b.index)
        x,z = a.loc[shared], b.loc[shared]
        row = dict(stream=stream, subset=subset, series=series, shared=len(shared),
                   sparse=not len(shared) or x["sparse"].any() or z["sparse"].any())
        for y,full,part in [(2025,a,x),(2026,b,z)]:
            row[f"excluded_{y}"] = 1-part.n.sum()/full.n.sum() if len(full) else np.nan
        for metric in ("logloss","brier"):
            mix = within = change = np.nan
            if len(shared):
                u,v = x.n/x.n.sum(), z.n/z.n.sum()
                mix = ((v-u)*(x[metric]+z[metric])/2).sum()
                within = ((u+v)*(z[metric]-x[metric])/2).sum()
                change = (v*z[metric]-u*x[metric]).sum()
            row.update({metric+"_mix":mix, metric+"_within":within, metric+"_change":change})
        yield row


def analyze(forecasts, prices, *, repeats=2000, seed=270037):
    """Return scores, common-support decomposition and primary policy summaries."""
    if repeats < 1:
        raise ValueError("Positive repeats required")
    d, panels = _panel(forecasts, prices)
    strict = d.cutoff_day.lt(d.day)
    priced = d.market.notna()
    subsets = {"all":d, "strict":d[strict], "priced":d[priced],
               "priced_strict":d[priced & strict], "unpriced":d[~priced]}
    scores, ledger = [], []
    for stream, panel in zip(["pooled",0,1,2,3], panels):
        p = pd.DataFrame(panel, index=d.index, columns=MODELS)
        for subset,g in subsets.items():
            if g.empty:
                continue
            scores.extend(dict(stream=stream, subset=subset, **row)
                          for row in _scores(g,p,repeats,seed))
            if subset in ("priced","priced_strict"):
                ledger.extend(_ledger(g,p,stream,subset))
    scores = pd.DataFrame(scores)
    return scores, pd.DataFrame(_mix(scores)), pd.DataFrame(ledger)
