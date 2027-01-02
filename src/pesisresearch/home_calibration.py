"""Offline rolling home-win calibration for the frozen four-stream panel."""
import numpy as np
import pandas as pd

MODELS = ("TrackRun2", "CleanClock", "FourthOpen")
FULL = set(MODELS) | {"CleanClock47", "FourthOpen47"}
META = ["year", "day", "cutoff_day", "result"]
ARMS = [("unchanged", 0.)] + [(mode, sd) for mode in ("global", "recent")
                               for sd in (.20, .10, .40)]


def _panel(forecasts):
    keys = ["game_id", "stream", "model"]
    f = forecasts[keys + META + ["probability"]].copy()
    models = set(f.model)
    if (models not in (set(MODELS), FULL) or f.isna().any().any()
            or f.duplicated(keys).any() or not f.stream.isin(range(4)).all()
            or not f.result.isin([0, 1]).all() or not f.year.isin(range(2023, 2027)).all()
            or not f.probability.between(0, 1).all()):
        raise ValueError("Invalid forecast panel")
    for col in ("day", "cutoff_day"):
        f[col] = pd.to_datetime(f[col], errors="raise")
        if f[col].dt.tz is not None or not f[col].eq(f[col].dt.normalize()).all():
            raise ValueError("Use local calendar days")
    d = f[["game_id"]+META].drop_duplicates().set_index("game_id")
    if (not d.index.is_unique or len(f) != len(d)*4*len(models)
            or not d.year.eq(d.day.dt.year).all() or not d.cutoff_day.le(d.day).all()):
        raise ValueError("Incomplete panel, conflicting metadata or invalid cutoff")
    d = d.sort_index().sort_values("day", kind="stable")
    wide = f.pivot(index="game_id", columns=["stream","model"], values="probability")
    p = np.stack([wide[i].loc[d.index, list(MODELS)].to_numpy(float) for i in range(4)])
    return d.reset_index(drop=True), np.concatenate([p.mean(0, keepdims=True), p])


def _expit(z):
    return np.exp(-np.logaddexp(0., -z))


def _fit(offset, y, w, sd):
    """Solve the strictly decreasing penalized score with safeguarded Newton."""
    bound = sd**2 * w.sum()
    lo, hi, b = -bound, bound, 0.
    for _ in range(60):
        p = _expit(offset+b)
        score = w @ (y-p) - b/sd**2
        if abs(score) <= 1e-10:
            return b, False
        if score > 0:
            lo = b
        else:
            hi = b
        step = b + score/(w @ (p*(1-p)) + 1/sd**2)
        b = step if lo < step < hi else (lo+hi)/2
    return 0., True


def _rolling(d, p):
    day = d.day.to_numpy(dtype="datetime64[D]")
    cutoff = np.minimum(day, d.cutoff_day.to_numpy(dtype="datetime64[D]"))
    y = d.result.to_numpy(float)
    clipped = np.clip(p, 1e-6, 1-1e-6)
    offset = np.log(clipped)-np.log1p(-clipped)
    pred = np.repeat(p[:,None], len(ARMS), axis=1)
    shift = np.zeros_like(pred)
    ess = np.zeros_like(pred)
    failed = np.zeros_like(pred, dtype=bool)
    n = np.searchsorted(day, cutoff, side="left")
    for date in np.unique(cutoff):
        ix = cutoff == date
        stop = n[ix][0]
        if not stop:
            continue
        age = (date-day[:stop]).astype(float)
        weights = {"global": np.ones(stop), "recent": np.exp2(-age/365.)}
        for j,(mode,sd) in enumerate(ARMS[1:], 1):
            w = weights[mode]
            ess[ix,j] = w.sum()**2 / (w @ w)
            b, bad = _fit(offset[:stop], y[:stop], w, sd)
            failed[ix,j] = bad
            shift[ix,j] = b
            if b:
                pred[ix,j] = _expit(offset[ix]+b)
    return pred, shift, ess, failed, n


def _intervals(g, delta, repeats, seed):
    total = np.zeros((repeats, delta.shape[1]))
    count = np.zeros((repeats, 1))
    for year, pos in g.groupby("year").indices.items():
        codes, days = pd.factorize(g.day.iloc[pos], sort=True)
        size = len(days)
        sums = np.zeros((size, delta.shape[1]))
        np.add.at(sums, codes, delta[pos])
        rng = np.random.default_rng([seed, int(year)])
        w = rng.multinomial(size, np.full(size, 1/size), repeats)
        total += w @ sums
        count += (w @ np.bincount(codes))[:,None]
    return np.quantile(total/count, [.025,.975], axis=0)


def _report(d, ix, fit, repeats, seed):
    p, shift, ess, failed, n = (v[ix] for v in fit)
    g = d.iloc[ix]
    y = g.result.to_numpy(float)[:,None]
    losses = [-np.log(np.maximum(np.where(y == 1, p, 1-p), 1e-15)), (p-y)**2]
    delta = np.column_stack([loss-loss[:, :1] for loss in losses])
    low, high = _intervals(g, delta, repeats, seed)
    for j,(mode,sd) in enumerate(ARMS):
        row = dict(method=mode, sd=sd, n=len(g), days=g.day.nunique(),
                   observed=y.sum(), expected=p[:,j].sum(), observed_rate=y.mean(),
                   predicted_rate=p[:,j].mean(), bias=(p[:,j]-y[:,0]).mean(),
                   correction=(p[:,j]-p[:,0]).mean(), intercept=shift[:,j].mean(),
                   mean_prior=n.mean(), cold=int((n==0).sum()), failures=int(failed[:,j].sum()),
                   mean_ess=ess[:,j].mean() if j else np.nan)
        for k,name in enumerate(["logloss","brier"]):
            i = k*len(ARMS)+j
            row[name] = losses[k][:,j].mean()
            row[name+"_delta"] = delta[:,i].mean()
            row[name+"_low"], row[name+"_high"] = low[i], high[i]
        yield row


def analyze(forecasts, *, repeats=4000, seed=270037):
    """Return only aggregates. Strict sensitivity selects evaluation fixtures."""
    if repeats < 1:
        raise ValueError("Expected positive resample count")
    d, panels = _panel(forecasts)
    rows = []
    strict = d.cutoff_day.lt(d.day).to_numpy()
    years = [("all", np.ones(len(d), bool))]
    years.extend((int(y), d.year.eq(y).to_numpy()) for y in sorted(d.year.unique()))
    for i,model in enumerate(MODELS):
        frozen = panels[0,:,i]
        bands = {"all": np.ones(len(d), bool), "low": frozen < .35,
                 "middle": (frozen >= .35) & (frozen <= .65), "high": frozen > .65}
        for stream, panel in zip(["pooled",0,1,2,3], panels):
            fit = _rolling(d, panel[:,i])
            for year, mask in years:
                for subset, keep in [("all",mask), ("strict",mask & strict)]:
                    for band, active in bands.items():
                        ix = np.flatnonzero(active & keep)
                        if len(ix):
                            rows.extend(dict(model=model, stream=stream, year=year, subset=subset,
                                             band=band, **row)
                                        for row in _report(d, ix, fit, repeats, seed))
    return pd.DataFrame(rows)
