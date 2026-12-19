"""Pre-match probability estimators for recorded first-to-second opportunities."""
import numpy as np
import pandas as pd
from bayespesissim.config import FEATURES, MODEL, OUTPUT, matches, settings
from .archive import completed
from .metrics import binary


def sources(out):
    current = pd.read_parquet(
        out.source(completed(OUTPUT / "research", "opportunity") / "opportunities.parquet")
    )
    historical = pd.read_parquet(
        out.source(completed(OUTPUT / "research", "tags") / "prior.parquet")
    )
    columns = "game_id year date slot batter pitcher team opp runner home outs label".split()
    data = pd.concat([historical[columns], current[columns]], ignore_index=True)
    data = data[data.label < 2].sort_values("date", kind="stable").reset_index(drop=True)
    # No plate appearance on the same calendar day enters a fitted probability.
    data["role"] = (data.slot.astype(int) - 1) // 3
    return current, data


def query_frame(out, games):
    """Fixed order game -> home/away -> slot 1..12 -> outs 0..2."""
    line = pd.read_csv(out.source(FEATURES / "line.csv")).set_index(
        ["game_id", "team"], verify_integrity=True
    )
    ids = np.repeat(games.index, 2)
    raw = games[["raw_home", "raw_away"]].values.ravel()
    q = line.loc[list(zip(ids, raw))]
    frame = pd.DataFrame(
        dict(
            game_id=np.repeat(ids, 36),
            home=np.tile(np.repeat([True, False], 36), len(games)),
            slot=np.tile(np.repeat(np.arange(1, 13), 3), len(ids)),
            outs=np.tile(np.arange(3), 12 * len(ids)),
            batter=np.repeat(q[[str(j) for j in range(1, 13)]].values.ravel(), 3),
            pitcher=np.repeat(q.arm.values.reshape(-1, 2)[:, ::-1].ravel(), 36),
            team=np.repeat(games[["home", "away"]].values.ravel(), 36),
            opp=np.repeat(games[["away", "home"]].values.ravel(), 36),
        )
    )
    frame["date"] = frame.game_id.map(games.day)
    frame["year"] = frame.date.dt.year
    frame["role"] = (frame.slot - 1) // 3
    return frame


def calendar(frame):
    origin = matches().day.min()
    interval = settings("model")["update_days"]
    day = (frame.date - origin).dt.days.to_numpy()
    return day, day // interval * interval


def context(a, level):
    if level == 0:
        return np.zeros(len(a), dtype=int), 1
    key = a.outs.to_numpy(int)
    if level == 1:
        return key, 3
    if level == 3:
        return key * 4 + a.role.to_numpy(int), 12
    if level in (4, 5):
        return key * 8 + a.role.to_numpy(int) * 2 + a.home.to_numpy(int), 24
    raise ValueError(level)


def frequencies(history, query, level, half=None):
    """Weighted successes / weighted attempts. Empty cells pool to historical prevalence."""
    days, _ = calendar(history)
    _, cut = calendar(query)
    if np.any(np.diff(days) < 0) or np.any(np.diff(cut) < 0):
        raise ValueError("Sort training and query dates before filtering")
    code, size = context(history, level)
    ask, _ = context(query, level)
    y = history.label.to_numpy()
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Unresolved events in training")
    weights = np.ones(len(y)) if half is None else np.exp2((days - days.max()) / half)
    result = np.empty(len(query))
    block, begin, number = np.unique(cut, return_index=True, return_counts=True)
    stops = np.searchsorted(days, block)
    lo = 0
    n = np.zeros(size)
    hits = np.zeros(size)
    for t, i, length, stop in zip(block, begin, number, stops):
        if not stop:
            raise ValueError("No previous evidence")
        sl = slice(lo, stop)
        lo = stop
        n += np.bincount(code[sl], weights=weights[sl], minlength=size)
        hits += np.bincount(code[sl], weights=weights[sl] * y[sl], minlength=size)
        prob = np.divide(hits, n, out=np.full(size, hits.sum() / n.sum()), where=n > 0)
        if level == 5:
            # Add the year-to-date change in the league rate after at least one observation.
            # Estimate expected successes for that year's case mix with preseason rates.
            year = query.year.iat[i]
            start = np.searchsorted(history.year.to_numpy(), year)
            if stop > start and start > 0:
                prior_n = np.bincount(code[:start], weights=weights[:start], minlength=size)
                prior_s = np.bincount(
                    code[:start], weights=weights[:start] * y[:start], minlength=size
                )
                prior = np.divide(
                    prior_s,
                    prior_n,
                    out=np.full(size, prior_s.sum() / prior_n.sum()),
                    where=prior_n > 0,
                )
                drift = np.average(
                    y[start:stop] - prior[code[start:stop]], weights=weights[start:stop]
                )
                prob = np.clip(prob + drift, 0, 1)
        result[i : i + length] = prob[ask[i : i + length]]
    return result


def player_rate(history, query, prior, half, strength, field="batter"):
    """Shrink discounted individual rates around the contextual probability.

    The caller supplies prior means. Discounted counts use absolute day ages so
    inactive players lose information even when no one else plays.
    """
    days, _ = calendar(history)
    _, cut = calendar(query)
    labels = history.label.to_numpy()
    if np.any(np.diff(days) < 0) or np.any(np.diff(cut) < 0) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Check sort order and observations")
    levels = pd.Index(history[field].dropna().unique())
    group = levels.get_indexer(history[field]) + 1
    ask = levels.get_indexer(query[field]) + 1
    block, begin, number = np.unique(cut, return_index=True, return_counts=True)
    stops = np.searchsorted(days, block)
    lo = 0
    n = np.zeros(len(levels) + 1)
    hits = np.zeros_like(n)
    out = np.empty(len(query))
    last = block[0]
    for t, i, length, stop in zip(block, begin, number, stops):
        decay = 1 if half is None else np.exp2((last - t) / half)
        n *= decay
        hits *= decay
        sl = slice(lo, stop)
        lo = stop
        last = t
        weights = np.ones(len(days[sl])) if half is None else np.exp2((days[sl] - t) / half)
        n += np.bincount(group[sl], weights=weights, minlength=len(n))
        hits += np.bincount(group[sl], weights=weights * labels[sl], minlength=len(n))
        n[0] = hits[0] = 0
        ix = slice(i, i + length)
        who = ask[ix]
        out[ix] = np.divide(
            hits[who] + strength * prior[ix],
            n[who] + strength,
            out=prior[ix].copy(),
            where=n[who] + strength > 0,
        )
    return out


def development(data):
    """2013–22 rolling event screens. No 2023+ outcomes are accessed here."""
    train = data[data.year < 2023]
    test = train[train.year >= 2013]
    rows = []

    def record(name, p):
        for year in [*sorted(test.year.unique()), "all"]:
            take = test.year.eq(year).values if year != "all" else np.ones(len(test), bool)
            row = binary(test.label.values[take], p[take])[0]
            rows.append(dict(model=name, year=year, **row))

    for k in (0, 1, 3, 4, 5):
        record(f"E0{k}", frequencies(train, test, k))
    return pd.DataFrame(rows)
