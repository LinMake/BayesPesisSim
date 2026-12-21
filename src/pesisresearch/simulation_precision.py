"""Monte Carlo noise in paired accuracy and bet decisions across independent random streams.

Input is one row per fixture, model and stream: game_id, day, year, result, model, seed, trials,
prob, optional odds_home and odds_away. ``seed`` must identify a truly independent random stream.
In second.synchronized the first seed of a season is 100_000_000 + offset + (year - 2023) * 10**7
and fixture i, trial r uses first + i * trials + r. The run label and the base seed (42) do not
enter it, and shifting the base seed only moves every season onto another season's range. Only
offsets whose integer ranges are disjoint give independent replications (see ``streams``).
"""
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from bayespesissim.betting.bankroll import kelly
from .metrics import binary, losses, paired

KEYS = ["game_id", "day", "year", "result"]
COLUMNS = KEYS + ["model", "seed", "trials", "prob"]
ODDS = ["odds_home", "odds_away"]
FIRST, SEASON, LIMIT = 100_000_000, 10_000_000, 2**32


def validate(frame):
    """Return sorted rows after refusing incomplete, duplicated or conflicting inputs."""
    missing = [c for c in COLUMNS if c not in frame]
    if missing:
        raise ValueError(f"Missing columns {missing}")
    priced = [c for c in ODDS if c in frame]
    if len(priced) == 1:
        raise ValueError("Supply both odds_home and odds_away or neither")
    f = frame[COLUMNS + priced].copy()
    if f[COLUMNS].isna().any().any():
        raise ValueError("Missing values in required columns")
    f["day"] = pd.to_datetime(f.day)
    p = pd.to_numeric(f.prob, errors="coerce")
    if not (np.isfinite(p) & p.between(0, 1)).all():
        raise ValueError("Probabilities must be finite and within [0, 1]")
    if not f.result.isin([0, 1]).all():
        raise ValueError("Results must be 0 or 1")
    t = pd.to_numeric(f.trials, errors="coerce")
    if not (t.gt(0) & t.eq(t.round())).all():
        raise ValueError("Trials must be positive integers")
    f["prob"], f["trials"], f["result"] = p.astype(float), t.astype(int), f.result.astype(int)
    if f.duplicated(["game_id", "model", "seed"]).any():
        raise ValueError("Duplicate fixture, model and seed rows")
    fixtures = f.groupby("game_id")[KEYS[1:] + priced].nunique(dropna=False)
    if fixtures.gt(1).any().any():
        bad = fixtures.index[fixtures.gt(1).any(axis=1)].tolist()
        raise ValueError(f"Conflicting day, year, result or odds for fixtures {bad[:5]}")
    n = [f[k].nunique() for k in ("game_id", "model", "seed")]
    if len(f) != np.prod(n):
        grid = pd.MultiIndex.from_product([f[k].unique() for k in ("game_id", "model", "seed")])
        absent = grid.difference(pd.MultiIndex.from_frame(f[["game_id", "model", "seed"]]))
        raise ValueError(f"Incomplete fixture x model x seed grid, {len(absent)} missing: "
                         f"{list(absent[:5])}")
    if f.groupby("seed").trials.nunique().gt(1).any():
        raise ValueError("Trial counts differ within a seed. Comparisons need matched trials")
    if priced:
        odds = f[ODDS]
        if odds.isna().sum(axis=1).eq(1).any():
            raise ValueError("Only one offered price for a fixture")
        given = odds.notna().all(axis=1)
        if not (np.isfinite(odds[given]) & odds[given].gt(1)).all().all():
            raise ValueError("Invalid decimal odds")
    if n[2] > 1:
        wide = f.pivot(index=["game_id", "model"], columns="seed", values="prob")
        same = wide.T.duplicated()
        if same.any():
            raise ValueError(f"Seeds {wide.columns[same].tolist()} repeat another seed exactly. "
                             "They are not independent streams")
    return f.sort_values(["day", "game_id", "model", "seed"]).reset_index(drop=True)


def pool(f):
    """One row per fixture. Each model column is the trial-weighted mean over seeds."""
    w = f.prob * f.trials
    prob = (w.groupby([f.game_id, f.model]).sum() / f.groupby(["game_id", "model"]).trials.sum())
    g = f.drop_duplicates("game_id").set_index("game_id")
    g = g[[c for c in KEYS[1:] + ODDS if c in g]]
    return g.join(prob.unstack("model"), validate="1:1")


def scores(f):
    """Per-seed metrics, pooled-probability metrics and the average of per-seed metrics."""
    keep = ["n", "log_loss", "brier", "auc", "accuracy"]
    rows = [dict(model=m, seed=s, **{k: binary(x.result, x.prob)[0][k] for k in keep})
            for (m, s), x in f.groupby(["model", "seed"])]
    seeds = pd.DataFrame(rows)
    g = pool(f)
    rows = []
    for m, x in seeds.groupby("model"):
        row = {k: binary(g.result, g[m])[0][k] for k in keep}
        means = {"mean_seed_" + k: x[k].mean() for k in keep[1:]}
        rows.append(dict(model=m, seeds=len(x), **row, **means,
                         pooling_gain=means["mean_seed_log_loss"] - row["log_loss"]))
    return seeds, pd.DataFrame(rows)


def compare(f, reference, samples=2000, seed=42):
    """Between-seed spread of paired deltas, separate from date bootstrap of pooled deltas."""
    g = pool(f)
    if reference not in g:
        raise ValueError(f"Unknown reference {reference}")
    wide = {}
    for k, x in f.groupby("model"):
        x = x.sort_values(["seed", "game_id"])
        ll, bs = losses(x.result, x.prob)
        wide[k] = pd.DataFrame(dict(seed=x.seed.values, ll=ll, bs=bs))
    rows = []
    for m in g.columns.drop([c for c in KEYS[1:] + ODDS if c in g] + [reference]):
        diff = wide[m][["ll", "bs"]] - wide[reference][["ll", "bs"]]
        per = diff.groupby(wide[m].seed.values).mean()
        between = {}
        for col, key in (("ll", "log_loss"), ("bs", "brier")):
            d = per[col]
            sd = d.std() if len(d) > 1 else np.nan
            between.update({key + "_seed_mean": d.mean(), key + "_seed_sd": sd,
                            key + "_seed_se": sd / np.sqrt(len(d)), key + "_seed_min": d.min(),
                            key + "_seed_max": d.max(), key + "_seeds_better": (d < 0).mean()})
        boot = paired(g, m, reference, dict(seed=seed, paired_samples=samples))
        rows.append(dict(model=m, reference=reference, fixtures=len(g), days=g.day.nunique(),
                         seeds=len(per), **between, **{"pooled_" + k: v for k, v in boot.items()}))
    return pd.DataFrame(rows)


def spread(f):
    """Per-fixture probability spread across seeds next to the binomial standard error."""
    x = f.groupby(["game_id", "model"])
    t = x.trials.mean()
    table = pd.DataFrame(dict(seeds=x.prob.size(), mean=x.prob.mean(), sd=x.prob.std(),
                              low=x.prob.min(), high=x.prob.max()))
    table["range"] = table.high - table.low
    table["binomial_se"] = np.sqrt(table["mean"] * (1 - table["mean"]) / t)
    table = table.reset_index()
    summary = table.groupby("model").agg(
        fixtures=("game_id", "size"), seeds=("seeds", "first"), mean_sd=("sd", "mean"),
        median_sd=("sd", "median"), p95_range=("range", lambda r: r.quantile(0.95)),
        max_range=("range", "max"), mean_binomial_se=("binomial_se", "mean")).reset_index()
    summary["sd_ratio"] = summary.mean_sd / summary.mean_binomial_se
    return table, summary


def decide(p, home, away, edge=0.10):
    """1 home, -1 away, 0 skip. Same side rule and threshold as betting.bankroll.settle."""
    p, home, away = (np.asarray(v, float) for v in (p, home, away))
    side = home * p >= away * (1 - p)
    price = np.where(side, home, away)
    stake = kelly(price, np.where(side, p, 1 - p), 1.0, 1.0, edge)
    return np.where(stake > 0, np.where(side, 1, -1), 0)


def decisions(f, edge=0.10):
    """Side or skip per seed and on pooled probabilities. Unpriced fixtures are only counted."""
    if not set(ODDS) <= set(f):
        return pd.DataFrame(), pd.DataFrame()
    priced = f.dropna(subset=ODDS)
    g = pool(f)
    unpriced = int(g[ODDS].isna().any(axis=1).sum())
    if priced.empty:
        return pd.DataFrame(), pd.DataFrame(dict(model=f.model.unique(), priced=0,
                                                 unpriced=unpriced))
    priced = priced.assign(decision=decide(priced.prob, priced.odds_home, priced.odds_away, edge))
    x = priced.groupby(["game_id", "model"]).decision
    table = pd.DataFrame(dict(home=x.apply(lambda d: (d == 1).sum()),
                              away=x.apply(lambda d: (d == -1).sum()),
                              skip=x.apply(lambda d: (d == 0).sum()),
                              changed=x.nunique().gt(1))).reset_index()
    pooled = g.dropna(subset=ODDS)
    table["pooled"] = [decide(pooled.at[i, m], pooled.at[i, "odds_home"],
                              pooled.at[i, "odds_away"], edge).item()
                       for i, m in zip(table.game_id, table.model)]
    votes = table[["away", "skip", "home"]].to_numpy()
    table["agree"] = votes[np.arange(len(votes)), table.pooled + 1] / votes.sum(axis=1)
    table["reversed"] = (table.home > 0) & (table.away > 0)
    bets = priced.assign(bet=priced.decision.ne(0)).groupby(["model", "seed"]).bet.sum()
    summary = table.groupby("model").agg(
        priced=("game_id", "size"), changed=("changed", "mean"), reversed=("reversed", "mean"),
        agree=("agree", "mean"), pooled_bets=("pooled", lambda d: d.ne(0).sum())).reset_index()
    summary["seed_bets_mean"] = summary.model.map(bets.groupby("model").mean())
    summary["seed_bets_sd"] = summary.model.map(bets.groupby("model").std())
    summary["unpriced"] = unpriced
    summary["edge"] = edge
    return table.assign(edge=edge), summary


def report(frame, reference, edge=0.10, samples=2000, seed=42):
    """All tables of the standalone report, keyed by output name."""
    f = validate(frame)
    seeds, pooled = scores(f)
    table, summary = spread(f)
    picks, changes = decisions(f, edge)
    contrast = compare(f, reference, samples, seed)
    return dict(seed_scores=seeds, pooled_scores=pooled, paired=contrast,
                spread=table, spread_summary=summary, decisions=picks, decision_summary=changes)


def streams(offset, counts, trials):
    """Integer seed ranges [first, last] that second.synchronized uses for one run."""
    rows = []
    for year, n in sorted(counts.items()):
        if not 2023 <= year <= 2026 or trials * n > SEASON or offset < 0:
            raise ValueError("Check seed ranges")
        first = FIRST + offset + (year - 2023) * SEASON
        rows.append(dict(offset=offset, year=year, first=first, last=first + n * trials - 1))
    if rows and rows[-1]["last"] >= LIMIT:
        raise ValueError("Seeds exceed the 32-bit range")
    return pd.DataFrame(rows)


def check_streams(blocks):
    """Refuse replicates whose synchronized seed ranges overlap. blocks: {stream: DataFrame}."""
    rows = pd.concat([b.assign(stream=k) for k, b in blocks.items()]).sort_values("first")
    clash = rows["first"].iloc[1:].to_numpy() <= rows["last"].cummax().iloc[:-1].to_numpy()
    if clash.any():
        raise ValueError("Overlapping seed ranges. Replicates are not independent")
    return rows.reset_index(drop=True)


def load_run(folder, models, stream, trials=None):
    """Long rows from one event_study run: {year}_{model}.csv, forecasts.csv, prices.csv."""
    folder = Path(folder)
    if trials is None:
        meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
        trials = meta["config"]["research"]["trials"]
    fixtures = pd.read_csv(folder / "forecasts.csv", parse_dates=["day"])
    if fixtures.game_id.duplicated().any():
        raise ValueError("Duplicate fixtures in forecasts.csv")
    base = fixtures[KEYS].set_index("game_id")
    prices = folder / "prices.csv"
    if prices.is_file():
        odds = pd.read_csv(prices, parse_dates=["day"]).set_index("game_id", verify_integrity=True)
        extra = odds.index.difference(base.index)
        if len(extra):
            raise ValueError(f"Priced fixtures without forecasts {extra[:5].tolist()}")
        check = base.loc[odds.index]
        if not (check.day.eq(odds.day) & check.result.eq(odds.result)).all():
            raise ValueError("Odds date or outcome conflict")
        base = base.join(odds[ODDS], how="left", validate="1:1")
    rows = []
    for model in models:
        for year, ids in base.groupby("year").groups.items():
            path = folder / f"{year}_{model}.csv"
            if not path.is_file():
                raise ValueError(f"Missing annual forecast {path.name}")
            p = pd.read_csv(path, index_col=0).prob
            if not p.index.is_unique or set(p.index) != set(ids):
                raise ValueError(f"{path.name} fixtures differ from forecasts.csv")
            rows.append(base.loc[ids].assign(model=model, prob=p.reindex(ids).values))
        if model in fixtures:
            mine = pd.concat(rows[-len(base.year.unique()):]).prob
            if not np.allclose(mine, fixtures.set_index("game_id").loc[mine.index, model], 0, 0):
                raise ValueError(f"Annual {model} forecasts differ from forecasts.csv")
    return pd.concat(rows).reset_index().assign(seed=stream, trials=int(trials))


def replicate(base, model, trials, offset):
    """Run HB3 and one stage on its own disjoint synchronized range. Global seeds unchanged."""
    from functools import partial
    from unittest.mock import patch
    from . import event_study
    from .second import forecast, synchronized

    label = ("Second" if base == 2 else "Third") + f"Stream{offset}{model}"
    target = 1 << (base - 1)
    with patch.object(event_study, "conditional_games",
                      partial(synchronized, target=target, offset=offset)):
        event_study.run(["HB3", model], trials, 42, label, forecast, 2005, target_base=base)
    return label


def run(labels, models, reference, edge, samples):
    from bayespesissim.config import OUTPUT
    from .archive import completed
    from .common import Snapshot

    out = Snapshot("SimulationPrecision")
    frames, blocks = [], {}
    for item in labels:
        label, offset = item.rsplit("=", 1)
        path = completed(OUTPUT / "research", label)
        for name in ("forecasts.csv", "prices.csv", "manifest.json"):
            out.source(path / name)
        meta = json.loads((path / "manifest.json").read_text(encoding="utf8"))["config"]
        if meta["research"]["simulation_seed"] != 42:
            raise ValueError("synchronized requires base seed 42")
        frame = load_run(path, models, int(offset))
        counts = frame.drop_duplicates("game_id").year.value_counts().to_dict()
        if int(offset) in blocks:
            raise ValueError(f"Offset {offset} used twice")
        blocks[int(offset)] = streams(int(offset), counts, int(frame.trials.iloc[0]))
        frames.append(frame)
    out.write("streams", check_streams(blocks))
    tables = report(pd.concat(frames, ignore_index=True), reference, edge, samples)
    for name, table in tables.items():
        out.write(name, table)
    out.config["research"].update(experiment="SimulationPrecision", runs=labels, models=models,
                                  reference=reference, edge=edge, paired_samples=samples)
    out.finish(
        "# SimulationPrecision\n\nPaired deltas between seeds and date-bootstrap intervals on "
        "seed-averaged probabilities.\n\n```\n"
        + tables["paired"].round(6).T.to_string() + "\n```\n"
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("replicate")
    rep.add_argument("--base", type=int, choices=[2, 3], default=2)
    rep.add_argument("--model", required=True)
    rep.add_argument("--trials", type=int, default=10000)
    rep.add_argument("--offset", type=int, required=True)
    rec = sub.add_parser("report")
    rec.add_argument("--runs", nargs="+", required=True, help="LABEL=OFFSET")
    rec.add_argument("--models", nargs="+", required=True)
    rec.add_argument("--reference", default="HB3")
    rec.add_argument("--edge", type=float, default=0.10)
    rec.add_argument("--samples", type=int, default=2000)
    args = parser.parse_args()
    if args.command == "replicate":
        replicate(args.base, args.model, args.trials, args.offset)
    else:
        run(args.runs, args.models, args.reference, args.edge, args.samples)
