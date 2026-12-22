"""Validate regulation structure and compare paired match and bankroll results."""
import json
import numpy as np
import pandas as pd
from bayespesissim.config import MODEL, matches
from bayespesissim.betting.bankroll import settle
from .common import Snapshot
from .joint_matches import ROOT, completed
from .fourth_order import MODELS, SEEDS
from .metrics import binary, paired
from .second import second_sources
from .stopping_report import history
from .structure_report import observed, summarize
from .reach_order_report import summarize as opening_summary


def validate_structure(out, read, save, g, audit, models=MODELS, clocks=()):
    states = pd.read_parquet(out.source(MODEL / "states.parquet"))
    tags, _ = second_sources(out, 3)
    games = matches()
    rows, checks = [], []
    for year, batch in g.groupby("year"):
        keep = ~batch.game_id.isin([76284, 76412]).to_numpy()
        ids = batch.game_id.to_numpy()[keep]
        a = states[states.game_id.isin(ids) & (states.period < 2)]
        t = tags[tags.game_id.isin(ids) & (tags.period < 2)]
        checks.append(dict(year=year, **history(a, games, (2, 3))))
        series = {"Observed": summarize(observed(a, games.loc[ids], t))}
        for name in models:
            with np.load(out.source(audit / f"{year}_{name}.npz")) as data:
                np.testing.assert_array_equal(data["ids"], batch.game_id)
                z = data["counts"][keep].sum(axis=(0, 1))
            np.testing.assert_allclose(z[0, 90:114].sum(), len(ids))
            np.testing.assert_allclose(z[:3, 66:73].sum(), 12 * len(ids))
            np.testing.assert_allclose(z[:, 33:57].sum(), z[:, 73].sum())
            if (name not in clocks and z[:, 115].sum()) or z[:3, 114].sum():
                raise ValueError("Unexpected rotation or early stop")
            series[name] = summarize(z)
            series[name]["chase_stops", 0] = z[3, 114]
            if clocks:
                series[name]["clock_stops", 0] = z[:, 115].sum()
        for metric, i in series[models[0]]:
            rows.append(dict(year=year, metric=metric, bin=i,
                             **{m: s.get((metric, i), np.nan) for m,s in series.items()}))
    table = pd.DataFrame(rows)
    total = table.groupby(["metric","bin"])[["Observed", *models]].sum(min_count=1).reset_index()
    save("structure", pd.concat([table, total.assign(year="all")]))
    save("history", checks)
    freq = opening_summary(read("counts", audit))
    save("openings", freq[freq["slice"].isin(["year", "all", "slot", "band"])])
    for row in freq[freq["slice"] == "all"].itertuples():
        name = "Observed" if row.model == "observed" else row.model
        np.testing.assert_allclose(row.appearances, total.loc[total.metric == "appearances", name].sum())
        np.testing.assert_allclose(row.open3, total.loc[(total.metric == "half_count") &
                                                       (total.bin == 4), name].iloc[0])


def evaluation(out, read, save, g, sim, models, comparisons):
    """Use the same market grid, matched streams and date bootstrap across studies."""
    cfg = out.config["research"]
    markets = ["game_id", "day", "result", "odds_home", "odds_away"]
    keys = ["game_id", "day", "year", "result"]
    original = read("prices", sim)[markets]
    if len(original) != 442 or not original.game_id.is_unique:
        raise ValueError("Check markets")
    prices = original.copy()
    prices.day = pd.to_datetime(prices.day)
    prices = prices.sort_values(["day", "game_id"]).set_index("game_id")
    prices["year"] = prices.day.dt.year
    prices["payout"] = 1 / (1/prices.odds_home + 1/prices.odds_away)
    grid = read("bankroll", sim).pivot(index=["year","fraction","edge","cap"],
                                      columns="model", values="final")[models]
    if grid.shape != (90, len(models)) or grid.isna().any().any():
        raise ValueError("Incomplete grid")
    scores, contrasts, budgets, policies = [], [], [], []

    def join(frame, folder, names, seed):
        meta = json.loads(out.source(folder / "manifest.json").read_text(encoding="utf-8"))
        if meta["config"]["research"].get("match_offset", 0) != seed * 40_000_000:
            raise ValueError("Mismatched seed range")
        d = read("forecasts", folder)
        pd.testing.assert_frame_equal(g[keys], d[keys])
        pd.testing.assert_frame_equal(original, read("prices", folder)[markets])
        frame[names] = d[names]

    def evaluate(seed, d, names):
        if not d[names].apply(lambda x: x.between(0, 1)).all().all():
            raise ValueError("Invalid probabilities")
        for year, f in [("all", d), *d.groupby("year")]:
            for model in names:
                scores.append(dict(seed=seed, year=year, model=model,
                                   **binary(f.result, f[model])[0]))
        pairs = comparisons(seed)
        for model, ref in pairs:
            contrasts.append(dict(seed=seed, model=model, reference=ref,
                                  **paired(d, model, ref, cfg)))
        frame = d.set_index("game_id")
        for year, fraction, edge, cap in grid.index:
            part = prices if year == "all" else prices[prices.year == int(year)]
            tags = dict(seed=seed, year=year, fraction=fraction, edge=edge, cap=cap)
            row = tags.copy()
            for model in names:
                p = frame.loc[part.index, model]
                bets, w = settle(part, p, 1-p, edge, cap, fraction, 1000)
                if not np.isclose(1000 + bets.profit.sum(), w.iloc[-1]):
                    raise ValueError("Ledger mismatch")
                if seed == 0 and model in models:
                    np.testing.assert_allclose(w.iloc[-1], grid.loc[(year,fraction,edge,cap), model])
                row[model] = round(w.iloc[-1], 2)
                if (fraction, edge, cap) == (.25, .1, .05):
                    clean = part[part.payout <= 1]
                    h = p.loc[clean.index]
                    _, filtered = settle(clean, h, 1-h, edge, cap, fraction, 1000)
                    policies.append(dict(**tags, model=model, final=w.iloc[-1], bets=len(bets),
                                         drawdown=1-(w/w.cummax().clip(lower=1000)).min(),
                                         filtered=filtered.iloc[-1]))
            budgets.append(row)

    def finish():
        save("metrics", scores)
        save("pairs", contrasts)
        save("policy", policies)
        save("grid", budgets)

    return keys, join, evaluate, finish


def main():
    out = Snapshot("FourthOrderComparison")

    def read(key, folder):
        return pd.read_csv(out.source(folder / (key + ".csv")))

    def save(name, table):
        out.write(name, pd.DataFrame(table).round(8))

    sim = completed(ROOT, "FourthOrderSim0")
    archive = completed(ROOT, "ReachOrderSim0")
    for year in range(2023, 2027):
        f = f"{year}_TrackRun2.csv"
        if out.source(sim / f).read_bytes() != out.source(archive / f).read_bytes():
            raise ValueError("Control changed")
    g = read("forecasts", sim)
    if len(g) != 900 or not g.game_id.is_unique:
        raise ValueError("Unexpected match coverage")
    phase = matches().loc[g.game_id, "phase"].to_numpy()
    np.testing.assert_array_equal(g.Chase[phase == 1], g.Fourth[phase == 1])
    validate_structure(out, read, save, g, completed(ROOT, "FourthOrderAudit0"))

    def comparisons(seed):
        pairs = [("Fourth","TrackRun2"), ("FourthOpen","Fourth"),
                 ("FourthOpen","OpenOrder"), ("FourthOpen","TrackRun2")]
        if seed == 0:
            pairs.extend(zip(MODELS[1:5], MODELS[:4]))
        return pairs

    repeated = ["TrackRun2", "OpenOrder", "Fourth", "FourthOpen"]
    keys, join, evaluate, finish = evaluation(out, read, save, g, sim, MODELS, comparisons)
    join(g, archive, ["OpenOrder"], 0)
    evaluate(0, g, MODELS + ["OpenOrder"])
    frames, repeat_structure = [], []
    for i in SEEDS:
        frame = g[keys].copy()
        join(frame, completed(ROOT, f"RunnerSeedSim{i}"), ["TrackRun2"], i)
        join(frame, completed(ROOT, f"ReachOrderSim{i}"), ["OpenOrder"], i)
        join(frame, completed(ROOT, f"FourthOrderSim{i}"), MODELS[-2:], i)
        audit = completed(ROOT, f"FourthOrderAudit{i}")
        for year, batch in frame.groupby("year"):
            keep = ~batch.game_id.isin([76284, 76412]).to_numpy()
            for name in MODELS[-2:]:
                with np.load(out.source(audit / f"{year}_{name}.npz")) as data:
                    np.testing.assert_array_equal(data["ids"], batch.game_id)
                    z = data["counts"][keep].sum(axis=(0, 1))
                np.testing.assert_allclose(z[:3, 66:73].sum(), 12 * keep.sum())
                np.testing.assert_allclose(z[:, 33:57].sum(), z[:, 73].sum())
                for inning in range(4):
                    repeat_structure.append(dict(
                        seed=i, year=year, model=name, inning=inning+1,
                        halves=z[inning, 66:73].sum(), appearances=z[:, 57+inning].sum(),
                        runs=z[inning, 73], chases=z[inning, 114]))
        evaluate(i, frame, repeated)
        frames.append(frame[repeated].to_numpy())
    avg = g[keys].copy()
    avg[repeated] = np.mean(frames, axis=0)
    evaluate("mean", avg, repeated)
    finish()
    save("repeat_structure", repeat_structure)
    out.finish("Control matched. Replay counts, seed ranges, prices and balances checked.")


if __name__ == "__main__":
    main()
