"""Aggregate independent seed replicates and the first-base intervention sequence."""
import numpy as np
import pandas as pd
from bayespesissim.betting.bankroll import settle
from .joint_matches import ROOT, completed
from .common import Snapshot
from .metrics import binary, paired
from .first_attempt import MODELS
from .runner_seeds import SEEDS

CONTROL = "TrackRun2"
CANDIDATES = [CONTROL, *MODELS]
PAIR = CANDIDATES[:2]
REPEATED = [*PAIR, "TryContext", "TryBatter"]


def main():
    out = Snapshot("FirstComparison")
    cfg = out.config["research"]
    original = completed(ROOT, "JointMatchSim")
    sim = completed(ROOT, "FirstAttemptSim0")
    audit = completed(ROOT, "FirstAttemptAudit0")
    streams = [original, *(completed(ROOT, f"RunnerSeedSim{i}") for i in SEEDS)]

    def read(folder, name):
        return pd.read_csv(out.source(folder / (name + ".csv")))

    def save(name, table):
        out.write(name, pd.DataFrame(table).round(8))

    for year in range(2023, 2027):
        file = f"{year}_Runner1.csv"
        if out.source(original / file).read_bytes() != out.source(sim / file).read_bytes():
            raise ValueError(f"Runner1 changed in {year}")
    for key in ["conditional", "labels", "coverage"]:
        save(key, read(audit, key))
    reference = read(original, "forecasts").set_index("game_id")
    prices = read(original, "prices").set_index("game_id")
    if len(reference) != 900 or len(prices) != 442 or not prices.index.is_unique:
        raise ValueError("Check fixture coverage")
    keys = ["year", "day", "result"]
    forecasts = []
    for i, folder in enumerate(streams + [sim]):
        f = read(folder, "forecasts").set_index("game_id")
        pd.testing.assert_frame_equal(f[keys], reference[keys])
        p = read(folder, "prices").set_index("game_id")
        cols = keys + ["odds_home", "odds_away"]
        pd.testing.assert_frame_equal(p[cols], prices[cols])
        if i < len(streams):
            trial = completed(ROOT, f"FirstAttemptSim{i}")
            extra = read(trial, "forecasts").set_index("game_id")
            pd.testing.assert_frame_equal(extra[keys], reference[keys])
            other = read(trial, "prices").set_index("game_id")
            pd.testing.assert_frame_equal(other[cols], prices[cols])
            f[REPEATED[2:]] = extra[REPEATED[2:]]
        forecasts.append(f)
    prices.day = pd.to_datetime(prices.day)
    prices = prices.reset_index().sort_values(["day", "game_id"]).set_index("game_id")
    metrics, comparisons, bankroll = [], [], []

    def score(stream, frame, models):
        if not frame.index.is_unique or not frame[models].apply(lambda x: x.between(0, 1)).all().all():
            raise ValueError("Invalid forecasts")
        for model in models:
            for period, group in [("all", frame), *frame.groupby("year")]:
                metrics.append(dict(stream=stream, model=model, year=period,
                                    **binary(group.result, group[model])[0]))
        for prev, model in zip(models, models[1:]):
            if frame[prev].equals(frame[model]):
                raise ValueError("Inactive " + model)
            for ref in dict.fromkeys([prev, *PAIR]):
                if ref != model:
                    comparisons.append(dict(stream=stream, model=model, reference=ref,
                                            adjacent=ref == CANDIDATES[CANDIDATES.index(model)-1],
                                            **paired(frame, model, ref, cfg)))
        # Settle the mean probabilities afresh. Never average wealth paths.
        for period, data in [("all", prices), *prices.groupby("year")]:
            for model in models:
                prob = frame.loc[data.index, model]
                for cap in (0.05, 0.10):
                    for edge in (0, 0.05, 0.10, 0.15, 0.20):
                        for fraction in (0.25, 0.5, 1.0):
                            bets, w = settle(data, prob, 1-prob, edge, cap, fraction, 1000)
                            if not np.isclose(1000 + bets.profit.sum(), w.iloc[-1]):
                                raise ValueError("Balance mismatch")
                            row = dict(stream=stream, model=model, year=period, cap=cap,
                                       edge=edge, fraction=fraction, bets=len(bets),
                                       final=w.iloc[-1], drawdown=1-(w/w.cummax().clip(lower=1000)).min())
                            if (edge, cap, fraction) == (0.1, 0.05, 0.25):
                                good = data[data.payout <= 1]
                                home = prob.loc[good.index]
                                _, path = settle(good, home, 1-home, edge, cap, fraction, 1000)
                                row["filtered"] = path.iloc[-1]
                            bankroll.append(row)

    for i, f in enumerate(forecasts[:-1]):
        if any(f[m].equals(earlier[m]) for earlier in forecasts[:i] for m in REPEATED):
            raise ValueError("Repeated simulation stream")
        if i:
            score(str(i), f, REPEATED)
    primary = forecasts[-1].copy()
    primary[CONTROL] = reference[CONTROL]
    score("0", primary, CANDIDATES)
    stability = []
    for label, tables in [("new", forecasts[1:-1]), ("pooled", forecasts[:-1])]:
        avg = reference[keys].copy()
        avg[REPEATED] = np.mean([d[REPEATED].to_numpy() for d in tables], axis=0)
        score(label, avg, REPEATED)
        for model in REPEATED:
            p = np.stack([d.loc[prices.index, model].to_numpy() for d in tables])
            home = prices.odds_home.to_numpy() * p
            away = prices.odds_away.to_numpy() * (1 - p)
            picks = np.where(np.maximum(home, away) - 1 >= 0.1,
                             np.where(home >= away, 1, -1), 0)
            for period, group in [("all", prices), *prices.groupby("year")]:
                ix = prices.index.get_indexer(group.index)
                count = (picks[:, ix] != 0).sum(axis=0)
                stability.append(dict(
                    stream=label, model=model, year=period, n=len(ix),
                    mean_probability_sd=p[:, ix].std(axis=0, ddof=1).mean(),
                    ever_bet=(count > 0).sum(), always_bet=(count == len(tables)).sum(),
                    inconsistent=(np.ptp(picks[:, ix], axis=0) != 0).sum()
                ))
    save("stability", stability)
    save("metrics", metrics)
    save("pairs", comparisons)
    b = pd.DataFrame(bankroll)
    save("policy", b[b.filtered.notna()])
    grid = b.pivot(index=["stream", "year", "edge", "cap", "fraction"],
                   columns="model", values="final")[CANDIDATES]
    if grid.count().sum() != 90 * (len(CANDIDATES) + len(REPEATED) * (len(SEEDS) + 2)):
        raise ValueError("Incomplete grid")
    save("grid", grid.round(2).reset_index())
    out.finish("Same markets and fixtures. Original Runner1 reproduced exactly.")


if __name__ == "__main__":
    main()
