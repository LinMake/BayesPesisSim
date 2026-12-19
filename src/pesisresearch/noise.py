"""Conditional Monte Carlo sensitivity, holding outcomes and prices fixed."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from bayespesissim.config import OUTPUT
from bayespesissim.betting.bankroll import kelly, settle
from .archive import completed
from .common import Snapshot


def paths(f, p):
    """Vector of terminal balances. Columns are independent noisy versions of the forecast."""
    if not f.day.is_monotonic_increasing:
        raise ValueError("Dates must be sorted")
    start = np.flatnonzero(~f.day.duplicated())
    home = f.odds_home.to_numpy()[:, None]
    away = f.odds_away.to_numpy()[:, None]
    side = home * p >= away * (1 - p)
    price = np.where(side, home, away)
    stake = kelly(price, np.where(side, p, 1 - p), 0.25, 0.05, 0.1)
    net = stake * (price * (side == f.result.to_numpy()[:, None]) - 1)
    pnl = np.add.reduceat(net, start, axis=0)
    exposure = np.add.reduceat(stake, start, axis=0)
    return 1000 * np.prod(1 + pnl / np.maximum(1, exposure), axis=0), np.where(
        stake > 0, np.where(side, 1, -1), 0
    )


def study(mode):
    out = Snapshot(mode + "noise")
    root = completed(OUTPUT / "research", mode + "pool")
    f = pd.read_csv(out.source(root / "prices.csv")).set_index("game_id")
    models = ["H00", "HB3", "HB5"] if mode == "MC" else ["HB3out"]
    rows = []
    for name in models:
        p = f[name].to_numpy()[:, None]
        original, picks = paths(f, p)
        reference = settle(f, f[name], 1 - f[name], 0.1, 0.05, 0.25, 1000)[1]
        np.testing.assert_allclose(original[0], reference.iloc[-1])
        for n in (1000, 5000, 10000, 50000, 100000):
            rng = np.random.default_rng(20261219 + n)
            balances = []
            changes = []
            for _ in range(20):
                simulated = rng.binomial(n, p, size=(len(f), 250)) / n
                wealth, selection = paths(f, simulated)
                balances.extend(wealth)
                changes.extend((selection != picks).sum(axis=0))
            lo, mid, hi = np.percentile(balances, [5, 50, 95])
            rows.append(
                dict(
                    model=name,
                    n=n,
                    pooled=original[0],
                    p05=lo,
                    median=mid,
                    p95=hi,
                    mean_changed_games=np.mean(changes),
                    above_initial=np.mean(np.array(balances) > 1000),
                )
            )
    out.write("noise", rows)
    out.finish(
        "5000 conditional binomial resamples per count. No sampling of actual results or fitting uncertainty."
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=["MC", "OS"])
    study(parser.parse_args().mode)
