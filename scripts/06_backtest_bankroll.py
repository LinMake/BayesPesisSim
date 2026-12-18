# %% 06 backtest bankroll
if __name__ == "__main__":
    from math import prod
    from tqdm import tqdm
    from bayespesissim.betting.odds import priced
    from bayespesissim.betting.bankroll import backtest
    from bayespesissim.bayesian.uncertainty import bootstrap
    from bayespesissim.visualization.bankroll import plot
    from bayespesissim.config import MODEL, settings

    frame = priced()
    config = settings("betting")
    draws = bootstrap(frame.index) if any(config["support"]) else None
    total = prod(len(config[key]) for key in ("support", "edges", "caps", "fractions"))
    with tqdm(total=total, desc="Bankroll strategies", unit="strategy") as bar:
        summary, bets, paths = backtest(frame, draws, progress=bar)
    summary.to_csv(MODEL / "bankroll.csv", index=False)
    bets.to_csv(MODEL / "bets.csv")
    paths.to_csv(MODEL / "daily.csv")
    plot(paths, MODEL / "bankroll.png")
    print(summary.to_string(index=False))
