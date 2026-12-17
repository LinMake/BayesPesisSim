# %% 06 backtest bankroll
if __name__ == "__main__":
    from bayespesissim.betting.odds import priced
    from bayespesissim.betting.bankroll import backtest
    from bayespesissim.bayesian.uncertainty import bootstrap
    from bayespesissim.visualization.bankroll import plot
    from bayespesissim.config import MODEL, settings

    frame = priced()
    draws = bootstrap(frame.index) if any(settings("betting")["support"]) else None
    summary, bets, paths = backtest(frame, draws)
    summary.to_csv(MODEL / "bankroll.csv", index=False)
    bets.to_csv(MODEL / "bets.csv")
    paths.to_csv(MODEL / "daily.csv")
    plot(paths, MODEL / "bankroll.png")
    print(summary.to_string(index=False))
