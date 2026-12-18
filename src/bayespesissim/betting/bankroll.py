"""Daily settlement with simultaneous exposure and optional uncertainty bounds."""
import numpy as np
import pandas as pd
from itertools import product
from bayespesissim.config import settings


def kelly(price, probability, fraction, cap, threshold):
    """Edge is expected return per unit staked. Apply the cap after fractional Kelly."""
    if not (0 < fraction <= 1 and 0 < cap <= 1 and threshold >= 0):
        raise ValueError("Invalid staking policy")
    if not np.all(np.isfinite(price) & (price > 1)) or not np.all(
        (probability >= 0) & (probability <= 1)
    ):
        raise ValueError("Invalid probability or price")
    edge = probability * price - 1
    return np.where(edge >= threshold, np.clip(fraction * edge / (price - 1), 0, cap), 0.0)


def settle(frame, home, away, edge, cap, fraction, initial):
    """Use independent lower bounds on both sides. Never bet an artificial complement."""
    if (
        not frame.index.is_unique
        or not frame.result.isin([0, 1]).all()
        or frame.day.isna().any()
        or initial <= 0
    ):
        raise ValueError("Invalid ledger inputs")
    choose = frame.odds_home * home >= frame.odds_away * away
    price = frame.odds_home.where(choose, frame.odds_away)
    probability = np.where(choose, home, away)
    stakes = pd.Series(kelly(price, probability, fraction, cap, edge), index=frame.index)
    stakes /= stakes.groupby(frame.day).transform("sum").clip(lower=1)
    won = choose.eq(frame.result)
    returns = stakes * (price * won - 1)
    wealth = initial * (1 + returns.groupby(frame.day).sum()).cumprod()
    opening = frame.day.map(wealth.shift(fill_value=initial))
    bets = pd.DataFrame(
        dict(
            day=frame.day,
            home=choose,
            price=price,
            probability=probability,
            stake=stakes * opening,
            won=won,
            profit=returns * opening,
        )
    )
    return bets[stakes > 0], wealth


def backtest(frame, draws=None, *, progress=None):
    """Reset each annual account and additionally report continuous wealth."""
    config = settings("betting")
    rows = []
    ledgers = []
    paths = []
    for support in config["support"]:
        if support:
            if draws is None:
                continue
            if not 0.5 < support < 1:
                raise ValueError("Support must exceed one half and be below one")
            lo, hi = np.quantile(draws, [1 - support, support], axis=0)
            home, away = lo, 1 - hi
        else:
            home, away = frame.roles, 1 - frame.roles
        data = frame.assign(lower_home=home, lower_away=away)
        for edge, cap, fraction in product(config["edges"], config["caps"], config["fractions"]):
            for year, season in [("all", data), *data.groupby("year")]:
                bets, balance = settle(
                    season,
                    season.lower_home,
                    season.lower_away,
                    edge,
                    cap,
                    fraction,
                    config["initial_bankroll"],
                )
                drawdown = 1 - min(
                    balance / balance.cummax().clip(lower=config["initial_bankroll"])
                )
                rows.append(
                    [year, support, edge, cap, fraction, len(bets), balance.iloc[-1], drawdown]
                )
                if year == "all":
                    tags = dict(support=support, edge=edge, cap=cap, fraction=fraction)
                    ledgers.append(bets.assign(**tags))
                    paths.append(balance.rename("balance").to_frame().assign(**tags))
            if progress is not None:
                progress.update()
    return (
        pd.DataFrame(rows, columns="year support edge cap fraction bets final drawdown".split()),
        pd.concat(ledgers),
        pd.concat(paths),
    )
