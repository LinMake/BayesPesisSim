"""The simulation does not require market data."""
import pandas as pd
from bayespesissim.config import MODEL, ROOT


def priced():
    prices = pd.read_csv(ROOT / "data/odds.csv", parse_dates=["day"])
    predictions = pd.read_csv(MODEL / "predictions.csv", parse_dates=["day"])
    frame = prices.merge(predictions, on=["game_id", "day", "result"], validate="1:1")
    if (
        frame.empty
        or len(frame) != len(prices)
        or not (frame[["odds_home", "odds_away"]] > 1).all().all()
    ):
        raise ValueError("Check match IDs, dates, outcomes and decimal odds")
    frame["market"] = frame.odds_away / (frame.odds_home + frame.odds_away)
    frame["payout"] = 1 / (1 / frame.odds_away + 1 / frame.odds_home)
    if (frame.payout > 1).any():
        print(
            "Check price pairs above 100% payout", frame.loc[frame.payout > 1, "game_id"].tolist()
        )
    return frame.sort_values(["day", "game_id"]).set_index("game_id")
