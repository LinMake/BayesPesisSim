# %% Convert the two private Superpesis workbooks before running step 06.
"""Run with the bayespesis interpreter. Install the Excel reader with conda install openpyxl."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from bayespesissim.config import MODEL, REPLAY, ROOT

DOWNLOADS = Path.home() / "Downloads"
# Match the provider's season-specific IDs, not the persistent club IDs.
TEAMS = {
    2025: {14291:"Kouvola",14295:"Sotkamo",14296:"Vimpeli",14288:"Joensuu",
           14293:"Tampere",14289:"Kempele",14290:"Kitee",14285:"Hyvinkaa",
           14294:"Raahe",14283:"Alajarvi",14286:"Imatra",14284:"Hamina"},
    2026: {16795:"Alajärvi",16796:"Hyvinkää",16797:"Imatra",16798:"Joensuu",
           16799:"Kempele",16800:"Kitee",16801:"Kouvola",16802:"Tampere",
           16803:"Raahe",16804:"Sotkamo",16805:"Vimpeli",16806:"Koskenkorva"},
}
KEY = ["day", "home", "away"]
PRICES = ["odds_home", "odds_away"]


def read_book(year, folder):
    if year == 2025:
        rows = pd.read_excel(folder / "matches_2025.xlsx", sheet_name="Matches")
        rows = rows.rename(columns={"date": "day", "home_win_odds": "odds_home",
                                    "away_win_odds": "odds_away"})
    else:
        rows = pd.read_excel(folder / "superpesis_2026_odds_finished.xlsx",
                             sheet_name="Odds entry", header=5)
        rows = rows.rename(columns={"Match date": "day", "Home team": "home",
                                    "Away team": "away", "Game ID": "book_id",
                                    "Home incl. OT": "odds_home", "Away incl. OT": "odds_away"})
    rows["day"] = pd.to_datetime(rows.day).dt.normalize()
    for side in ["home", "away"]:
        rows[side] = rows[side].str.strip()
    if rows[KEY].isna().any().any() or not rows.day.dt.year.eq(year).all():
        raise ValueError(f"{year} workbook has incomplete fixtures or incorrect dates")
    for col in PRICES:
        text = rows[col].astype("string").str.strip().str.replace(",", ".", regex=False)
        rows[col] = pd.to_numeric(text, errors="raise").astype(float)
    return rows


def convert(year, games, rows):
    fixtures = games.loc[games.year == year].copy()
    for side in ["home", "away"]:
        fixtures[side] = fixtures[side + "_team"].map(TEAMS[year])
    if fixtures[KEY].isna().any().any():
        raise ValueError(f"Unknown team or date in {year} reconstruction")

    # Outer join makes coverage gaps visible in both directions. Never reverse a fixture.
    joined = fixtures[KEY + ["game_id", "result"]].merge(
        rows, how="outer", on=KEY, validate="1:1", indicator=True
    )
    matched = joined._merge.eq("both")
    if year == 2026:
        # Only the unmodelled fixtures in this template have blank IDs.
        bad = joined.book_id.notna() & joined.book_id.ne(joined.game_id)
        bad |= matched & joined.book_id.isna()
    else:
        # Tied period scores cannot identify the eventual winner.
        bad = matched & joined.home_score.ne(joined.away_score) & (
            joined.home_score.gt(joined.away_score) != joined.result
        )
    prices = joined[PRICES]
    missing = prices.isna().all(axis=1)
    bad |= ~missing & ~(np.isfinite(prices) & prices.gt(1)).all(axis=1)
    if bad.any():
        raise ValueError(f"Check IDs, scores or odds in {year}:\n{joined.loc[bad, KEY + PRICES]}")
    keep = matched & ~missing
    print(year, "accepted", keep.sum(), "workbook only", (joined._merge == "right_only").sum(),
          "prediction only", (joined._merge == "left_only").sum(), "unpriced", (matched & missing).sum())
    print(joined.loc[~keep, KEY + ["_merge"]].to_string(index=False))
    result = joined.loc[keep, ["game_id", "day", "result"] + PRICES].copy()
    result[["game_id", "result"]] = result[["game_id", "result"]].astype(int)
    payout = 1 / (1 / result[PRICES]).sum(axis=1)
    print(f"Average payout {payout.mean():.2%}")
    unusual = (payout < .85) | (payout > 1)
    if unusual.any():
        print("Review unusual payouts", result.loc[unusual, "game_id"].tolist())
    # Guard the original snapshot against unnoticed dropped fixtures or changed names.
    if len(result) != {2025: 220, 2026: 222}[year]:
        raise ValueError(f"Unexpected {year} coverage. Review the exclusions above.")
    return result


def main(folder=DOWNLOADS):
    games = pd.read_csv(REPLAY / "matches.csv", parse_dates=["day"])
    games = games.loc[games.year.isin(TEAMS)]
    predictions = pd.read_csv(MODEL / "predictions.csv", parse_dates=["day"])
    predictions = predictions.loc[predictions.year.isin(TEAMS)]
    for frame in (games, predictions):
        if not frame.game_id.is_unique or not frame.result.isin([0, 1]).all():
            raise ValueError("Duplicate game ID or invalid result")
    keys = ["game_id", "day", "year", "result"]
    check = games[keys].merge(predictions[keys], how="outer", indicator=True)
    if not check._merge.eq("both").all():
        raise ValueError(f"Prediction and reconstruction mismatch:\n{check[check._merge != 'both']}")
    odds = pd.concat([convert(y, games, read_book(y, folder)) for y in TEAMS])
    target = ROOT / "data" / "odds.csv"
    target.parent.mkdir(exist_ok=True)
    # Preserve an existing validated file if conversion or writing fails.
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        odds.sort_values(["day", "game_id"]).to_csv(path, index=False, date_format="%Y-%m-%d")
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)
    print(f"Saved {len(odds)} matches to {target}")


if __name__ == "__main__":
    main()
