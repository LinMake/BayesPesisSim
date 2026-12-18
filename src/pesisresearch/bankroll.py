"""Comparable ledgers using step 06 settlement and the exact saved draw order."""
from hashlib import sha256
from itertools import product
import numpy as np
import pandas as pd
from tqdm import tqdm
from bayespesissim.config import ROOT, MODEL, FEATURES, REPLAY
from bayespesissim.betting.bankroll import settle


def cached(out, ids):
    # Mirror uncertainty.bootstrap without creating any files or scheduling missing draws.
    sim = out.config["simulation"]
    key = sha256(
        str((list(ids), out.config["model"], sim["seed"], sim["trials_per_draw"])).encode()
    )
    for path in [
        MODEL / "states.parquet",
        FEATURES / "line.csv",
        REPLAY / "matches.csv",
        REPLAY / "halves.csv",
        *sorted((ROOT / "src/bayespesissim").rglob("*.py")),
    ]:
        key.update(out.source(path).read_bytes())
    folder = MODEL / "checkpoints" / key.hexdigest()
    files = [folder / f"{i}.npy" for i in range(sim["bootstrap_draws"])]
    if not all(p.is_file() for p in files):
        print("No complete matching step 06 cache. Reporting unfiltered strategies only.")
        return None
    data = np.stack([np.load(p, allow_pickle=False) for p in files])
    if data.shape != (len(files), len(ids)) or not ((data >= 0) & (data <= 1)).all():
        raise ValueError("Invalid cached refits")
    out.inputs[str(folder)] = sha256(data.tobytes()).hexdigest()
    return data


def describe(b, path, initial):
    profit = b.profit.sum()
    turnover = b.stake.sum()
    if not np.isclose(initial + profit, path.iloc[-1]):
        raise ValueError("Ledger does not reconcile")
    wins = b.profit[b.profit > 0].nlargest(5)
    return dict(
        bets=len(b),
        final=path.iloc[-1],
        profit=profit,
        turnover=turnover,
        roi=profit / turnover if turnover else np.nan,
        avg_odds=b.price.mean(),
        avg_edge=(b.price * b.probability - 1).mean(),
        drawdown=1 - (path / path.cummax().clip(lower=initial)).min(),
        losing_streak=int((~b.won).groupby(b.won.cumsum()).sum().max()) if len(b) else 0,
        top5_profit=wins.sum(),
        profit_without_top5_fixed_stakes=profit - wins.sum(),
    )


def evaluate_bankroll(out, g, models):
    odds = ROOT / "data/odds.csv"
    if not odds.exists():
        return "Unavailable. Run 05b to add prices."
    prices = pd.read_csv(out.source(odds), parse_dates=["day"]).set_index(
        "game_id", verify_integrity=True
    )
    data = g.loc[prices.index].copy()
    if not data.day.equals(prices.day) or not data.result.eq(prices.result).all():
        raise ValueError("Odds date or outcome conflict")
    cols = ["odds_home", "odds_away"]
    if not (np.isfinite(prices[cols]) & prices[cols].gt(1)).all().all():
        raise ValueError("Invalid decimal odds")
    data = data.join(prices[cols]).sort_values(["day", "game_id"])
    if set(data.year) != set(out.config["research"]["priced_years"]):
        raise ValueError("Missing or unexpected odds seasons")
    data["payout"] = 1 / (1 / data.odds_home + 1 / data.odds_away)
    out.write("prices", data.reset_index())
    cfg = out.config["betting"]
    draws = cached(out, data.index) if any(cfg["support"]) and "roles" in models else None
    rows, ledgers, daily = [], [], []
    initial = cfg["initial_bankroll"]
    for model in tqdm(models, desc="Bankroll comparisons"):
        for support in cfg["support"]:
            if support:
                if draws is None or model != "roles":
                    continue
                lo, hi = np.quantile(draws, [1 - support, support], axis=0)
                table = data.assign(lower_home=lo, lower_away=1 - hi)
            else:
                table = data.assign(lower_home=data[model], lower_away=1 - data[model])
            for edge, cap, fraction in product(cfg["edges"], cfg["caps"], cfg["fractions"]):
                for year, f in [("all", table), *table.groupby("year")]:
                    tags = dict(
                        model=model,
                        year=year,
                        support=support,
                        edge=edge,
                        cap=cap,
                        fraction=fraction,
                    )
                    b, w = settle(f, f.lower_home, f.lower_away, edge, cap, fraction, initial)
                    rows.append(dict(**tags, **describe(b, w, initial)))
                    if year == "all":
                        ledgers.append(b.reset_index().assign(**tags))
                        daily.append(w.rename("balance").reset_index().assign(**tags))
    report = pd.DataFrame(rows)
    out.write("bankroll", report)
    # Detect a changed baseline without applying an old ledger to new candidates.
    previous = MODEL / "bankroll.csv"
    comparison = "No step 06 reference comparison."
    if previous.exists() and out.config["research"]["experiment"] == "H00" and "roles" in models:
        old = pd.read_csv(out.source(previous), dtype={"year": str})
        fresh = report[report.model == "roles"].copy()
        fresh["year"] = fresh.year.astype(str)
        keys = ["year", "support", "edge", "cap", "fraction"]
        check = fresh.merge(old, on=keys, suffixes=("", "_06"), how="left", validate="1:1")
        for field in ("bets", "final", "drawdown"):
            check[field + "_ok"] = np.isclose(
                check[field], check[field + "_06"], atol=1e-8, rtol=1e-10
            )
        out.write("step06_check", check)
        passed = check[["bets_ok", "final_ok", "drawdown_ok"]].all(axis=1).sum()
        comparison = f"Step 06 roles comparisons passed: {passed}/{len(check)}."
    out.write("daily", pd.concat(daily))
    ledger = pd.concat(ledgers, ignore_index=True)
    out.write("bets", ledger)
    ledger["edge_band"] = pd.cut(
        ledger.price * ledger.probability - 1, [0, 0.05, 0.1, 0.15, 0.2, np.inf], right=False
    )
    bands = (
        ledger.groupby(["model", "support", "edge", "cap", "fraction", "edge_band"], observed=True)
        .agg(bets=("stake", "size"), turnover=("stake", "sum"), profit=("profit", "sum"))
        .reset_index()
    )
    bands["roi"] = bands.profit / bands.turnover
    out.write("edge_returns", bands)
    primary = report.query("support==0 and edge==0.10 and cap==0.05 and fraction==0.25")
    out.write("reference_strategy", primary)
    return (
        f"{len(data)} priced fixtures. Above 100% payout: {data.index[data.payout>1].tolist()}. "
        f"Compatible roles draws: {0 if draws is None else len(draws)}. {comparison} "
        "Only roles can use its own uncertainty draws. See reference_strategy.csv for the fixed policy."
    )
