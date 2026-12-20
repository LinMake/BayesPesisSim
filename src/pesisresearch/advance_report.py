"""Publishable aggregate comparisons for the second and third base screens."""
from argparse import ArgumentParser

import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot
from .metrics import paired
from .second import STAGES


def report(label):
    root = OUTPUT / "research"
    folder = completed(root, label + "Run")
    out = Snapshot(label + "Tables")

    def read(file):
        return pd.read_csv(out.source(folder / (file + ".csv")))

    def save(name, data):
        out.write(label + "-" + name, data.round(7))

    # The entire control path, including runs and extra innings, must be identical.
    prior = completed(root, "Matched")
    for year in range(2023, 2027):
        name = f"{year}_HB3.csv"
        if out.source(folder / name).read_bytes() != out.source(prior / name).read_bytes():
            raise ValueError(f"Control mismatch {year}")

    matches = read("forecasts")
    events = pd.read_parquet(out.source(folder / "event_predictions.parquet"))
    events = events.rename(columns={"date": "day", "label": "result"})
    slots = read("slot_metrics")
    for (model, year), batch in slots.groupby(["model", "year"]):
        counts = batch.set_index("stat")
        observed = events[events.year == year].result
        expected = {"attempts": len(observed), "successes": observed.sum()}
        for stat, value in expected.items():
            row = counts.loc[stat]
            if abs(row.observed * row.n - value) > 1e-6 or row.missing:
                raise ValueError(f"Unmatched observed {stat} for {model} in {year}")
    save("slots", slots)
    ledgers = read("bets").query("year=='all' and fraction==0.25 and cap==0.05 and edge==0.1")
    strategy = read("reference_strategy")
    bankroll = read("bankroll")
    if (
        len(bankroll) != 90 * len(STAGES)
        or bankroll.duplicated(["year", "model", "edge", "cap", "fraction"]).any()
    ):
        raise ValueError("Check strategy coverage")
    save(
        "balances",
        bankroll.pivot(index=["year", "fraction", "edge", "cap"], columns="model", values="final")[
            STAGES
        ]
        .round(2)
        .reset_index(),
    )
    save("development", read("development"))
    save("policy", strategy)
    metrics = read("metrics").query("segment=='all'")
    ev = read("events")
    cols = ["year", "model", "n", "log_loss", "brier", "auc", "ece"]
    save("scores", pd.concat([metrics[cols].assign(unit="match"), ev[cols].assign(unit="event")]))
    pairs = []
    for unit, frame in [("event", events), ("match", matches)]:
        for i, name in enumerate(STAGES[1:]):
            for ref in dict.fromkeys(["HB3", STAGES[i]]):
                pairs.append(
                    dict(
                        unit=unit,
                        model=name,
                        reference=ref,
                        mad=(frame[name] - frame[ref]).abs().mean(),
                        **paired(frame, name, ref, out.config["research"]),
                    )
                )
    save("paired", pd.DataFrame(pairs))
    ledger = ledgers.pivot(index=["game_id", "home"], columns="model", values="profit")
    rows = []
    for name in STAGES[1:]:
        a = ledger.HB3
        b = ledger[name]
        rows.append(
            dict(
                model=name,
                added=b[a.isna()].count(),
                removed=a[b.isna()].count(),
                added_profit=b[a.isna()].sum(),
                removed_effect=-a[b.isna()].sum(),
                shared_effect=(b - a).sum(),
            )
        )
    save("bets", pd.DataFrame(rows))
    table = metrics.query("year=='all'")[cols[1:]].set_index("model").loc[STAGES]
    table["event_loss"] = ev.query("year=='all'").set_index("model").log_loss
    annual = strategy.pivot(index="model", columns="year", values="final")
    table[["2025", "2026", "combined"]] = annual[["2025", "2026", "all"]].round(2)
    table["bets"] = strategy.query("year=='all'").set_index("model").bets
    out.finish(
        f"{label} screen, HB3 controls identical. Starter match {events.starter.eq(events.batter).mean():.2%}\n"
        + table.round(6).to_string()
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("label", choices=["Second", "Third"])
    report(parser.parse_args().label)
