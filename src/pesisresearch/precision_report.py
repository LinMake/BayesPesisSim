"""Build publication tables without fixture-level odds or identifiable records."""
from argparse import ArgumentParser

import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot
from .increments import compare


def report(mode):
    out = Snapshot(mode + "tables")

    def read(label, file):
        p = completed(OUTPUT / "research", mode + label)
        return pd.read_csv(out.source(p / (file + ".csv")))

    def save(name, data):
        out.write(mode + "-" + name, data.round(7))

    save("noise", read("noise", "noise"))
    save("seeds", read("pool", "seed_overlap"))
    frames = []
    scores = []
    for run in ["42", "9137", "pool"]:
        money = read(run, "bankroll")
        if len(money) != 270:
            raise ValueError("Missing or repeated policies")
        frames.append(money.assign(run=run))
        metrics = read(run, "metrics")
        scores.append(metrics[metrics.segment == "all"].assign(run=run))
    balances = pd.concat(frames).pivot(
        index=["year", "fraction", "edge", "cap"], columns=["run", "model"], values="final"
    )
    balances.columns = ["_".join(col) for col in balances.columns]
    save("balances", balances.round(2).reset_index())
    cols = ["run", "year", "model", "n", "log_loss", "brier", "auc", "ece"]
    save("scores", pd.concat(scores)[cols])
    save("paired", read("pool", "paired"))
    if mode == "OS":
        save("development", read("42", "development"))
        rows, changes = compare(out, "OS42", "HB3", "HB3out")
        # Conditional event probabilities are deterministic across seeds.
        save("events", pd.DataFrame(rows).query("unit=='event'"))
    out.finish("Aggregate seed comparisons and pooled balances for 30 policies.")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=["MC", "OS"])
    report(parser.parse_args().mode)
