"""Chronological development on pre-2023 event outcomes. One decision per stage."""
from argparse import ArgumentParser
import numpy as np
import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot
from .event_study import template
from .metrics import binary
from .rates import sources


HALVES = [0, 3650, 1825, 1095, 730, 365, 180, 90, 60, 30]
STRENGTHS = [5000, 2000, 1500, 1000, 750, 500, 200, 100, 50, 20, 10, 5, 2, 0]


def choose(results, order):
    """Use paired annual loss differences, with earlier entries preferred on ties."""
    annual = results[results.year != "all"].copy()
    annual["year"] = annual.year.astype(int)
    losses = annual.pivot(index="model", columns="year", values="log_loss")
    if losses.isna().any().any() or losses.shape[1] < 2:
        raise ValueError("Incomplete development folds")
    winner = losses.mean(axis=1).idxmin()
    delta = losses.sub(losses.loc[winner], axis=1)
    summary = losses.copy()
    summary["mean"] = losses.mean(axis=1)
    summary["sd"] = losses.std(axis=1)
    summary["worst"] = losses.max(axis=1)
    summary["gain_vs_first"] = losses.loc[order[0]].mean() - summary["mean"]
    summary["delta"] = delta.mean(axis=1)
    summary["paired_se"] = delta.std(axis=1) / np.sqrt(delta.shape[1])
    eligible = summary.delta <= summary.paired_se
    selected = next(name for name in order if eligible[name])
    return selected, summary.loc[order].reset_index()


def score(test, probabilities):
    rows = []
    for name, p in probabilities.items():
        for year in [*sorted(test.year.unique()), "all"]:
            take = test.year.eq(year).values if year != "all" else np.ones(len(test), bool)
            row = binary(test.label.values[take], p[take])[0]
            rows.append(dict(model=name, year=year, **row))
    return pd.DataFrame(rows)


def prior_choice(out, stage):
    path = completed(OUTPUT / "research", "dev" + stage) / "choice.txt"
    return out.source(path).read_text().strip()


def candidates(out, stage):
    if stage == "E":
        return ["E00", "E01", "E03", "E04", "E05"]
    if stage == "T":
        level = int(prior_choice(out, "E")[1:])
        return [f"T{level}_{h}" for h in HALVES]
    base = prior_choice(out, "T")
    if stage == "B":
        return [base] + [f"B{base[1:]}_0_{k}" for k in STRENGTHS]
    if stage == "BT":
        winner = prior_choice(out, "B")
        if not winner.startswith("B"):
            raise ValueError("No individual component selected. Report B before testing decay.")
        k = int(winner.split("_")[-1])
        return [base] + [f"B{base[1:]}_{h}_{k}" for h in HALVES]
    raise ValueError(stage)


def main(stage):
    out = Snapshot("dev" + stage)
    _, data = sources(out)
    train = data[data.year < 2023]
    test = train[train.year >= 2013]
    methods = candidates(out, stage)
    out.config["research"].update(
        experiment="dev" + stage,
        methods=methods,
        first=2005,
        forecast_years=sorted(map(int, test.year.unique())),
    )
    probabilities = template(out, methods, train, test)
    results = score(test, probabilities)
    selected, summary = choose(results, methods)
    out.write("metrics", results)
    out.write("selection", summary)
    out.write(
        "predictions", test[["game_id", "date", "outs", "slot", "label"]].assign(**probabilities)
    )
    (out.folder / "choice.txt").write_text(selected)
    out.finish(
        f"""# Development {stage}

Selected {selected} using paired annual log losses, preferring the first candidate
within one paired standard error of the best. {len(test)} opportunities.
Forecast years: {sorted(test.year.unique())}. No observations from 2023 onwards.
Development predicts conditional outcomes for the observed batter. Match evaluation
uses announced slots. Report every candidate before moving forward.

```
{summary[['model','mean','sd','worst','delta','paired_se']].round(6).to_string(index=False)}
```
"""
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("stage", choices=["E", "T", "B", "BT"])
    main(parser.parse_args().stage)
