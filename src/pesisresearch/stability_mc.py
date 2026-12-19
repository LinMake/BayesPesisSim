"""Check matched Monte Carlo replicates and settle the pooled probabilities afresh."""
import json
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from bayespesissim.config import OUTPUT
from .archive import completed
from .bankroll import evaluate_bankroll
from .common import Snapshot
from .metrics import evaluate


def overlap(a, b):
    # A side reversal is both a lost pick and a new pick.
    left, right = [set(zip(f.game_id, f.home)) for f in (a, b)]
    common = len(left & right)
    return dict(
        left=len(left),
        right=len(right),
        shared=common,
        changed=len(left ^ right),
        overlap=common / max(1, len(left | right)),
    )


def pair(out, labels, models, trials):
    paths = [completed(OUTPUT / "research", label) for label in labels]
    meta = [
        json.loads(out.source(p / "manifest.json").read_text())["config"]["research"] for p in paths
    ]
    if [m["simulation_seed"] for m in meta] != [42, 9137] or any(
        m["trials"] != trials for m in meta
    ):
        raise ValueError("Check seed order and trial counts")

    def load(file):
        return [
            pd.read_csv(
                out.source(p / (file + ".csv")),
                parse_dates=["day"] if file == "forecasts" else None,
            )
            for p in paths
        ]

    a, b = load("forecasts")
    keys = ["game_id", "day", "year", "result", "phase_label", "segment"]
    pd.testing.assert_frame_equal(a[keys], b[keys])
    if a.game_id.duplicated().any() or len(a) != 900:
        raise ValueError("Unexpected fixtures")
    prices = load("prices")
    cols = ["game_id", "odds_home", "odds_away", "result"]
    pd.testing.assert_frame_equal(prices[0][cols], prices[1][cols])
    events = load("events")
    fixed = [
        e[e.model.isin(models)].sort_values(["model", "year"]).reset_index(drop=True)
        for e in events
    ]
    pd.testing.assert_frame_equal(*fixed, check_exact=True)
    bets = load("bets")
    report = load("bankroll")
    rows = []
    for model in models:
        gap = (a[model] - b[model]).abs()

        def select(frame):
            return frame[
                (frame.model == model) & (frame.year == "all") & (frame.support == 0)
            ].copy()

        ledgers = list(map(select, bets))
        policies = list(map(select, report))
        for row in policies[0].itertuples():

            def take(frame):
                return frame[
                    (frame.edge == row.edge)
                    & (frame.cap == row.cap)
                    & (frame.fraction == row.fraction)
                ]

            second = take(policies[1]).final.item()
            picks = overlap(*map(take, ledgers))
            rows.append(
                dict(
                    model=model,
                    trials=trials,
                    edge=row.edge,
                    cap=row.cap,
                    fraction=row.fraction,
                    mad=gap.mean(),
                    p95=gap.quantile(0.95),
                    **picks,
                    first=row.final,
                    second=second,
                    balance_gap=abs(second - row.final)
                )
            )
    if len(rows) != len(models) * 30:
        raise ValueError("Incomplete strategy comparison")
    pooled = a[keys].copy()
    pooled[models] = (a[models] + b[models]) / 2
    return pooled.set_index("game_id"), pd.DataFrame(rows), fixed[0], prices[0][cols]


def run(mode):
    out = Snapshot(mode + "pool")
    models = ["H00", "HB3", "HB5"] if mode == "MC" else ["H00", "HB3", "HB3out"]
    g, summary, events, prices = pair(out, [mode + "42", mode + "9137"], models, 5000)
    if mode == "MC":
        old, earlier, control, odds = pair(out, ["HB", "HBrep"], models, 1000)
        pd.testing.assert_frame_equal(events, control, check_exact=True)
        pd.testing.assert_frame_equal(prices, odds)
        pd.testing.assert_index_equal(old.index, g.index)
        summary = pd.concat([earlier, summary])
    else:
        previous = completed(OUTPUT / "research", "MCpool")
        controls = pd.read_csv(out.source(previous / "forecasts.csv")).set_index("game_id")
        pd.testing.assert_frame_equal(
            controls[["H00", "HB3"]], g[["H00", "HB3"]], atol=1e-14, rtol=0
        )
    out.write("seed_overlap", summary)
    cfg = out.config["research"]
    cfg.update(
        experiment=mode + "pool",
        reference="H00" if mode == "MC" else "HB3",
        trials=10000,
        seeds=[42, 9137],
    )
    out.config["betting"]["support"] = [0]
    out.write("forecasts", g.reset_index())
    out.write("events", events)
    evaluate(out, g, models, cfg)
    evaluate_bankroll(out, g, models)
    out.finish(
        "Two equal batches pooled before thresholding and staking. Conditional event forecasts agree."
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=["MC", "OS"])
    run(parser.parse_args().mode)
