"""Freeze and evaluate existing forecasts. This stage never fits a predictive model."""
import numpy as np
import pandas as pd
from bayespesissim.config import ROOT, REPLAY, MODEL, settings
from .common import Snapshot
from .metrics import evaluate, season_folds, verify_cutoffs, binary, counts
from .bankroll import evaluate_bankroll


def load_forecasts(out):
    cfg = out.config["research"]
    games = pd.read_csv(out.source(REPLAY / "matches.csv"), parse_dates=["day"]).set_index(
        "game_id", verify_integrity=True
    )
    games = games[games.year >= out.config["model"]["first_year"]]
    if not games.year.eq(games.day.dt.year).all() or not games.result.isin([0, 1]).all():
        raise ValueError("Invalid fixture calendar or winner")
    pred = pd.read_csv(out.source(MODEL / "predictions.csv"), parse_dates=["day"]).set_index(
        "game_id", verify_integrity=True
    )
    fit = pd.read_csv(out.source(MODEL / "joint_season.csv")).set_index(
        "game_id", verify_integrity=True
    )
    folds = []
    for year, train, test in season_folds(games, cfg["evaluation_years"]):
        folds.append(
            dict(
                year=year,
                prior_games=len(train),
                prior_last=train.day.max(),
                first_forecast=test.day.min(),
                last_forecast=test.day.max(),
                forecasts=len(test),
            )
        )
    out.write("folds", folds)
    expected = games[games.year.isin(cfg["evaluation_years"])]
    if (
        set(expected.index) != set(pred.index)
        or not pred[["day", "year", "result"]]
        .eq(expected.loc[pred.index, ["day", "year", "result"]])
        .all()
        .all()
    ):
        raise ValueError("Predictions and official fixtures must match exactly")
    models = list(pred.columns.difference(["day", "year", "result"]))
    if cfg["reference"] not in models:
        raise ValueError("No reference probability")
    pred["cutoff_day"] = games.day.min() + pd.to_timedelta(fit.loc[pred.index, "cutoff"], unit="D")
    verify_cutoffs(pred)
    pred["phase_label"] = "phase_" + expected.phase.astype(str)
    # Keep every game on the same local date in the same descriptive segment.
    percentile = pred.groupby("year").day.rank(pct=True, method="average")
    pred["segment"] = np.select([percentile <= 0.1, percentile > 0.9], ["early", "late"], "middle")
    benchmark = ROOT / "data/benchmark.csv"
    if benchmark.exists():
        frozen = pd.read_csv(out.source(benchmark)).set_index("game_id", verify_integrity=True)
        if set(frozen.index) != set(pred.index):
            raise ValueError("Incomplete frozen 22/6 comparator")
        pred["frozen22_6"] = frozen.probability
        models.append("frozen22_6")
    else:
        print("No private 22/6 comparator. Reporting simulator models only.")
    return pred.sort_values(["day", "game_id"]), models


def event_diagnostics(out):
    """Prior-year empirical transitions, conditional on observed states and slots.
    These are diagnostics of the population tables, not simulated player forecasts.
    """
    cfg = out.config["research"]
    a = pd.read_parquet(out.source(MODEL / "states.parquet"))
    a = a[a.usable].copy()
    a["group"] = np.select([a.slot <= 3, a.slot <= 6, a.slot <= 9], [0, 1, 2], 3)
    a["outcome"] = a.runs * 25 + a.t
    rows, details = [], []

    def frequencies(frame):
        table = np.zeros((24, 125))
        np.add.at(table, (frame.s, frame.outcome), 1)
        return table

    for year, train, test in season_folds(
        a.rename(columns={"date": "day"}), cfg["evaluation_years"]
    ):
        overall = frequencies(train)
        if (overall.sum(axis=1) == 0).any():
            raise ValueError("Missing state in historical table")
        overall /= overall.sum(axis=1, keepdims=True)
        for group, part in test.groupby("group"):
            local = frequencies(train[train.group == group]) + 120 * overall
            local /= local.sum(axis=1, keepdims=True)
            for name, table in [("population", overall), ("role", local)]:
                # Evaluate observed joint outcomes, including unseen outcomes.
                probs = table[part.s.to_numpy()]
                labels = part.outcome.to_numpy()
                actual = probs[np.arange(len(part)), labels]
                rows.append(
                    dict(
                        year=year,
                        role=group,
                        table=name,
                        n=len(part),
                        unseen=int((actual == 0).sum()),
                        log_loss=-np.log(actual.clip(1e-10)).mean(),
                        brier=((probs ** 2).sum(axis=1) - 2 * actual + 1).mean(),
                    )
                )
                for event, truth, p in [
                    ("any_run", part.runs > 0, probs[:, 25:].sum(axis=1)),
                    ("end_turn", part.t == 24, probs[:, 24::25].sum(axis=1)),
                ]:
                    score, _ = binary(truth, np.clip(p, 0, 1), cfg["bins"])
                    details.append(dict(year=year, role=group, table=name, event=event, **score))
    out.write("event_joint", rows)
    out.write("event_binary", details)


def main():
    out = Snapshot(settings("research")["experiment"])
    cfg = out.config["research"]
    g, models = load_forecasts(out)
    out.write("forecasts", g.reset_index())
    result = evaluate(out, g, models, cfg)
    event_diagnostics(out)
    optional = []
    for level in ("player", "structure"):
        path = MODEL / (level + "_forecasts.csv")
        if not path.exists():
            optional.append(level)
            continue
        frame = pd.read_csv(out.source(path), parse_dates=["cutoff_day"])
        frame["day"] = frame.game_id.map(g.day)
        verify_cutoffs(frame)
        keys = ["game_id", "stat"] + (["player_id"] if level == "player" else [])
        if frame.duplicated(keys).any():
            raise ValueError(f"Duplicate {level} observations")
        frame["year"] = frame.day.dt.year
        out.write(
            level + "_metrics",
            pd.concat([counts(b).assign(year=y) for y, b in frame.groupby("year")]),
        )
    note = evaluate_bankroll(out, g, models)
    scores = result[(result.segment == "all") & result.year.isin(["all", "recent"])]
    table = scores[["year", "model", "n", "log_loss", "brier", "auc", "ece", "accuracy"]].to_string(
        index=False
    )
    out.finish(
        f"""# {cfg['experiment']} validation

Parent: {cfg['parent']}. Change: {cfg['change']}

{len(g)} matched rolling forecasts. Declared simulator cutoff dates checked. External 22/6 training provenance is separate.
Pooled results across all configured years and the recent seasons {cfg['priced_years']} including unpriced games

```
{table}
```

{note}

Forecast exports unavailable for {', '.join(optional) or 'no optional levels'}.
Event diagnostics condition on actual states and batting roles. They do not measure advancement intent.
These seasons have informed earlier development. No automatic promotion or evidence of prospective profitability.
"""
    )
