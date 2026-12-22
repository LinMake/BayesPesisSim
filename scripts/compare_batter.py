"""Evaluate the four paired issue 30 streams, once per fixture, with annual resets."""
import numpy as np
import pandas as pd

from bayespesissim.config import OUTPUT, ROOT
from pesisresearch.archive import completed
from pesisresearch.comparison_inputs import freeze_stream
from pesisresearch.bankroll import evaluate_bankroll, describe
from pesisresearch.common import Snapshot
from pesisresearch.metrics import evaluate, paired

MODELS = ["TrackRun2", "FinishContext", "FinishBatter"]


def flat(table, model, edge, initial):
    """Fixed €50 per qualifying game, same-day commitment before settlement."""
    home = table[model]
    choose = home * table.odds_home >= (1 - home) * table.odds_away
    price = table.odds_home.where(choose, table.odds_away)
    probability = home.where(choose, 1 - home)
    expected = price * probability - 1
    won = choose.eq(table.result)
    bets = pd.DataFrame(
        dict(
            day=table.day,
            price=price,
            probability=probability,
            won=won,
            stake=50.0,
            profit=50 * (price * won - 1),
        )
    )
    bets = bets.loc[(expected > 0) & (expected >= edge)]
    daily = bets.groupby("day").profit.sum().reindex(sorted(table.day.unique()), fill_value=0)
    path = initial + daily.cumsum()
    exposure = bets.groupby("day").stake.sum().reindex(path.index, fill_value=0)
    if (exposure > path.shift(fill_value=initial)).any():
        return dict(unfunded=True)
    return dict(unfunded=False, **describe(bets, path, initial))


def main(runners=False):
    models = MODELS + (["FinishRunner", "FinishBoth"] if runners else [])
    experiment = "RunnerComparison" if runners else "BatterComparison"
    out = Snapshot(experiment)
    cfg = out.config["research"]
    cfg.update(reference=models[0], methods=models, experiment=experiment)
    out.config["betting"]["support"] = [0]
    runs, differences, ledgers = [], [], []
    odds = ROOT / "data/odds.csv"
    out.source(odds)
    odds_hash = out.inputs.get(str(odds))
    structure = []
    for k in range(4):
        folder = completed(
            OUTPUT / "research", f"RunnerFinish{k}" if runners else f"BatterStudy{k}"
        )
        sources = freeze_stream(out, folder, k, runners, odds_hash)
        for source in sources:
            structure.append(pd.read_csv(source / "simulated.csv").assign(stream=k))
        g = pd.read_csv(
            folder / "forecasts.csv", parse_dates=["day"], float_precision="round_trip"
        ).set_index("game_id", verify_integrity=True)
        if len(g) != 900 or not g[models].apply(lambda x: x.between(0, 1)).all().all():
            raise ValueError(f"Invalid forecasts in stream {k}")
        parent = sources[0] / "forecasts.csv"
        old = pd.read_csv(parent, float_precision="round_trip").set_index("game_id")
        pd.testing.assert_frame_equal(g[models[:2]], old[models[:2]], check_exact=True)
        if runners:
            parent = sources[1] / "forecasts.csv"
            old = pd.read_csv(parent, float_precision="round_trip").set_index("game_id")
            pd.testing.assert_frame_equal(g[models[:3]], old[models[:3]], check_exact=True)
        if runs:
            pd.testing.assert_frame_equal(g.drop(columns=models), runs[0].drop(columns=models))
        runs.append(g)
        if odds_hash is not None:
            ledgers.append(pd.read_csv(folder / "bankroll.csv").assign(stream=str(k)))
    out.write("stream_structure", pd.concat(structure, ignore_index=True))
    avg = runs[0].copy()
    avg[models] = np.mean([g[models].values for g in runs], axis=0)
    out.write("forecasts", avg.reset_index())
    evaluate(out, avg, models, cfg)
    for k, g in enumerate(runs + [avg]):
        for year, f in [("all", g), ("recent", g[g.year >= 2025]), *g.groupby("year")]:
            pairs = [(m, ref) for m in models[2:] for ref in models[: models.index(m)]]
            for m, ref in pairs:
                d = (f[m] - f[ref]).abs()
                flips = (f[m] >= 0.5) != (f[ref] >= 0.5)
                differences.append(
                    dict(
                        stream=k if k < 4 else "mean",
                        year=year,
                        model=m,
                        ref=ref,
                        shift=d.mean(),
                        flips=flips.sum(),
                        **paired(f, m, ref, cfg),
                    )
                )
    out.write("comparisons", differences)
    note = evaluate_bankroll(out, avg, models)
    if out.inputs.get(str(odds)) != odds_hash or odds.is_file() != (odds_hash is not None):
        raise ValueError("Prices changed during comparison")
    if not (out.folder / "bankroll.csv").exists():
        out.finish("Forecast metrics only. " + note)
        return
    if len(ledgers) != 4:
        raise ValueError("Rebuild all four priced runs before comparing bankrolls")
    ledger = pd.read_csv(out.folder / "bankroll.csv").assign(stream="mean")
    out.write("all_strategies", pd.concat(ledgers + [ledger]))
    data = pd.read_csv(out.folder / "prices.csv", parse_dates=["day"])
    initial = out.config["betting"]["initial_bankroll"]
    fixed = []
    for year, f in data.groupby("year"):
        for edge in out.config["betting"]["edges"]:
            for name in models:
                fixed.append(dict(year=year, model=name, edge=edge, **flat(f, name, edge, initial)))
    out.write("flat", fixed)
    coverage = avg[avg.year >= 2025].groupby("year").size().rename("total").to_frame()
    coverage["priced"] = data.groupby("year").size()
    coverage["excluded"] = coverage.total - coverage.priced
    out.write("coverage", coverage.reset_index())
    out.finish("Four-stream averaged forecasts. Annual accounts reset independently. " + note)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--runners", action="store_true")
    main(parser.parse_args().runners)
