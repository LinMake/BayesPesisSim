"""Fresh-seed replication of prespecified history interventions with paired budgets."""
from argparse import ArgumentParser
from time import perf_counter
import numpy as np
import pandas as pd
from bayespesissim.config import matches, OUTPUT
from .archive import completed
from .common import Snapshot
from .horizon import (
    YEARS,
    estimates,
    extended,
    load_baseline,
    tables,
    simulate,
    structure,
    finish_study,
    event_score,
)
from .metrics import binary


def replications(names, trials, seeds):
    if names[0] != "H00" or len(set(names)) != len(names) or len(set(seeds)) != len(seeds):
        raise ValueError("Provide unique candidates, control first, and independent seeds")
    out = Snapshot("replication")
    cfg = out.config["research"]
    cfg.update(
        experiment="replication",
        change="Average independent simulations on identical fixtures.",
        seeds=seeds,
        trials_per_seed=trials,
        methods=names,
        reference="H00",
    )
    g, _ = load_baseline(out)
    games = matches().loc[g.index]
    a = extended(out, completed(OUTPUT / "research", "appearances"))
    events, structures, raw = [], [], []
    for name in names:
        start = perf_counter()
        first = YEARS[int(name[1:3])]
        branch = "base" if name == "H00" else name[4:]
        fit, players = estimates(a, first, branch)
        if fit is not None:
            fit.to_csv(out.folder / (name + "_fit.csv"))
        forecasts = []
        for year, f in games.groupby("year"):
            inputs, table = tables(a, year, first, branch)
            events.append(
                dict(year=year, model=name, **event_score(a[(a.year == year) & a.usable], table))
            )
            frames = []
            for seed in seeds:
                pred = simulate(year, f, trials, seed + int(year), inputs, fit, players)
                frames.append(pred.assign(seed=seed))
                print(name, year, seed, round(perf_counter() - start, 1), flush=True)
            del inputs
            forecasts.extend(frames)
            agg = pd.concat(frames).groupby("game_id").mean()
            structures.append(structure(agg).assign(model=name, year=year))
        full = pd.concat(forecasts)
        full.to_csv(out.folder / f"{name}.csv")
        for seed, frame in full.groupby("seed"):
            for year, part in [("all", frame), *frame.groupby(frame.index.map(g.year))]:
                raw.append(
                    dict(
                        year=year,
                        model=name,
                        seed=seed,
                        **binary(g.loc[part.index, "result"], part.prob)[0],
                    )
                )
        g[name] = full.groupby("game_id").prob.mean()
        out.write("seed_metrics", raw)
    finish_study(out, g, names, events, structures)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--trials", type=int, default=3000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[5142, 12142, 19142, 26142])
    parser.add_argument(
        "--names",
        nargs="+",
        default=["H00", "H05_population", "H05_abilities", "H03_abilities", "H05_combined"],
    )
    args = parser.parse_args()
    replications(args.names, args.trials, args.seeds)
