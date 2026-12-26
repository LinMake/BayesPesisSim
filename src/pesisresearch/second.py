"""Isolate a lone runner on second or third with the first-base HB3 forecast fixed."""
from argparse import ArgumentParser
from unittest.mock import patch
from functools import partial
import numpy as np
import pandas as pd
from bayespesissim.config import OUTPUT
from . import event_study
from .archive import completed
from .development import choose, score
from .hierarchy import prepare, predict
from .precision import FROZEN
from .rates import frequencies
from concurrent.futures import ThreadPoolExecutor
from .conditional import games


def synchronized(
    trials,
    seed,
    base,
    joker,
    skip,
    theta,
    factor,
    mode,
    shoot,
    extra,
    weights,
    target=2,
    offset=0,
    available=False,
    choices=None,
    audit=False,
    attempt=False,
    rule=0,
    playoffs=None,
    pressure=None,
    skills=None,
    regulation_theta=None,
    matchups=None,
    tracking=None,
    skip_decided=False,
    inning_policy=None,
    late=None,
    finish=None,
    batter_rates=None,
    runner_odds=None,
):
    """Split only at fixture boundaries. Preserve the seed range used by matched.py."""
    year = seed - 42
    if not 2023 <= year <= 2026 or trials * len(theta) > 10_000_000:
        raise ValueError("Check seed ranges")
    first = 100_000_000 + offset + (year - 2023) * 10_000_000

    def chunk(start):
        ix = slice(start, start + 10)
        return games(
            trials,
            first + start * trials,
            base,
            joker,
            skip,
            theta[ix],
            factor[ix],
            mode[ix],
            shoot[ix],
            extra,
            weights[ix],
            True,
            target,
            available,
            None if choices is None else choices[ix],
            audit,
            attempt,
            rule,
            None if playoffs is None else playoffs[ix],
            pressure,
            None if skills is None else skills[ix],
            None if regulation_theta is None else regulation_theta[ix],
            None if matchups is None else matchups[ix],
            tracking,
            skip_decided,
            inning_policy,
            late,
            finish,
            None if batter_rates is None else batter_rates[ix],
            None if runner_odds is None else runner_odds[ix],
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        batches = list(executor.map(chunk, range(0, len(theta), 10)))
    return tuple(np.concatenate(values) for values in zip(*batches))


STAGES = ["HB3", "Context", "Population", "Batter", "Pitcher", "Defense", "Memory", "Winter"]


def second_sources(out, base=2):
    path = completed(OUTPUT / "research", {2: "second", 3: "third"}[base])
    tagged = pd.read_parquet(out.source(path / "opportunities.parquet"))
    prior = pd.read_parquet(out.source(path / "prior.parquet"))
    cols = "game_id year date slot batter pitcher team opp runner home outs label".split()
    data = pd.concat([prior[cols], tagged[cols]], ignore_index=True)
    data = data[data.label < 2].sort_values("date", kind="stable").reset_index(drop=True)
    if data[cols].isna().any().any():
        raise ValueError("Missing linked evidence")
    data["role"] = (data.slot.astype(int) - 1) // 3
    return tagged, data


def first_forecast(history, q):
    return predict(prepare(history, q), FROZEN["HB3"])


def forecast(out, methods, history, q):
    train = history[history.year < 2023]
    dev = train[train.year >= 2013]
    tables = []

    def select(stage, grid, estimate):
        options = {stage + "_" + str(v): v for v in grid}
        results = score(dev, {k: estimate(v) for k, v in options.items()})
        name, t = choose(results, list(options))
        tables.append(t.assign(selected=t.model.eq(name)))
        print(name, flush=True)
        return options[name]

    level = select("Context", [0, 1, 3, 4], lambda l: frequencies(train, dev, l))
    pop = select(
        "Population",
        [0, 3650, 1825, 1095, 730, 365, 180, 90, 30],
        lambda d: frequencies(train, dev, level, d or None),
    )
    dev_inputs = prepare(train, dev, level, pop or None)
    params = [0.0, 0.0, 0.0, 1.0, 0.0]
    configs = {}
    half = 1825
    for i, (name, grid) in enumerate(
        [
            ("Batter", [0.05, 0.1, 0.2, 0.35, 0.5]),
            ("Pitcher", [0.025, 0.05, 0.1, 0.2]),
            ("Defense", [0.025, 0.05, 0.1, 0.2]),
        ]
    ):
        params[i] = select(
            name, grid, lambda v: predict(dev_inputs, params[:i] + [v] + params[i + 1 :])
        )
        configs[name] = (params.copy(), half)
    half = select(
        "Memory", [3650, 1825, 1095, 730, 365, 180, 90], lambda h: predict(dev_inputs, params, h)
    )
    configs["Memory"] = (params.copy(), half)
    params[3] = select(
        "Winter", [0.95, 0.8, 0.6], lambda v: predict(dev_inputs, params[:3] + [v, 0.0], half)
    )
    configs["Winter"] = (params.copy(), half)
    out.write("development", pd.concat(tables))
    out.config["research"].update(level=level, population_days=pop, components=configs)
    inputs = prepare(history, q, level, pop or None)
    rates = {
        "HB3": np.full(len(q), -1.0),
        "Context": frequencies(history, q, level),
        "Population": frequencies(history, q, level, pop or None),
    }
    rates.update({k: predict(inputs, x, h) for k, (x, h) in configs.items()})
    return {k: rates[k] for k in methods}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--trials", type=int, default=10000)
    parser.add_argument("--base", type=int, choices=[2, 3], default=2)
    parser.add_argument("--repeat", choices=STAGES[1:])
    args = parser.parse_args()
    label = "Second" if args.base == 2 else "Third"
    with patch.object(
        event_study,
        "conditional_games",
        partial(
            synchronized, target=1 << (args.base - 1), offset=100_000_000 if args.repeat else 0
        ),
    ):
        event_study.run(
            ["HB3", args.repeat] if args.repeat else STAGES,
            args.trials,
            42,
            label
            + (
                "Repeat" + args.repeat
                if args.repeat
                else ("Run" if args.trials == 10000 else "Smoke")
            ),
            forecast,
            2005,
            target_base=args.base,
        )
