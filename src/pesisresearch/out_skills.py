"""Isolate out-specific batter effects without extra winter regression."""
from argparse import ArgumentParser

import numpy as np
from . import event_study
from .development import choose, score
from .hierarchy import prepare, predict
from .precision import FROZEN


def select(out, history):
    past = history[history.year < 2023]
    test = past[past.year >= 2013]
    dev = prepare(past, test)
    # Retain exactly the HB5 grid. Zero is scored separately as HB3.
    params = {f"out_{v}": [*FROZEN["HB3"][:4], v] for v in (0.05, 0.1, 0.2)}
    forecasts = {name: predict(dev, x) for name, x in params.items()}
    choice, table = choose(score(test, forecasts), list(params))
    out.write("development", table.assign(selected=table.model.eq(choice)))
    out.write(
        "dev_comparison",
        score(test, {"HB3": predict(dev, FROZEN["HB3"]), "HB3out": forecasts[choice]}),
    )
    return params[choice]


def forecast(out, methods, history, q):
    configs = {"HB3": FROZEN["HB3"], "HB3out": select(out, history)}
    if configs["HB3out"][:4] != [0.2, 0.1, 0.05, 1.0]:
        raise ValueError("HB3 changed")
    print(configs, flush=True)
    out.config["research"]["random_effects"] = configs
    inputs = prepare(history, q)
    return {"H00": np.full(len(q), -1.0), **{m: predict(inputs, x) for m, x in configs.items()}}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("seed", type=int)
    seed = parser.parse_args().seed
    event_study.run(["H00", "HB3", "HB3out"], 5000, seed, "OS" + str(seed), forecast, 2005)
