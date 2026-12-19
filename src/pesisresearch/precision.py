"""Replicate frozen probabilities at higher Monte Carlo precision."""
from argparse import ArgumentParser
import numpy as np
from . import event_study
from .hierarchy import prepare, predict

FROZEN = {"HB3": [0.2, 0.1, 0.05, 1.0, 0.0], "HB5": [0.2, 0.1, 0.05, 0.8, 0.05]}


def frozen(out, methods, history, q):
    out.config["research"]["random_effects"] = FROZEN
    inputs = prepare(history, q)
    return {"H00": np.full(len(q), -1.0), **{m: predict(inputs, v) for m, v in FROZEN.items()}}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    event_study.run(["H00", *FROZEN], 5000, args.seed, "MC" + str(args.seed), frozen, 2005)
