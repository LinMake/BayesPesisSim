"""Isolate joker eligibility handling. HB3 and all conditional rates stay fixed."""
from functools import partial
import numpy as np
from .event_study import run
from .second import synchronized


def rates(out, methods, history, q):
    out.config["research"]["change"] = "Condition batting choice on joker availability only."
    return {name: np.full(len(q), -1.0) for name in methods}


def policy(name):
    return partial(synchronized, target=4, available=name == "Available")


if __name__ == "__main__":
    run(["HB3", "Available"], 10000, 42, "JokerCheck", rates, 2005, target_base=3, policy=policy)
