"""Weekly forecasts with online Gaussian random effects for first-to-second attempts."""
import numpy as np
import pandas as pd
from numba import njit
from .rates import frequencies, calendar
from .development import choose, score
from .common import Snapshot
from . import event_study, diagnose
from .archive import completed
from bayespesissim.config import OUTPUT

# Conditional on the previous stage. Prefer smaller changes on development ties.
GRID = [
    (0.1, 0.2, 0.35, 0.5),
    (0.05, 0.1, 0.2),
    (0.025, 0.05, 0.1),
    (0.95, 0.8, 0.6),
    (0.05, 0.1, 0.2),
]
NAMES = ["HB1", "HB2", "HB3", "HB4", "HB5"]


@njit
def filter_events(ids, block, years, base, outcomes, query, scale, winter, half=1825.0):
    """One-step logistic updates. Query rows precede all training rows of their week."""
    n = ids.max() + 1
    mu = np.zeros((4, n))
    var = np.zeros((4, n))
    last = np.full((4, n), -1)
    season = np.zeros((4, n))
    result = np.empty(query.sum())
    j = 0
    for i in range(len(block)):
        eta = base[i]
        total = 0.0
        for k in range(4):
            a = ids[i, k]
            if a == 0 or scale[k] == 0:
                continue
            if last[k, a] < 0:
                var[k, a] = scale[k] ** 2
            elif last[k, a] != block[i]:
                # Stationary AR(1) prior. Inactivity restores prior uncertainty.
                rho = 2.0 ** ((last[k, a] - block[i]) / half) * winter ** (years[i] - season[k, a])
                mu[k, a] *= rho
                var[k, a] = rho * rho * var[k, a] + (1.0 - rho * rho) * scale[k] ** 2
            last[k, a] = block[i]
            season[k, a] = years[i]
            eta += mu[k, a]
            total += var[k, a]
        if query[i]:
            # Logistic-normal approximation to the marginal predictive mean.
            result[j] = 1.0 / (1.0 + np.exp(-eta / np.sqrt(1.0 + np.pi * total / 8.0)))
            j += 1
            continue
        p = 1.0 / (1.0 + np.exp(-eta))
        curvature = p * (1.0 - p)
        for k in range(4):
            a = ids[i, k]
            if a == 0 or scale[k] == 0:
                continue
            gain = var[k, a] / (1.0 + total * curvature)
            mu[k, a] += gain * (outcomes[i] - p)
            var[k, a] *= 1.0 - gain * curvature
    return result


def prepare(h, q, level=4, memory=730):
    # Estimate historical difficulty from earlier weeks, never from the outcome itself.
    days, blocks = calendar(h)
    _, future = calendar(q)
    if np.any(np.diff(future) < 0) or np.any(np.diff(days) < 0):
        raise ValueError("Unsorted inputs")
    baseline = np.full(len(h), 0.5)
    valid = blocks > days.min()
    baseline[valid] = frequencies(h, h[valid], level, memory)
    prior = frequencies(h, q, level, memory)
    p = np.clip(np.r_[prior, baseline], 0.001, 0.999)
    frame = pd.concat([q, h], ignore_index=True)
    time = np.r_[future, blocks]
    order = np.argsort(time, kind="stable")
    ids = np.stack([pd.factorize(frame[c])[0] + 1 for c in ("batter", "pitcher", "opp")], axis=1)
    skill = np.where(ids[:, 0] > 0, 3 * ids[:, 0] + frame.outs.to_numpy(int), 0)
    return tuple(
        x[order]
        for x in (
            np.column_stack([ids, skill]),
            time,
            frame.year.to_numpy(int),
            np.log(p / (1 - p)),
            np.r_[np.zeros(len(q)), h.label.to_numpy(float)],
            np.arange(len(frame)) < len(q),
        )
    )


def predict(inputs, params, half=1825.0):
    b, p, d, w, s = params
    return filter_events(*inputs, np.array([b, p, d, s], float), w, half)


def forecast(out, methods, history, q):
    train = history[history.year < 2023]
    dev = train[train.year >= 2013]
    inputs = prepare(train, dev)
    configs = {}
    params = [0.0, 0.0, 0.0, 1.0, 0.0]
    tables = []
    for i, name in enumerate(NAMES):
        options = {name + "_" + str(v): params[:i] + [v] + params[i + 1 :] for v in GRID[i]}
        results = score(dev, {k: predict(inputs, v) for k, v in options.items()})
        choice, table = choose(results, list(options))
        params = options[choice]
        configs[name] = params
        tables.append(table.assign(selected=table.model.eq(choice)))
        print(name, params, flush=True)
    out.write("development", pd.concat(tables, ignore_index=True))
    out.config["research"]["random_effects"] = configs
    full = prepare(history, q)
    return {
        **event_study.template(out, methods[:2], history, q),
        **{name: predict(full, configs[name]) for name in NAMES},
    }


if __name__ == "__main__":
    event_study.run(["H00", "B4_730_1825_500", *NAMES], 1000, 42, "HB", forecast, 2005)
    diagnose.check(completed(OUTPUT / "research", "HB"))
