"""Rolling forecasts. Only archived lineup IDs are accepted."""
import pandas as pd
import numpy as np
from bayespesissim.config import matches, MODEL, settings
from bayespesissim.simulation import batting_roles, joint, markov


def predict(trials=None, game_id=None):
    """Compare analytical and simulated forecasts. Single-game Monte Carlo streams differ from batches."""
    model = settings("model")
    simulation = settings("simulation")
    n = simulation["trials"] if trials is None else trials
    if n < 1:
        raise ValueError("Specify at least one simulation")
    games = matches()
    games = games[games.year >= model["first_prediction"]]
    if game_id is not None:
        games = games.loc[[game_id]]
    effects = pd.read_csv(MODEL / "joint_season.csv").set_index("game_id")
    start = matches().day.min()
    if (effects.loc[games.index].cutoff > (games.day - start).dt.days).any():
        raise ValueError("Fit includes games after the forecast cutoff")
    frames = []
    for year, batch in games.groupby("year"):
        seed = simulation["seed"] + int(year)
        values = batting_roles.run(year, batch, n, seed)
        result = values.prob.unstack(0)
        result["joint"] = joint.integrate(batch, effects, scale=model["effect_scale"]).prob
        result["markov"] = markov.evaluate(
            year, batch, effects.loc[batch.index, ["home", "away"]].values * model["effect_scale"]
        ).prob
        frames.append(result)
    return games[["day", "year", "result"]].join(pd.concat(frames, verify_integrity=True))


def metrics(frame):
    """Report each season separately so a strong year cannot hide instability."""
    rows = []
    for year, batch in frame.groupby("year"):
        for name in batch.columns.difference(["day", "result", "year"]):
            p = batch[name].clip(1e-10, 1 - 1e-10)
            y = batch.result
            if p.isna().any():
                raise ValueError("Missing predictions")
            rows.append(
                [
                    year,
                    name,
                    len(y),
                    -np.log(np.where(y, p, 1 - p)).mean(),
                    ((p - y) ** 2).mean(),
                    ((p >= 0.5) == y).mean(),
                    p.mean(),
                    y.mean(),
                ]
            )
    return pd.DataFrame(
        rows, columns="year model games log_loss brier accuracy mean_probability observed".split()
    )
