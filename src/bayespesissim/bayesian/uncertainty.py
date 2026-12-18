"""Bayesian bootstrap. One exponential weight per match preserves correlated plays."""
from pathlib import Path
from multiprocessing import Pool
from hashlib import sha256
from functools import lru_cache
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from bayespesissim.bayesian.posterior import fit, panel
from bayespesissim.config import MODEL, FEATURES, REPLAY, settings, matches
from bayespesissim.simulation.batting_roles import run


@lru_cache(None)
def inputs():
    return panel()


def draw(task):
    """Refit only the requested fixture lineups. All older training events remain."""
    index, folder, ids = task
    sim = settings("simulation")
    model = settings("model")
    archive = matches()
    random = np.random.default_rng(sim["seed"] + index)
    weights = pd.Series(random.exponential(size=len(archive)), index=archive.index)
    events, lineups = inputs()
    players = []
    with threadpool_limits(1):
        estimates = fit(
            events,
            lineups[lineups.game_id.isin(ids)],
            model["precision"],
            model["half_life_days"],
            model["update_days"],
            players,
            weights,
        )
    individual = pd.DataFrame(players, columns=["game_id", "side"] + list(range(1, 13))).set_index(
        ["game_id", "side"]
    )
    output = []
    for year, batch in archive[archive.index.isin(ids)].groupby("year"):
        seed = int(random.integers(1, 2**31))
        result = run(year, batch, sim["trials_per_draw"], seed, estimates, individual, True)
        output.append(result.loc["roles"].prob)
    forecast = pd.concat(output).loc[ids].to_numpy()
    temp = folder / f"{index}.tmp"
    with temp.open("wb") as stream:
        np.save(stream, forecast)
    temp.replace(folder / f"{index}.npy")
    return index


def bootstrap(ids):
    """Resume compatible draws only. The caller supplies odds-matched game IDs."""
    ids = list(ids)
    sim = settings("simulation")
    if (
        not ids
        or len(ids) != len(set(ids))
        or sim["bootstrap_draws"] < 1
        or sim["trials_per_draw"] < 1
    ):
        raise ValueError("Check fixture IDs and simulation counts")
    key = sha256(str((ids, settings("model"), sim["seed"], sim["trials_per_draw"])).encode())
    for path in [
        MODEL / "states.parquet",
        FEATURES / "line.csv",
        REPLAY / "matches.csv",
        REPLAY / "halves.csv",
        *sorted(Path(__file__).resolve().parents[1].rglob("*.py")),
    ]:
        key.update(path.read_bytes())
    folder = MODEL / "checkpoints" / key.hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / f"{i}.npy" for i in range(sim["bootstrap_draws"])]
    jobs = [(i, folder, ids) for i, path in enumerate(files) if not path.exists()]
    # Only the parent process writes progress. Cached draws count toward the total.
    with tqdm(total=len(files), initial=len(files) - len(jobs),
              desc="Bayesian refits", unit="refit") as bar:
        if jobs:
            with Pool(min(sim["workers"], len(jobs))) as pool:
                for _ in pool.imap_unordered(draw, jobs):
                    bar.update()
    return np.stack([np.load(path, allow_pickle=False) for path in files])
