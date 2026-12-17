"""Estimate the 24 transient states and a single absorbing end state."""
from bayespesissim.config import (
    MODEL as MODEL_DIR,
    FEATURES as FEATURE_DIR,
    REPLAY as REPLAY_DIR,
    matches,
)
from bayespesissim.data.appearances import HALF_KEYS
import pandas as pd
import numpy as np


def prepare():
    """Build out-and-base states and run-value changes using earlier seasons."""
    MODEL_DIR.mkdir(exist_ok=True, parents=True)
    fixtures_by_id = matches()
    a = pd.read_parquet(FEATURE_DIR / "train.parquet")
    parts = []
    for f in sorted((REPLAY_DIR / "plays").glob("*.parquet")):
        if int(f.name[:4]) < 2021:
            continue
        p = pd.read_parquet(f)
        p = p[p.period < 3].copy()
        p["mask"] = sum(
            2**j * p[b + "_before"].notna().astype(int)
            for j, b in enumerate(["first", "second", "third"])
        )
        parts.append(
            p.groupby(HALF_KEYS + ["appearance"]).agg(mask=("mask", "first")).reset_index()
        )
    a = a.merge(pd.concat(parts), on=HALF_KEYS + ["appearance"], validate="1:1")
    a["s"] = a.outs * 8 + a["mask"]
    a["t"] = a.groupby(HALF_KEYS).s.shift(-1).fillna(24).astype(int)
    a["date"] = a.game_id.map(fixtures_by_id.day)
    a["role"] = np.where(a.slot > 9, 10, a.slot)
    a["value"] = 0.0
    a["var"] = 0.0
    for year in range(2021, 2027):
        # 2021 provides burn-in. Its labels can inform the first 2023 forecast.
        tab = a[(a.year < max(2022, year)) & a.usable]
        mat = kernel(tab)
        ev, v = expectancy(mat)
        z = a.year == year
        a.loc[z, "value"] = a.loc[z, "runs"] + ev[a.loc[z, "t"]] - ev[a.loc[z, "s"]]
        a.loc[z, "var"] = v[a.loc[z, "s"]]
    a.to_parquet(MODEL_DIR / "states.parquet")
    return a


def kernel(a, half=None):
    """Estimate joint run and destination frequencies, optionally discounting older matches."""
    counts = np.zeros((24, 5, 25))
    weight = 1.0 if half is None else 2 ** ((a.date - a.date.max()).dt.days.values / half)
    np.add.at(counts, (a.s, a.runs, a.t), weight)
    assert counts.sum((1, 2)).min() > 0
    return counts / counts.sum((1, 2), keepdims=True)


def expectancy(mat):
    """Solve the absorbing Markov system and return the conditional reward variance."""
    ev = np.r_[np.linalg.solve(np.eye(24) - mat.sum(1)[:, :24], mat.sum(2) @ np.arange(5)), 0.0]
    x = np.arange(5)[None, :, None] + ev[None, None, :] - ev[:24, None, None]
    return ev, (mat * x * x).sum((1, 2))
