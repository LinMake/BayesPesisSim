"""Simulation utilities for batting roles."""
import pandas as pd
import numpy as np
from scipy.special import expit, logit
from scipy.signal import fftconvolve
from scipy.stats import binom
from functools import lru_cache
from bayespesissim.config import REPLAY as REPLAY_DIR, MODEL as MODEL_DIR, matches, settings
from bayespesissim.simulation.transitions import kernel, expectancy
from bayespesissim.simulation.markov import grid, contest
from numba import njit


def policy(a):
    """Estimate joker choice and empty-base skips with smoothing for rare contexts."""
    # Estimate decisions at regular batting cursor before the next batter enters.
    # The cursor after a half-ending interruption is uncertain, so omit the first
    # regular slot from skip estimation in later innings.
    count = np.zeros((24, 9, 4))
    skip = np.zeros((3, 9, 9))
    cursor = 0
    prev = None
    for x in a.itertuples():
        key = x.game_id, x.period, x.inning, x.turn
        if key != prev:
            cursor = 0
            unknown = x.inning > 0
            prev = key
        slot = int(x.slot) - 1
        if not unknown:
            count[x.s, cursor, max(0, slot - 8)] += 1
            if slot < 9 and x.s % 8 == 0:
                skip[x.s // 8, cursor, (slot - cursor) % 9] += 1
        if slot < 9:
            cursor = (slot + 1) % 9
            unknown = False
    base = count.sum(1) + np.array([4, 0.25, 0.25, 0.25])
    count += 10 * base[:, None, :] / base.sum(1)[:, None, None]
    skip[:, :, 0] += 20
    # Reserve probability for normal batter when one or more jokers have been used.
    return np.cumsum(count[:, :, 1:] / count.sum(2)[:, :, None], axis=2), np.cumsum(
        skip / skip.sum(2)[:, :, None], axis=2
    )


def kernels(a, role):
    """Shrink four batting-role kernels towards the common transition matrix."""
    mat = kernel(a)
    ev, _ = expectancy(mat)
    z = np.arange(5)[None, :, None] + ev[None, None, :] - ev[:24, None, None]
    masses = []
    for group in range(4):
        cond = mat.copy()
        if role:
            b = a[np.select([a.slot <= 3, a.slot <= 6, a.slot <= 9], [0, 1, 2], 3) == group]
            cond *= 120
            np.add.at(cond, (b.s, b.runs, b.t), 1)
            cond /= cond.sum((1, 2), keepdims=True)
        adj = cond[None, ...] * np.exp(z[None, ...] * grid[:, None, None, None])
        cumulative_probabilities = np.cumsum(adj.reshape(len(grid), 24, -1), axis=2)
        masses.append(cumulative_probabilities / cumulative_probabilities[:, :, -1:])
    return np.ascontiguousarray(masses)


@njit(cache=True)
def half(cumulative_probabilities, joker, skip, params, cursor, shift, use_player):
    """Simulate one batting turn and return runs and the next regular slot."""
    state = 0
    used = 0
    score = 0
    for trial in range(150):
        slot = -1
        u = np.random.random()
        for choice_index in range(3):
            if u < joker[state, cursor, choice_index]:
                if not (used & (1 << choice_index)):
                    slot = 9 + choice_index
                    used |= 1 << choice_index
                break
        if slot < 0:
            if state % 8 == 0:
                u = np.random.random()
                for choice_index in range(9):
                    if u < skip[state // 8, cursor, choice_index]:
                        cursor = (cursor + choice_index) % 9
                        break
            slot = cursor
            cursor = (cursor + 1) % 9
        theta = params[slot] if use_player else params[12]
        effect_index = max(0, min(260, round((shift + theta + 0.65) * 200)))
        item = np.searchsorted(
            cumulative_probabilities[slot // 3, effect_index, state],
            np.random.random(),
            side="right",
        )
        score += item // 25
        state = item % 25
        if state == 24:
            return score, cursor
    raise ValueError("unfinished half")


@njit(cache=True)
def games(
    trials, seed, cumulative_probabilities, joker, skip, theta, effect_factor, mode, shoot, player
):
    """Draw shared team effects once per trial and play to a match decision."""
    np.random.seed(seed)
    totals = np.zeros((len(theta), 5))
    for k in range(len(theta)):
        for trial in range(trials):
            x = np.random.randn()
            home_shift = effect_factor[k, 0, 0] * x
            away_shift = effect_factor[k, 1, 0] * x + effect_factor[k, 1, 1] * np.random.randn()
            gap = 0
            if mode[k] != 2:
                for period in range(2):
                    score = 0
                    a = 0
                    b = 0
                    for i in range(4):
                        u, a = half(
                            cumulative_probabilities,
                            joker,
                            skip,
                            theta[k, 0],
                            a,
                            home_shift,
                            player,
                        )
                        v, b = half(
                            cumulative_probabilities,
                            joker,
                            skip,
                            theta[k, 1],
                            b,
                            away_shift,
                            player,
                        )
                        score += u - v
                        totals[k, 1] += u
                        totals[k, 2] += v
                    gap += int(score > 0) - int(score < 0)
            if gap == 0 and mode[k] != 1:
                totals[k, 3] += 1
                u, _ = half(
                    cumulative_probabilities, joker, skip, theta[k, 0], 0, home_shift, player
                )
                v, _ = half(
                    cumulative_probabilities, joker, skip, theta[k, 1], 0, away_shift, player
                )
                gap = u - v
            if gap == 0:
                totals[k, 4] += 1
                gap = int(np.random.random() < shoot[k]) * 2 - 1
            totals[k, 0] += gap > 0
    return totals / trials


@lru_cache(None)
def tables(y):
    """Build team-independent action tables from prior seasons only."""
    a = pd.read_parquet(MODEL_DIR / "states.parquet")
    a = a[a.year < y]
    choice_index, s = policy(a)
    a = a[a.usable]
    return (choice_index, s, kernels(a, False), kernels(a, True))


def run(year, fixtures, trials, seed, estimates=None, individuals=None, only_roles=False):
    """Run this stage against the configured archive and write its diagnostics."""
    fixtures_by_id = matches()
    scale = settings("model")["effect_scale"]
    choice_index, s, base, roles = tables(year)
    estimates_for_year = (
        pd.read_csv(MODEL_DIR / "joint_season.csv").set_index("game_id")
        if estimates is None
        else estimates
    ).loc[fixtures.index]
    params = (
        individuals
        if individuals is not None
        else pd.read_csv(MODEL_DIR / "players.csv").set_index(["game_id", "side"])
    )
    theta = np.stack([params.xs(i, level=1).loc[fixtures.index].values for i in (1, 0)], axis=1)
    mean_effects = estimates_for_year[["home", "away"]].values
    theta = np.ascontiguousarray(np.concatenate([theta, mean_effects[:, :, None]], axis=2) * scale)
    effect_factor = (
        np.linalg.cholesky(estimates_for_year[["vh", "cov", "cov", "va"]].values.reshape(-1, 2, 2))
        * scale
    )
    mode = np.where(
        fixtures.index.isin([76284, 76412]),
        2,
        np.where((year >= 2024) & (fixtures.phase == 1), 1, 0),
    )
    contest_history = pd.read_csv(REPLAY_DIR / "halves.csv")
    contest_history = contest_history[
        (contest_history.period == 3)
        & contest_history.game_id.isin(fixtures_by_id.index[fixtures_by_id.year < year])
    ]
    rate = (contest_history.runs.sum() + 3) / (contest_history.pairs.sum() + 10)
    p = expit(logit(rate) + mean_effects * scale)
    w, t = contest(p, 5)
    u, v = contest(p, 5 if year >= 2026 else 3)
    shoot = w + t * u / (1 - v)
    result = {}
    for name, cumulative_probabilities, ind in [
        ("average", base, False),
        ("individual", base, True),
        ("roles", roles, True),
    ]:
        if only_roles and name != "roles":
            continue
        a = games(
            trials,
            seed,
            cumulative_probabilities,
            choice_index,
            s,
            theta,
            effect_factor,
            mode,
            shoot,
            ind,
        )
        result[name] = pd.DataFrame(
            a, index=fixtures.index, columns=["prob", "home", "away", "super", "contest"]
        )
    return pd.concat(result, names=["model"])
