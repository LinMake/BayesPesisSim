"""Simulation utilities for markov."""
import pandas as pd
import numpy as np
from scipy.special import expit, logit
from scipy.signal import fftconvolve
from scipy.stats import binom
from functools import lru_cache
from bayespesissim.config import REPLAY as REPLAY_DIR, MODEL as MODEL_DIR, matches, settings
from bayespesissim.simulation.transitions import kernel, expectancy


def compare(a, b):
    """Return win and tie probabilities for independent discrete run distributions."""
    win = (a * (np.cumsum(b, axis=1) - b)).sum(1)
    draw = (a * b).sum(1)
    return win, draw


def halfdist(mat, grid):
    """Recursively solve the probability of scoring exactly k runs before the half ends."""
    ev, _ = expectancy(mat)
    z = np.arange(5)[None, :, None] + ev[None, None, :] - ev[:24, None, None]
    t = mat[None, ...] * np.exp(z[None, ...] * grid[:, None, None, None])
    t /= t.sum((2, 3), keepdims=True)
    # Solve the generating function of runs until absorption.
    inv = np.linalg.inv(np.eye(24) - t[:, :, 0, :24])
    p = np.zeros((len(grid), 24, 75))
    for k in range(p.shape[2]):
        rhs = t[:, :, k, 24].copy() if k < 5 else np.zeros((len(grid), 24))
        for j in range(1, min(4, k) + 1):
            rhs += np.einsum("bij,bj->bi", t[:, :, j, :24], p[:, :, k - j])
        p[:, :, k] = np.einsum("bij,bj->bi", inv, rhs)
    assert np.min(p[:, 0].sum(1)) > 0.999
    return p[:, 0] / p[:, 0].sum(1, keepdims=True)


grid = np.linspace(-0.65, 0.65, 261)


@lru_cache(None)
def calculate(year, decay):
    """Cache prior-season run distributions and a smoothed contest rate."""
    fixtures_by_id = matches()
    a = pd.read_parquet(MODEL_DIR / "states.parquet")
    a = a[(a.year < year) & a.usable]
    mat = kernel(a, decay)
    hist = halfdist(mat, grid)
    assert abs(hist[len(grid) // 2] @ np.arange(75) - expectancy(mat)[0][0]) < 1e-6
    h = pd.read_csv(REPLAY_DIR / "halves.csv")
    h = h[(h.period == 3) & h.game_id.isin(fixtures_by_id.index[fixtures_by_id.year < year])]
    rate = (h.runs.sum() + 3) / (h.pairs.sum() + 10)
    return hist, rate


def contest(p, n):
    x = [binom.pmf(np.arange(n + 1), n, v[:, None]) for v in p.T]
    return compare(*x)


def evaluate(year, g, theta, decay=None):
    """Combine four half-innings per side, two periods and competition-specific tiebreakers."""
    hist, base = calculate(year, decay)
    ix = np.clip((theta - grid[0]) / 0.005, 0, len(grid) - 1.00001)
    lo = ix.astype(int)
    a = hist[lo] + (ix - lo)[:, :, None] * (hist[lo + 1] - hist[lo])
    periods = fftconvolve(a, a, axes=2)
    periods = fftconvolve(periods, periods, axes=2)
    win, tie = compare(*periods.transpose(1, 0, 2))
    home = win**2 + 2 * win * tie
    level = tie**2 + 2 * win * (1 - win - tie)
    superwin, supertie = compare(*a.transpose(1, 0, 2))
    short = g.index.isin([76284, 76412])
    level = np.where(short, 1, level)
    home = np.where(short, 0, home)
    direct = (year >= 2024) & (g.phase.values == 1)
    extra = np.where(direct, 0, level)
    contest_prob = np.where(direct, level, level * supertie)
    p = expit(logit(base) + theta)
    w, t = contest(p, 5)
    w2, t2 = contest(p, 5 if year >= 2026 else 3)
    shoot = w + t * w2 / (1 - t2)
    prob = home + extra * superwin + contest_prob * shoot
    assert np.all((prob > 0) & (prob < 1))
    return pd.DataFrame(
        dict(
            prob=prob,
            extra=extra,
            contest=contest_prob,
            expected_full_runs=(a @ np.arange(75)).sum(1) * 8,
        ),
        index=g.index,
    )
