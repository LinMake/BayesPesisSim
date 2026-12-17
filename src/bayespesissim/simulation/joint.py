"""Simulation utilities for joint."""
from bayespesissim.simulation.markov import calculate, grid
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve
from scipy.stats import binom
from scipy.special import logit, expit
from functools import lru_cache
import numpy as np
import pandas as pd


@lru_cache(None)
def surface(year, decay):
    """Precompute win probability at each pair of team effect values."""
    a, rate = calculate(year, decay)
    t = fftconvolve(a, a, axes=1)
    t = fftconvolve(t, t, axes=1)

    def outcomes(f):
        return f @ (np.cumsum(f, axis=1) - f).T, f @ f.T

    win, tie = outcomes(t)
    home = win**2 + 2 * win * tie
    level = tie**2 + 2 * win * win.T
    sw, st = outcomes(a)

    def shoot(n):
        return outcomes(binom.pmf(np.arange(n + 1), n, expit(logit(rate) + grid[:, None])))

    w, d = shoot(5)
    u, v = shoot(5 if year >= 2026 else 3)
    contest = w + d * u / (1 - v)
    extra = sw + st * contest
    return np.stack([home + level * extra, home + level * contest, extra])


def integrate(g, f, n=5, scale=1, decay=None):
    """Average over correlated home and away effects using Gaussian quadrature."""
    f = f.loc[g.index]
    mu = f[["home", "away"]].values
    cov = f[["vh", "cov", "cov", "va"]].values.reshape(-1, 2, 2)
    ch = np.linalg.cholesky(cov)
    x, w = np.polynomial.hermite.hermgauss(n)
    nodes = np.stack(np.meshgrid(x, x)).reshape(2, -1)
    weight = np.outer(w, w).ravel() / np.pi
    theta = (mu[:, :, None] + np.sqrt(2) * ch @ nodes) * scale
    idx = np.clip((theta - grid[0]) / 0.005, 0, len(grid) - 1)
    typ = np.where(
        g.index.isin([76284, 76412]), 2, np.where((g.year >= 2024) & (g.phase == 1), 1, 0)
    )
    p = map_coordinates(
        surface(g.year.iloc[0], decay),
        [np.broadcast_to(typ[:, None], idx[:, 0].shape), idx[:, 0], idx[:, 1]],
        order=1,
        mode="nearest",
    )
    return pd.DataFrame(
        dict(
            prob=p @ weight,
            sd=np.sqrt(((p - (p @ weight)[:, None]) ** 2) @ weight),
            low=(p < 0.5) @ weight,
        ),
        index=g.index,
    )
