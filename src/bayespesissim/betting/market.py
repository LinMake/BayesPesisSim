"""Update a Beta prior on the simulator share in log odds after each date."""
import numpy as np, pandas as pd
from scipy.special import logit, expit, softmax
from scipy.stats import beta


def pool(data):
    """Learn a probability blend after each date, keeping simultaneous matches together."""
    u = np.linspace(0.001, 0.999, 501)
    logp = beta.logpdf(u, 2, 4)
    out = []
    for date, g in data.groupby("day"):
        market = logit(g.market.values)
        model = logit(g.selected.values)
        draws = expit(market[:, None] + (model - market)[:, None] * u)
        w = softmax(logp)
        for gid, mean in zip(g.index, draws @ w):
            out.append(
                [
                    gid,
                    mean,
                    w @ u,
                    u[np.searchsorted(w.cumsum(), 0.025)],
                    u[np.searchsorted(w.cumsum(), 0.975)],
                ]
            )
        logp += np.log(np.where(g.result.values[:, None], draws, 1 - draws)).sum(0)
    return pd.DataFrame(out, columns="game_id pooled weight lo hi".split()).set_index("game_id")
