"""Gaussian power-prior filtering for the one-step change in run expectancy."""
from bayespesissim.config import MODEL as MODEL_DIR, FEATURES as FEATURE_DIR, matches, settings
import pandas as pd, numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits


def panel():
    """Build historical observations and starting lineup exposures for each team."""
    fixtures_by_id = matches()
    a = pd.read_parquet(MODEL_DIR / "states.parquet")
    a = a[a.usable].copy()
    a["home"] = a.home.astype(float) - 0.5
    a["season"] = a.year
    a["venue"] = 1
    a["global"] = 1
    line = pd.read_csv(FEATURE_DIR / "line.csv").set_index(["game_id", "team"])
    data = []
    for gid, r in fixtures_by_id.iterrows():
        for team, opp, raw, other, side in [
            (r.home, r.away, r.raw_home, r.raw_away, 1),
            (r.away, r.home, r.raw_away, r.raw_home, 0),
        ]:
            l = line.loc[gid, raw]
            for i, player in enumerate(l.values[1:], 1):
                data.append(
                    [
                        gid,
                        side,
                        r.day,
                        r.year,
                        team,
                        opp,
                        line.loc[gid, other].arm,
                        player,
                        i,
                        side - 0.5,
                        1,
                        1,
                    ]
                )
    z = pd.DataFrame(
        data,
        columns="game_id side date season team opp pitcher batter slot home venue global".split(),
    )
    # Weights set using only 2021/22 appearances.
    w = a[a.year <= 2022].groupby("slot").size()
    z["w"] = z.slot.map(w / w.sum())
    a["w"] = 1.0
    for x in [a, z]:
        x["park"] = np.where(x.home > 0, x.team, x.opp)
        x["role"] = np.select([x.slot <= 3, x.slot <= 6, x.slot <= 9], [1, 2, 3], 4)
        x["line"] = x.batter.astype(str) + "_" + x.role.astype(str)
    return a, z


def design(a, z, precision):
    """Use sparse indicators scaled by the prior standard deviation for each effect."""
    matrices = []
    for d in [a, z]:
        start = 0
        rows = []
        cols = []
        vals = []
        for key, k in precision.items():
            levels = pd.Index(pd.concat([a[key], z[key]]).dropna().unique())
            forecast_rows = levels.get_indexer(d[key])
            valid = forecast_rows >= 0
            rows.append(np.flatnonzero(valid))
            cols.append(start + forecast_rows[valid])
            v = (
                d.home.values
                if key == "venue"
                else (d[key[2:]].values if key.startswith("x_") else np.ones(len(d)))
            )
            vals.append(v[valid] * d.w.values[valid] / np.sqrt(k))
            start += len(levels)
        matrices.append(
            csr_matrix(
                (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                shape=(len(d), start),
            )
        )
    return matrices


def fit(a, z, precision, half, interval=14, players_out=None, match_weights=None, batter_out=None):
    """Update the discounted precision matrix before each forecast block. No games in the block enter the fit."""
    fixtures_by_id = matches()
    history_design, forecast_design = design(a, z, precision)
    # Integrate the announced lineup into each side's forecast.
    labels = z.iloc[::12].copy()
    L = csr_matrix(
        (np.ones(len(z)), (np.arange(len(z)) // 12, np.arange(len(z)))),
        shape=(len(z) // 12, len(z)),
    )
    individual = forecast_design
    if batter_out is not None:
        # Match the column order in design. Extract one posterior component
        # without refitting or dropping any of the contextual covariates.
        start = 0
        for key in precision:
            size = pd.concat([a[key], z[key]]).nunique()
            if key == "batter":
                batter_cols = slice(start, start + size)
                break
            start += size
        else:
            raise ValueError("No batter term in this fit")
    forecast_design = L @ forecast_design
    dimension = history_design.shape[1]
    info = np.zeros((dimension, dimension))
    score = np.zeros(dimension)
    prior = np.eye(dimension)
    obs = a.value.values
    var = a["var"].values
    game_weights = None if match_weights is None else a.game_id.map(match_weights).values
    start = fixtures_by_id.day.min()
    day = (a.date - start).dt.days.values
    target = (labels.date - start).dt.days.values
    ids = labels.game_id.values
    prev = 0
    forecast = []
    for t in np.unique(target // interval * interval):
        history_rows = np.flatnonzero((day >= prev) & (day < t))
        decay = 2 ** (-(t - prev) / half)
        info *= decay
        score *= decay
        if len(history_rows):
            x = history_design[history_rows]
            w = 2 ** ((day[history_rows] - t) / half)
            if game_weights is not None:
                w *= game_weights[history_rows]
            info += (x.T @ x.multiply((var[history_rows] * w)[:, None])).toarray()
            score += x.T @ (w * obs[history_rows])
        prev = t
        forecast_rows = np.flatnonzero(target // interval * interval == t)
        if labels.iloc[forecast_rows].season.max() < settings("model")["first_prediction"]:
            continue
        test = forecast_design[forecast_rows].toarray()
        factor = cho_factor(prior + info, check_finite=False)
        params = cho_solve(factor, score, check_finite=False)
        mean_effect = test @ params
        if batter_out is not None:
            selected = (forecast_rows[:, None] * 12 + np.arange(12)).ravel()
            batter = individual[selected, :][:, batter_cols] @ params[batter_cols]
            for ind, values in zip(forecast_rows, (batter / z.w.values[selected]).reshape(-1, 12)):
                batter_out.append([ids[ind], labels.side.iloc[ind], *values])
        if players_out is not None:
            selected = (forecast_rows[:, None] * 12 + np.arange(12)).ravel()
            single = (individual[selected] @ params) / z.w.values[selected]
            assert np.allclose((single * z.w.values[selected]).reshape(-1, 12).sum(1), mean_effect)
            for ind, values in zip(forecast_rows, single.reshape(-1, 12)):
                players_out.append([ids[ind], labels.side.iloc[ind], *values])
        covariance = test @ cho_solve(factor, test.T, check_finite=False)
        for j in range(0, len(forecast_rows), 2):
            assert ids[forecast_rows[j]] == ids[forecast_rows[j + 1]]
            forecast.append(
                [
                    ids[forecast_rows[j]],
                    mean_effect[j],
                    mean_effect[j + 1],
                    covariance[j, j],
                    covariance[j + 1, j + 1],
                    covariance[j, j + 1],
                    t,
                ]
            )
    return pd.DataFrame(forecast, columns="game_id home away vh va cov cutoff".split()).set_index(
        "game_id"
    )


def train():
    """Fit the historical weekly model and export both side and individual effects."""
    config = settings("model")
    appearances, lineups = panel()
    players = []
    with threadpool_limits(1):
        estimates = fit(
            appearances,
            lineups,
            config["precision"],
            config["half_life_days"],
            config["update_days"],
            players,
        )
    estimates.to_csv(MODEL_DIR / "joint_season.csv")
    pd.DataFrame(players, columns=["game_id", "side"] + list(range(1, 13))).to_csv(
        MODEL_DIR / "players.csv", index=False
    )
    return estimates
