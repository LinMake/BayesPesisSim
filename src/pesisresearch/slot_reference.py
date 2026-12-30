"""Independent, offline opportunity-level reference for issue #30."""
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit, logit

BASE = ["player", "mask"]
ROLE = BASE + ["role"]
MODELS = ["execution", "blind", "count_only", "role_aware", "residual"]


def _fit(history, keys):
    # One Fisher step with 30 neutral Bernoulli observations of prior information.
    g = history.groupby(keys, sort=False).agg(
        n=("success", "size"), error=("error", "sum"), info=("info", "sum"))
    g["shift"] = g.error / (g["info"] + 30 * .25)
    return g


def predict(rows):
    """Require one precomputed prior-season forecast per confirmed opportunity."""
    d = rows.copy().reset_index(drop=True)
    if d.empty or d[["event", "player", "game_id"]].isna().any().any() or d.event.duplicated().any():
        raise ValueError("Require identified, unique events")
    for col in ["year", "trained_through", "mask", "slot", "success"]:
        v = pd.to_numeric(d[col], errors="raise")
        if not np.isfinite(v).all() or v.isna().any() or not v.eq(v.round()).all():
            raise ValueError(col)
        d[col] = v.astype(int)
    if (not d.year.between(2022, 2026).all() or not d.trained_through.lt(d.year).all()
            or d.groupby("game_id").year.nunique().max() > 1):
        raise ValueError("Check prior-season cutoffs and game years")
    if not (d["mask"].between(0, 7) & d.slot.between(1, 12) & d.success.isin([0, 1])).all():
        raise ValueError("Invalid state, slot or success")
    for col in ("execution", "role_aware", "count_only"):
        d[col] = pd.to_numeric(d[col], errors="raise").astype(float)
        need = d.year.ge(2023) | (col == "execution")
        if not d.loc[need, col].between(0, 1, inclusive="neither").all():
            raise ValueError(col)
    d["role"] = d.slot.clip(upper=10)
    d["error"] = d.success - d.execution
    d["info"] = d.execution * (1 - d.execution)
    folds = []
    for year in range(2023, 2027):
        h = d[d.year < year]
        test = d[d.year == year]
        if test.empty:
            continue
        if set(h.year) != set(range(2022, year)):
            raise ValueError("Missing prior fold")
        roles = _fit(h, ROLE)
        grouped = roles.groupby(level=BASE)
        roles["weighted"] = roles.n * roles["shift"]
        roles["delta"] = roles["shift"] - grouped.weighted.transform("sum") / grouped.n.transform("sum")
        roles.loc[grouped.n.transform("size") == 1, "delta"] = 0.
        blind = _fit(h, BASE)["shift"].rename("calibration")
        x = test.join(roles[["delta"]], on=ROLE).join(blind, on=BASE)
        x["support"] = np.select([x.calibration.isna(), x.delta.isna()],
                                 ["new_base", "new_role"], "seen")
        for model, term in [("blind", "calibration"), ("residual", "delta")]:
            x[term] = x[term].fillna(0.)
            x[model] = x.execution.copy()
            use = x[term].ne(0)
            x.loc[use, model] = expit(logit(x.execution[use]) + x.loc[use, term])
        folds.append(x)
    if not folds:
        raise ValueError("No evaluation rows")
    return pd.concat(folds)


def report(predictions):
    """Aggregate paired differences with a game-clustered normal interval."""
    results = []
    for year, fold in [("all", predictions), *predictions.groupby("year")]:
        for support, x in [("all", fold), *fold.groupby("support")]:
            p = x[MODELS].clip(1e-15, 1 - 1e-15)
            loss = -np.log(p).mul(x.success, axis=0) - np.log1p(-p).mul(1-x.success, axis=0)
            diff = loss.rsub(loss.residual, axis=0)
            sums = diff.sub(diff.mean()).groupby(x.game_id).sum()
            g = len(sums)
            half = 1.96 * sums.std() * np.sqrt(g) / len(x)
            for m in MODELS:
                delta = diff[m].mean()
                results.append(dict(year=year, support=support, model=m, n=len(x), games=g,
                                    log_loss=loss[m].mean(), brier=((p[m]-x.success)**2).mean(),
                                    calibration=p[m].mean()-x.success.mean(), delta=delta,
                                    low=delta-half[m], high=delta+half[m]))
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    args = parser.parse_args()
    data = pd.read_csv(args.input, dtype={"event": str, "player": str, "game_id": str})
    print(report(predict(data)).to_csv(index=False), end="")
