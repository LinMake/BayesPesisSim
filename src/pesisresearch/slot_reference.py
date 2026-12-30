"""Independent, offline opportunity-level reference for issue #30."""
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit, logit

BASE = ["player", "mask"]
ROLE = BASE + ["role"]
CONTROLS = ["execution", "blind", "count_only", "role_aware"]
METHODS = ["residual", "fisher"]
MODELS = CONTROLS + METHODS
ANNUAL = {2023: 22717, 2024: 23934, 2025: 23617, 2026: 23368}


def _check_panel(d):
    evaluation = d[d.year >= 2023]
    if len(evaluation) != 93636 or evaluation.game_id.nunique() != 898:
        raise ValueError("Expected 93,636 evaluation rows across 898 games")
    if evaluation.year.value_counts().to_dict() != ANNUAL:
        raise ValueError(f"Expected annual evaluation counts {ANNUAL}")


def _fit(history):
    roles = history.groupby(ROLE, observed=True).agg(
        n=("success", "size"), error=("error", "sum"), info=("info", "sum"))
    groups = roles.groupby(level=BASE, observed=True)
    n = roles.n
    weight = n / (n + 30)
    mean_error = roles.error / n

    def total(values):
        return values.groupby(level=BASE, observed=True).transform("sum")

    # Center before shrinkage so sum(n * delta) vanishes even for unequal support.
    center = total(n * weight * mean_error) / total(n * weight)
    roles["delta"] = 4 * weight * (mean_error - center)

    # Original sensitivity centers after a penalized Fisher step.
    step = roles.error / (roles["info"] + 7.5)
    roles["fisher_delta"] = step - total(n * step) / total(n)
    terms = ["delta", "fisher_delta"]
    roles.loc[groups.n.transform("size") == 1, terms] = 0.
    blind = 4 * groups.error.sum() / (groups.n.sum() + 30)
    return roles[terms], blind.rename("calibration")


def predict(rows, *, full_panel=True):
    """Use full_panel=False only for small synthetic fixtures."""
    columns = ["event", "player", "game_id", "year", "trained_through", "mask",
               "slot", "success", "execution", "count_only", "role_aware"]
    d = rows[columns].copy().reset_index(drop=True)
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
    if full_panel:
        _check_panel(d)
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
        shifts, blind = _fit(h)
        x = test.join(shifts, on=ROLE).join(blind, on=BASE)
        x["support"] = np.select([x.calibration.isna(), x.delta.isna()],
                                 ["new_base", "new_role"], "seen")
        for model, term in [("blind", "calibration"), ("residual", "delta"),
                            ("fisher", "fisher_delta")]:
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
            scores = loss.mean()
            brier = p.sub(x.success, axis=0).pow(2).mean()
            calibration = p.mean() - x.success.mean()
            for method in METHODS:
                diff = loss.rsub(loss[method], axis=0)
                means = diff.mean()
                sums = diff.sub(means).groupby(x.game_id, observed=True).sum()
                g = len(sums)
                half = 1.96 * sums.std() * np.sqrt(g) / len(x)
                for m in MODELS:
                    delta = means[m]
                    results.append(dict(
                        year=year, support=support, method=method, model=m, n=len(x), games=g,
                        log_loss=scores[m], brier=brier[m], calibration=calibration[m],
                        delta=delta, low=delta-half[m], high=delta+half[m]))
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    args = parser.parse_args()
    data = pd.read_csv(args.input, dtype={"event": str, "player": str, "game_id": str})
    print(report(predict(data)).to_csv(index=False), end="")
