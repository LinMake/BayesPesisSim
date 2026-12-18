"""Common scoring tools. One prediction per outcome, fixed bins across all folds."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from scipy.stats import rankdata


def losses(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if (
        not len(y)
        or y.shape != p.shape
        or not np.isin(y, [0, 1]).all()
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Invalid binary observation or probability")
    return -np.log(np.clip(np.where(y, p, 1 - p), 1e-10, 1)), (p - y) ** 2


def binary(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ll, bs = losses(y, p)
    groups = np.minimum((p * bins).astype(int), bins - 1)
    curve = (
        pd.DataFrame(dict(bin=groups, observed=y, predicted=p))
        .groupby("bin")
        .agg(n=("observed", "size"), observed=("observed", "mean"), predicted=("predicted", "mean"))
        .reset_index()
    )
    ece = np.average(abs(curve.observed - curve.predicted), weights=curve.n)
    pos = int(y.sum())
    auc = intercept = slope = np.nan
    if 0 < pos < len(y):
        auc = (rankdata(p)[y == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos))
        # Unpenalized joint calibration fit. No finite slope for separated classes.
        if (
            np.ptp(p) > 0
            and p[y == 0].max() > p[y == 1].min()
            and p[y == 1].max() > p[y == 0].min()
        ):
            X = np.column_stack([np.ones(len(y)), logit(p.clip(1e-8, 1 - 1e-8))])

            def objective(b):
                eta = X @ b
                return np.mean(np.logaddexp(0, eta) - y * eta), X.T @ (expit(eta) - y) / len(y)

            fit = minimize(objective, [0.0, 1.0], jac=True, method="BFGS")
            if fit.success:
                intercept, slope = fit.x
    return (
        dict(
            n=len(p),
            log_loss=ll.mean(),
            brier=bs.mean(),
            auc=auc,
            ece=ece,
            accuracy=((p >= 0.5) == y).mean(),
            predicted=p.mean(),
            observed=y.mean(),
            intercept=intercept,
            slope=slope,
        ),
        curve,
    )


def counts(frame):
    """Reusable player or scoring count checks, with missing outcomes excluded explicitly."""
    rows = []
    for stat, g in frame.groupby("stat"):
        valid = g.dropna(subset=["observed", "expected"])
        diff = valid.expected - valid.observed
        rows.append(
            dict(
                stat=stat,
                n=len(valid),
                missing=len(g) - len(valid),
                observed=valid.observed.mean(),
                expected=valid.expected.mean(),
                bias=diff.mean(),
                mae=diff.abs().mean(),
                rmse=np.sqrt((diff ** 2).mean()),
            )
        )
    return pd.DataFrame(rows)


def paired(g, model, ref, cfg):
    """Paired differences. Resample whole local dates, never bets or independent events."""
    rng = np.random.default_rng(cfg["seed"])
    delta = np.array(losses(g.result, g[model])) - np.array(losses(g.result, g[ref]))
    clusters = (
        pd.DataFrame(delta.T, columns=["ll", "bs"])
        .assign(n=1)
        .groupby(g.day.to_numpy())
        .sum()
        .values
    )
    samples = rng.integers(len(clusters), size=(cfg["paired_samples"], len(clusters)))
    totals = clusters[samples].sum(axis=1)
    result = {}
    for j, key in enumerate(["log_loss", "brier"]):
        result[key + "_delta"] = delta[j].mean()
        result[key + "_low"], result[key + "_high"] = np.quantile(
            totals[:, j] / totals[:, 2], [0.025, 0.975]
        )
    return result


def season_folds(games, years):
    """Preseason train/test splits. Weekly updates inside test require an exclusive cutoff."""
    for year in years:
        train = games[games.year < year]
        test = games[games.year == year]
        if train.empty or test.empty or train.day.max() >= test.day.min():
            raise ValueError(f"Missing or overlapping history for {year}")
        yield year, train, test


def verify_cutoffs(frame):
    if (
        frame.cutoff_day.isna().any()
        or frame.day.isna().any()
        or (frame.cutoff_day > frame.day).any()
    ):
        raise ValueError("Fit cutoff must exclude the forecast day and everything later")


def evaluate(out, g, models, cfg):
    scores, curves, pairs = [], [], []
    ref = cfg["reference"]
    batches = [*g.groupby("year"), ("all", g)]
    recent = g[g.year.isin(cfg["priced_years"])]
    if not recent.empty:
        batches.append(("recent", recent))
    for year, batch in batches:
        for model in models:
            if model != ref:
                pairs.append(
                    dict(year=year, model=model, reference=ref, **paired(batch, model, ref, cfg))
                )
            for segment, part in [
                ("all", batch),
                *batch.groupby("segment"),
                *batch.groupby("phase_label"),
            ]:
                row, curve = binary(part.result, part[model], cfg["bins"])
                scores.append(dict(year=year, model=model, segment=segment, **row))
                if segment == "all":
                    curves.append(curve.assign(year=year, model=model))
    out.write("metrics", scores)
    out.write("calibration", pd.concat(curves))
    out.write("paired", pairs)
    yearly = pd.DataFrame(scores).query("year not in ['all','recent'] and segment == 'all'").copy()
    yearly["year"] = yearly.year.astype(int)
    stability = yearly.groupby("model").log_loss.agg(["mean", "median", "std", "max"]).reset_index()
    diff = yearly.pivot(index="year", columns="model", values="log_loss")
    stability["seasons_improved"] = stability.model.map(diff.lt(diff[ref], axis=0).sum())
    out.write("stability", stability)
    return pd.DataFrame(scores)
