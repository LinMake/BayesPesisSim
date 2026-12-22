"""Validate and separate availability from call rates on reached turns."""
import numpy as np
import pandas as pd
from .inning_report import compare
from .joker_remaining import MODELS, ACTIONS, USED
from .joint_matches import ROOT, completed
from .runner_seeds import SEEDS


def counts(data):
    a = data.copy()
    a["n"] = a[ACTIONS].sum(axis=1)
    a["calls"] = a.n - a.regular
    a["available"] = a.n * (a.used != 7)
    a["remaining"] = a.n * (3 - USED[a.used])
    for bit, name in enumerate(ACTIONS[1:]):
        used = (a.used & (1 << bit)) != 0
        if a.loc[used, name].sum() != 0:
            raise ValueError("Reused joker")
        a["free" + name[1:]] = a.n * ~used
    return a


def rates(data, dims):
    cols = ["n", "calls", "available", "remaining", "free10", "free11", "free12"]
    d = data.groupby(["model", *dims])[cols + ACTIONS[1:]].sum().reset_index()
    d["call_rate"] = d.calls / d.n
    d["if_available"] = d.calls / d.available
    d["p_available"] = d.available / d.n
    d["mean_left"] = d.remaining / d.n
    return d


def decomposition(a):
    """Standardize each model to observed mask frequencies within the band.

    Retain the observed conditional rate for any masks with no simulated
    support. Report this imputed mass so the convention is visible.
    """
    z = a.groupby(["model", "used"])[["calls", "n"]].sum()
    ref = z.loc["observed"]
    w = ref.n / ref.n.sum()
    actual = ref.calls.sum() / ref.n.sum()
    rows = []
    for model in MODELS:
        m = z.loc[model]
        pred = m.calls.sum() / m.n.sum()
        conditional = (m.calls / m.n).reindex(w.index)
        std = (w * conditional.fillna(ref.calls / ref.n)).sum()
        rows.append(dict(model=model, observed=actual, simulated=pred, standardized=std,
                         mask_mix=pred-std, within_mask=std-actual,
                         missing_mass=w[conditional.isna()].sum()))
    return pd.DataFrame(rows)


def diagnostics(read, save, audit):
    a = counts(read("availability", audit))
    excluded = read("exclusions", audit)
    obs = a[a.model == "observed"]
    np.testing.assert_array_equal(obs.groupby("year").n.sum(), excluded.rows-excluded.censored)
    if a.loc[a.appearance == 1, "used"].any():
        raise ValueError("Mask leaked across halves")
    save("exclusions", excluded)
    scores = read("decision_scores", audit)
    save("decisions", scores)
    save("turns", rates(a, ["inning", "appearance"]))
    masks = a.groupby(["model", "appearance", "used"])[ACTIONS].sum().reset_index()
    save("masks", masks)
    parts, bands = [], []
    for part, frame in [("all", a), ("first", a[a.inning == 1]), ("later", a[a.inning != 1])]:
        z = frame.assign(band=np.searchsorted([1, 2, 3, 6, 9], frame.appearance))
        bands.append(rates(z, ["band"]).assign(scope=part))
        for band, subset in [*z.groupby("band"), ("7+", z[z.appearance >= 7])]:
            parts.append(decomposition(subset).assign(scope=part, band=band))
    save("bands", pd.concat(bands))
    save("decomposition", pd.concat(parts))
    repeated = []
    for i in SEEDS:
        folder = completed(ROOT, f"JokerRemainingAudit{i}")
        r = counts(read("availability", folder))
        pd.testing.assert_frame_equal(obs.reset_index(drop=True),
                                      r[r.model == "observed"].reset_index(drop=True))
        pd.testing.assert_frame_equal(scores, read("decision_scores", folder))
        r = r[(r.model != "observed") & (r.inning == 1)]
        repeated.append(rates(r.assign(late=r.appearance >= 7), ["late"]).assign(seed=i))
    save("repeat_calls", pd.concat(repeated))


if __name__ == "__main__":
    pairs = list(zip(MODELS[1:], MODELS[:-1])) + [(m, MODELS[0]) for m in MODELS[2:]]
    compare("JokerRemaining", "JokerComparison", MODELS, pairs, diagnostics)
