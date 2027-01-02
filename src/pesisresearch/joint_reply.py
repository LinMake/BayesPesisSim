"""Offline fourth-reply competing outcomes. No simulator integration."""
import numpy as np
import pandas as pd

from . import reply_pooling as rp

KEY = rp.KEY
CLASSES = ("third_out", "empty", "first_second", "other_live", "scoring", "stop")
FLAGS = ["third_out", "winning_turn", "exhaustion", "quarantined"]
VARIANTS = ["baseline"] + [f"{a}_{k}" for k in rp.STRENGTHS for a in ("joint", "empty")]


def _starts(d, fourth=False):
    rp._check_keys(d)
    if not (d.s.eq(17) & d.turn.eq(1) & d.inning.isin([3] if fourth else range(4))).fillna(False).all():
        raise ValueError("Expected s=17 replies")


def classify(rows):
    """Retain all starts with independent flags and explicit exclusion reasons."""
    _starts(rows)
    d = rows[KEY + ["s", "runs", "t", "ending"] + FLAGS].copy().reset_index(drop=True)
    valid = d[FLAGS].isin([True, False]).all(axis=1)
    third, win, exhausted, excluded = [d[f].eq(True).fillna(False) for f in FLAGS]
    terminal = d.t.eq(24).fillna(False)
    expected = np.select([b.to_numpy(bool) for b in (third, win, exhausted)],
                         ["third_out", "winning_turn", "exhaustion"], "continue")
    consistent = d.ending.eq(expected).fillna(False) & terminal.eq(third | win | exhausted)
    known = d.t.isin(range(16, 25)) & d.runs.isin(range(5))
    scoring = d.runs.gt(0).fillna(False)
    conditions = [excluded, d.ending.eq("quarantined").fillna(False),
                  ~valid | ~known | ~consistent]
    d["reason"] = np.select([c.to_numpy(bool) for c in conditions],
                            ["excluded_start", "excluded_successor", "ambiguous"], "")
    masks = [third, scoring, terminal, d.t.eq(16).fillna(False), d.t.eq(19).fillna(False)]
    d["outcome"] = np.select([m.to_numpy(bool) for m in masks],
                             ["third_out", "scoring", "stop", "empty", "first_second"],
                             "other_live")
    d.loc[d.reason.ne(""), "outcome"] = "quarantine"
    d["scoring_third"] = third & scoring & d.reason.eq("")
    d["live_scoreless"] = d.outcome.isin(CLASSES[1:4])
    return d


def _counts(h, x, key):
    table = pd.crosstab(h[key], h.outcome)
    return table.reindex(index=x[key], columns=CLASSES, fill_value=0).to_numpy(float)


def _put(x, name, p):
    x[[name + "_" + c for c in CLASSES]] = p


def _fold(h, x):
    labels = classify(h)
    h = rp._features(h, False)
    h["outcome"] = labels.outcome
    h = h[h.outcome.ne("quarantine")]
    common = h.outcome.value_counts().reindex(CLASSES, fill_value=0).to_numpy(float)
    role = _counts(h, x, "role")
    reply = _counts(h[h.inning.eq(3)], x, "band")
    x["history_excluded"] = len(labels) - len(h)
    x["common_n"] = len(h)
    x["role_n"] = role.sum(1).astype(int)
    x["reply_n"] = reply.sum(1).astype(int)
    x["live_n"] = reply[:, 1:4].sum(1).astype(int)
    x["level"] = np.select([x.common_n.eq(0), x.reply_n.gt(0), x.role_n.gt(0)],
                           ["unsupported", "reply", "role"], "common")
    base = (role + 120 * common / max(len(h), 1)) / (role.sum(1, keepdims=True) + 120)
    if h.empty:
        base[:] = np.nan
    _put(x, "baseline", base)
    live = base[:, 1:4].sum(1)
    other = base[:, 2:4].sum(1)
    adjust = (other > 0) & (x.live_n.to_numpy() > 0)
    x["empty_level"] = np.select([x.common_n.eq(0), live == 0, other == 0, adjust],
                                 ["unsupported", "no_live", "no_nonempty", "reply"], "baseline")
    for k in rp.STRENGTHS:
        joint = (reply + k * base) / (reply.sum(1, keepdims=True) + k)
        joint[x.reply_n.eq(0)] = base[x.reply_n.eq(0)]
        _put(x, f"joint_{k}", joint)
        # Smooth conditional emptiness only. Redistribute within live scoreless.
        p = base.copy()
        p[adjust, 1] = ((live[adjust] * reply[adjust, 1] + k * base[adjust, 1])
                        / (x.live_n.to_numpy()[adjust] + k))
        p[adjust, 2:4] *= ((live[adjust] - p[adjust, 1]) / other[adjust])[:, None]
        _put(x, f"empty_{k}", p)
    return x


def predict(history, heldout):
    """Use only the appearance key, origin and slot for held-out starts."""
    _starts(heldout, fourth=True)
    if heldout.empty or not history.year.isin(range(1, 10000)).all():
        raise ValueError("Empty panel or invalid season")
    features = rp._features(heldout.reset_index(drop=True), False).drop(columns="tier")
    folds = []
    for year, x in features.groupby("year"):
        h = history[history.year.lt(year)].reset_index(drop=True)
        if h.game_id.isin(x.game_id).any():
            raise ValueError("Held-out fixture in history")
        folds.append(_fold(h, x.copy()))
    return pd.concat(folds).sort_index()


def _report(group, repeats, seed):
    eligible = group[group.outcome.ne("quarantine")]
    x = eligible[eligible.level.ne("unsupported")]
    y = (x.outcome.to_numpy()[:, None] == np.array(CLASSES)).astype(float)
    losses, calibration = {}, {}
    for name in VARIANTS:
        p = x[[name + "_" + c for c in CLASSES]].to_numpy(float)
        if not ((p >= 0).all() and (p <= 1).all()
                and np.allclose(p.sum(1), 1, atol=1e-12, rtol=0)):
            raise ValueError("Invalid probability vector")
        actual = (p*y).sum(1)
        losses[name] = (((p-y)**2).sum(1), -np.log(np.maximum(actual, 1e-15)))
        stats = {"zero_hits": int((actual == 0).sum())}
        for j, c in enumerate(CLASSES):
            stats["observed_" + c] = int(y[:, j].sum())
            stats["mean_" + c] = p[:, j].mean() if len(x) else np.nan
        calibration[name] = stats
    comparisons = [(m, "baseline") for m in VARIANTS]
    comparisons += [(f"joint_{k}", f"empty_{k}") for k in rp.STRENGTHS]
    deltas = {(a, b, j): losses[a][j]-losses[b][j] for a, b in comparisons for j in range(2)}
    ci = rp._intervals(x, deltas, repeats, seed) if len(x) else {}
    for a, b in comparisons:
        row = dict(variant=a, reference=b, starts=len(group), eligible=len(eligible),
                   quarantined=len(group)-len(eligible), live=int(eligible.live_scoreless.sum()),
                   n=len(x), games=x.game_id.nunique(), reply_supported=int(x.reply_n.gt(0).sum()),
                   empty_adjustable=int(x.empty_level.eq("reply").sum()), **calibration[a])
        for j, metric in enumerate(("brier", "logloss")):
            row[metric] = losses[a][j].mean() if len(x) else np.nan
            row[metric+"_delta"] = deltas[a,b,j].mean() if len(x) else np.nan
            row[metric+"_low"], row[metric+"_high"] = ci.get((a,b,j), (np.nan, np.nan))
        yield row


def evaluate(predictions, outcomes, *, repeats=2000, seed=270037):
    """Return grouped paired scores and a private appearance-level outcome audit."""
    _starts(predictions, fourth=True)
    audit = classify(outcomes)
    d = predictions.merge(audit, on=KEY + ["s"], how="outer", validate="1:1", indicator=True)
    if repeats < 1 or not d._merge.eq("both").all():
        raise ValueError("Unmatched starts or invalid repeats")
    d = d.sort_values(KEY)
    rows = []
    for year, fold in [("all", d), *d.groupby("year")]:
        combined = fold[fold.band.isin(["2-3", "4-6"])]
        for band, group in [("all", fold), ("2-6", combined), *fold.groupby("band")]:
            if len(group):
                rows.extend(dict(year=year, band=band, **r) for r in _report(group, repeats, seed))
    return pd.DataFrame(rows), audit
