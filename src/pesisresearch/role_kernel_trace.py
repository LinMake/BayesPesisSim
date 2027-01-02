"""Read-only, earlier-season role kernel reconstruction for two-out replies."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bayespesissim.simulation.batting_roles import kernels
from bayespesissim.simulation.markov import grid
from bayespesissim.simulation.transitions import expectancy, kernel
from .conditional import advance_accept, credit_tables
from .horizon import groups

ITEM = np.arange(125)
DEST = ITEM % 25
RUNS = ITEM // 25
RULE = {"FourthOpen": 2, "CleanClock": 6}


def _integer(value, low, high):
    if not np.isfinite(value) or int(value) != value or not low <= value <= high:
        raise ValueError(f"Expected integer in [{low}, {high}]")
    return int(value)


def ability_index(shift, theta):
    """Match conditional.turn using the actual side shift and slot effect."""
    if not np.isfinite([shift, theta]).all():
        raise ValueError("Invalid ability inputs")
    return max(0, min(260, round((shift + theta + .65) * 200)))


def _check(p):
    if (p.shape != (125,) or not np.isfinite(p).all() or p.min() < -1e-12
            or abs(p.sum() - 1) > 1e-12):
        raise ValueError("Invalid joint distribution")
    return np.maximum(p, 0) / np.maximum(p, 0).sum()


@dataclass
class Fit:
    year: int
    model: str
    counts: np.ndarray
    labels: np.ndarray
    cdf: object
    extra: object
    ev: object
    audit: dict


def fit(history, year, model):
    """Fit once per model/year. Attach first-only labels to the state rows upstream."""
    year = _integer(year, 2022, 9999)
    if model not in RULE:
        raise ValueError("Unknown model")
    years = pd.to_numeric(history.year, errors="raise")
    if years.isna().any() or not years.between(1, 9999).all() or not years.eq(years.round()).all():
        raise ValueError("Invalid season")
    d = history.loc[years.lt(year)].copy()
    if not d.usable.isin([True, False]).all():
        raise ValueError("Invalid usable flag")
    audit = dict(not_prior=len(history)-len(d), unusable=int(d.usable.eq(False).sum()),
                 rule=RULE[model])
    d = d[d.usable.eq(True)].copy()
    for col, low, high in [("s", 0, 23), ("slot", 1, 12), ("runs", 0, 4), ("t", 0, 24)]:
        v = pd.to_numeric(d[col], errors="raise")
        if not (v.between(low, high) & v.eq(v.round())).fillna(False).all():
            raise ValueError(col)
        d[col] = v.astype(int)
    if model == "CleanClock" and d.loc[d.t.eq(24), "end"].isna().any():
        raise ValueError("Missing terminal reason")
    remove = d.t.eq(24) & d.end.eq("rotation_candidate") if model == "CleanClock" else d.t.eq(-1)
    audit["rotation_excluded"] = int(remove.sum())
    d = d[~remove].copy()
    audit["training_rows"] = len(d)
    for key, expected in [("mask", d.s % 8), ("outs", d.s // 8)]:
        if key in d and not d[key].eq(expected).fillna(False).all():
            raise ValueError(f"Inconsistent {key}")
        d[key] = expected
    counts = np.zeros((4, 24, 125), dtype=np.int64)
    np.add.at(counts, (groups(d), d.s, d.runs*25 + d.t), 1)
    audit["missing_states"] = tuple(np.flatnonzero(counts.sum((0, 2)) == 0).tolist())
    labels = np.zeros((4, 3, 3, 125), dtype=np.int64)
    first = d[d["mask"].eq(1)].copy()
    if "label" not in first:
        first["label"] = np.nan
    if not first.label.dropna().isin([0, 1, 2]).all():
        raise ValueError("Expected first-only labels 0, 1 or 2")
    audit["missing_labels"] = int(first.label.isna().sum())
    tagged = first.dropna(subset=["label"]).copy()
    tagged["label"] = tagged.label.astype(int)
    np.add.at(labels, (groups(tagged), tagged.outs, tagged.label, tagged.runs*25 + tagged.t), 1)
    cdf = extra = ev = None
    if not audit["missing_states"]:
        ev, _ = expectancy(kernel(d))
        cdf = kernels(d, True)
    if cdf is None:
        audit["credit"] = "missing_states"
    elif audit["missing_labels"]:
        audit["credit"] = "missing_labels"
    elif (labels.sum((0, 3))[:, :2] == 0).any():
        audit["credit"] = "unsupported_label"
    else:
        extra = credit_tables(tagged, d, cdf)
        audit["credit"] = "available"
    return Fit(year, model, counts, labels, cdf, extra, ev, audit)


def _condition(fitted, role, j, q, tilt):
    """Independently mix failure/success/other bins and check the fitted CDF."""
    intercept, slope, confirmed, rate = fitted.extra
    key = (role, j, 2)
    raw = fitted.labels[:, 2]
    pooled = raw.sum(axis=0)
    joint = (raw[role] + 120 * pooled / pooled.sum()) * tilt
    joint /= joint.sum()
    failure, success, other = joint
    p = other + confirmed[key] * ((1-q)*failure/failure.sum() + q*success/success.sum())
    target = intercept[key] + q*slope[key]
    error = np.max(np.abs(p.cumsum() - target))
    np.testing.assert_allclose(p.cumsum(), target, rtol=0, atol=1e-12)
    return _check(p), error, rate[key]


def trace(fitted, *, year, s, slot, j=None, q=None, appearance=None, skill=None, delta=None):
    """Return a 125-row mass table and stage diagnostics for one held-out context."""
    if year != fitted.year or s not in (17, 23):
        raise ValueError("Invalid forecast context")
    slot = _integer(slot, 1, 12)
    if appearance is not None:
        appearance = _integer(appearance, 1, 150)
    if j is not None:
        j = _integer(j, 0, 260)
    if q is not None and (not np.isfinite(q) or q > 1):
        raise ValueError("Invalid proposal rate")
    r = (slot-1)//3
    target = int(s == 23)
    subset = (DEST != 24) & (RUNS == target)
    raw = fitted.counts[r, s]
    common = fitted.counts[:, s].sum(axis=0)
    group = "joker" if slot > 9 else "7-9" if slot >= 7 else "2-6" if slot >= 2 else "1"
    band = ("unknown" if appearance is None else "1-4" if appearance < 5
            else "5-8" if appearance <= 8 else "9+")
    info = dict(fitted.audit, model=fitted.model, year=year, s=s, runs=target, slot=slot,
                slot_group=group, role=r, appearance=appearance, phase=band, j=j,
                role_n=raw.sum(), state_n=common.sum(), role_live_n=raw[subset].sum(),
                state_live_n=common[subset].sum(), role_empty_n=raw[subset & (DEST == 16)].sum(),
                fallback=bool(s == 17 and q is not None and q < 0))
    if s == 17:
        for index, name in enumerate(("failure_n", "success_n", "other_n")):
            info[name] = fitted.labels[r, 2, index].sum()
    table = pd.DataFrame(dict(item=ITEM, runs=RUNS, t=DEST))
    records = []

    def add(stage, p, status, error=np.nan):
        table[stage] = np.nan if p is None else _check(p)
        live = np.nan if p is None else p[subset].sum()
        empty = np.nan if p is None else p[target*25+16]
        records.append(dict(info, stage=stage, status=status, cdf_error=error,
                            terminal=np.nan if p is None else p[DEST == 24].sum(),
                            live=live, empty_mass=empty, empty_given_live=empty/live if live > 0 else np.nan))

    add("empirical", raw/raw.sum() if raw.sum() else None, "ok" if raw.sum() else "no_role")
    pool = (raw + 120*common/common.sum())/(raw.sum()+120) if common.sum() else None
    add("pooled", pool, "no_state" if pool is None else "ok" if raw.sum() else "pool_only")
    ability = proposal = accepted = None
    error = np.nan
    status = "missing_states" if fitted.cdf is None else "missing_ability"
    if fitted.cdf is not None and j is not None:
        tilt = np.exp(grid[j]*(RUNS + fitted.ev[DEST] - fitted.ev[s]))
        ability = pool * tilt
        ability /= ability.sum()
        expected = fitted.cdf[r, j, s]
        error = np.max(np.abs(ability.cumsum()-expected))
        np.testing.assert_allclose(ability.cumsum(), expected, rtol=0, atol=1e-12)
        status = "ok"
    add("ability", ability, status, error)
    error = np.nan
    if ability is not None:
        if s == 23 or info["fallback"]:
            proposal = ability.copy()
            status = "loaded_unchanged" if s == 23 else "negative_q_base"
        elif q is None:
            status = "missing_q"
        elif fitted.extra is None:
            status = fitted.audit["credit"]
        else:
            proposal, error, info["neutral_q"] = _condition(fitted, r, j, q, tilt)
    add("first_only", proposal, status, error)
    if proposal is not None:
        if skill is None or (s == 17 and delta is None):
            status = "missing_acceptance"
        else:
            weights = np.asarray(skill, dtype=float)
            if (weights.shape != (125,) or not np.isfinite(weights).all()
                    or weights.min() <= 0 or weights.max() > 1):
                raise ValueError("Invalid acceptance weights")
            if s == 17:
                if not np.isfinite(delta):
                    raise ValueError("Invalid runner effect")
                weights = weights * np.array([advance_accept(delta, 1, i) for i in range(125)])
            accepted = proposal * weights
            if accepted.sum() <= 0:
                raise ValueError("No accepted mass")
            accepted /= accepted.sum()
            status = "analytic"
    add("accepted_law", accepted, status)
    return table, pd.DataFrame(records)
