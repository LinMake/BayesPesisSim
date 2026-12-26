"""Scoring success conditional on a confirmed attempt from a lone runner on third.

Work order 03. The probability of attempting, holds and unresolved mass stay
fixed. Only P(starting runner scores | confirmed attempt) is estimated and, when
enabled, substituted into the conditional destination mixture.

Labels follow ``joint_advance.LABELS`` for third: ``score`` is 1, ``out`` and
``wound`` are 0, ``hold`` and ``unresolved`` carry no success label. Total runs on
the turn are never used as a label. The input is a normalized adapter frame, so
this module does not depend on ``opportunity.labels`` or any sibling work order.

Nothing runs at import time. All functions are deterministic and never mutate
their inputs.
"""
import numpy as np
import pandas as pd

KEYS = ["game_id", "period", "inning", "turn", "appearance"]
D = KEYS + ["origin"]
REQUIRED = D + ["year", "outs", "slot", "attempt_y", "success_y"]
QUERY = ["outs", "slot"]
SCOPE = ["origin", "mask", "s"]
ORIGIN = 3
MASK = 4
PERIOD_MAX = 1
INNING_MAX = 3
OUTS_STRENGTH = 30.0
ROLE_STRENGTH = 50.0
JEFFREYS = 0.5
BINS = 125
CLASSES = ["other", "hold", "failure", "success"]
ATOL = 1e-9


def _require(frame, columns, name):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing columns {missing}")


def _integers(frame, column, low=None, high=None):
    """Return a column as int64, rejecting missing, fractional or out-of-range values."""
    values = frame[column]
    if values.dtype == bool or not pd.api.types.is_numeric_dtype(values):
        raise ValueError(f"{column} must be numeric integers")
    raw = values.to_numpy(dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError(f"{column} has missing or non-finite values")
    if (raw != np.round(raw)).any():
        raise ValueError(f"{column} has non-integer values")
    out = raw.astype(np.int64)
    if low is not None and (out < low).any():
        raise ValueError(f"{column} below {low}")
    if high is not None and (out > high).any():
        raise ValueError(f"{column} above {high}")
    return out


def _binary(frame, column):
    """Return float64 with NaN for an explicitly missing label. Reject anything but 0/1."""
    values = frame[column]
    if values.dtype == object and values.map(lambda v: isinstance(v, (str, bytes))).any():
        raise ValueError(f"{column} must be binary 0/1 or missing")
    missing = values.isna().to_numpy()
    raw = pd.to_numeric(values, errors="coerce").astype("Float64").to_numpy(
        dtype=float, na_value=np.nan
    )
    if (np.isnan(raw) & ~missing).any():
        raise ValueError(f"{column} must be binary 0/1 or missing")
    known = ~np.isnan(raw)
    if not np.isin(raw[known], [0.0, 1.0]).all():
        raise ValueError(f"{column} must be binary 0/1 or missing")
    return raw


def _context(frame):
    outs = _integers(frame, "outs", 0, 2)
    slot = _integers(frame, "slot", 1, 12)
    return outs, (slot - 1) // 3


def _scope(frame):
    """Return a boolean mask of rows that are a lone runner on third.

    Only ``outs`` and ``slot`` are required, and a minimal query is entirely in
    scope. Each optional context column that is supplied narrows the scope:
    ``period`` must be regulation 0-1, ``inning`` must be 0-3 (both must be
    non-negative integers when supplied), ``origin`` must be 3 and ``mask``
    must be 4. A supplied ``s`` must be a state
    code 0-23; without ``mask`` it narrows the scope to ``s == 8*outs + 4``, and
    with ``mask`` it must equal ``8*outs + mask`` on in-scope rows or the input
    is rejected as an inconsistent encoding.
    """
    outs = _integers(frame, "outs", 0, 2)
    inside = np.ones(len(frame), dtype=bool)
    if "period" in frame.columns:
        inside &= _integers(frame, "period", 0) <= PERIOD_MAX
    if "inning" in frame.columns:
        inside &= _integers(frame, "inning", 0) <= INNING_MAX
    if "origin" in frame.columns:
        inside &= _integers(frame, "origin") == ORIGIN
    if "mask" in frame.columns:
        inside &= _integers(frame, "mask", 0, 7) == MASK
    if "s" in frame.columns:
        s = _integers(frame, "s", 0, 23)
        expected = 8 * outs + MASK
        if "mask" in frame.columns:
            if (inside & (s != expected)).any():
                raise ValueError("s is inconsistent with 8*outs + mask")
        else:
            inside &= s == expected
    return inside


def _posterior(successes, n, mean, strength):
    alpha = successes + strength * mean
    beta = n - successes + strength * (1 - mean)
    return alpha, beta, alpha / (alpha + beta)


def fit(history, cutoff_year, outs_strength=OUTS_STRENGTH, role_strength=ROLE_STRENGTH):
    """Estimate P(score | confirmed attempt) for a lone runner on third.

    ``history`` has one row per D = (game_id, period, inning, turn, appearance,
    origin) with ``year``, ``outs`` (0-2), ``slot`` (1-12), ``attempt_y`` and
    ``success_y``. ``attempt_y`` is 1 for a confirmed attempt, 0 for a hold and
    missing when unclassified. ``success_y`` is 1 when the starting runner scored,
    0 for a wound or an ordinary failed attempt, and missing otherwise.

    Rows with ``year >= cutoff_year`` are dropped before any validation of labels,
    support or priors, so future rows cannot change the estimate. Holds,
    unclassified rows and attempts without a known outcome are excluded and
    counted. A success label on a hold or an unclassified row is rejected.

    The global rate uses a Jeffreys prior, (s + .5) / (n + 1). Outs cells shrink
    toward it with ``outs_strength`` prior observations, and (outs, role) cells
    with role = (slot - 1) // 3 shrink toward their outs mean with
    ``role_strength``. Extra columns such as total runs are ignored.

    Returns a dict with the global posterior, ``outs`` and ``role`` tables
    (alpha, beta, mean, support, successes), the fallback ``path``, strengths and
    sample/exclusion ``counts``.
    """
    _require(history, REQUIRED, "history")
    for s in (outs_strength, role_strength):
        if not np.isfinite(s) or s <= 0:
            raise ValueError("Prior strengths must be finite and positive")
    if isinstance(cutoff_year, bool) or not float(cutoff_year).is_integer():
        raise ValueError("cutoff_year must be an integer")
    cutoff_year = int(cutoff_year)
    year = _integers(history, "year")
    train = history.loc[year < cutoff_year]
    _integers(train, "game_id", 1)
    _integers(train, "period", 0, PERIOD_MAX)
    _integers(train, "inning", 0, INNING_MAX)
    _integers(train, "turn", 0)
    _integers(train, "appearance", 1)
    if (_integers(train, "origin") != ORIGIN).any():
        raise ValueError("Only a lone runner on third (origin=3) is supported")
    if "mask" in train.columns and (_integers(train, "mask") != MASK).any():
        raise ValueError("Only a lone runner on third (mask=4) is supported")
    if "s" in train.columns and not _scope(train).all():
        raise ValueError("s is inconsistent with a lone runner on third (8*outs + 4)")
    if train.duplicated(D).any():
        raise ValueError("Duplicate training D")
    outs, role = _context(train)
    attempt = _binary(train, "attempt_y")
    success = _binary(train, "success_y")
    labeled = ~np.isnan(success)
    if (labeled & (attempt == 0)).any():
        raise ValueError("Success label on a hold")
    if (labeled & np.isnan(attempt)).any():
        raise ValueError("Success label on an unclassified row")
    keep = (attempt == 1) & labeled
    used = pd.DataFrame(
        dict(outs=outs[keep], role=role[keep], y=success[keep].astype(np.int64))
    )
    n = int(keep.sum())
    s = int(used.y.sum())
    a0, b0 = s + JEFFREYS, n - s + JEFFREYS
    g = a0 / (a0 + b0)
    by_outs = used.groupby("outs").y.agg(successes="sum", support="size")
    alpha, beta, mean = _posterior(by_outs.successes, by_outs.support, g, outs_strength)
    by_outs = by_outs.assign(alpha=alpha, beta=beta, mean=mean)
    by_role = used.groupby(["outs", "role"]).y.agg(successes="sum", support="size")
    parent = by_outs["mean"].reindex(by_role.index.get_level_values("outs")).to_numpy()
    alpha, beta, mean = _posterior(by_role.successes, by_role.support, parent, role_strength)
    by_role = by_role.assign(alpha=alpha, beta=beta, mean=mean)
    counts = dict(
        rows=len(history),
        future=int((year >= cutoff_year).sum()),
        train=len(train),
        holds=int((attempt == 0).sum()),
        unclassified=int(np.isnan(attempt).sum()),
        unresolved=int(((attempt == 1) & ~labeled).sum()),
        attempts=n,
        successes=s,
        failures=n - s,
    )
    columns = ["alpha", "beta", "mean", "support", "successes"]
    return {
        "cutoff_year": cutoff_year,
        "strengths": dict(outs=float(outs_strength), role=float(role_strength)),
        "path": ("role", "outs", "global", "baseline"),
        "global": dict(alpha=a0, beta=b0, mean=g, support=n, successes=s),
        "outs": by_outs[columns],
        "role": by_role[columns],
        "counts": counts,
    }


def explain(model, query):
    """Return alpha, beta, mean, support and the fallback level for each query row.

    The level is ``role`` for a fitted (outs, role) cell, ``outs`` for an unseen
    role, ``global`` for unseen outs and ``baseline`` when the model has no
    attempts. Rows whose optional ``period``, ``inning``, ``origin``, ``mask`` or
    ``s`` context is not a regulation lone runner on third get ``out_of_scope`` with missing estimates (see
    ``predict``). Rows keep the query order. The index is positional.
    """
    _require(query, QUERY, "query")
    outs, role = _context(query)
    inside = _scope(query)
    n = len(query)
    result = pd.DataFrame(
        dict(
            alpha=np.full(n, np.nan),
            beta=np.full(n, np.nan),
            mean=np.full(n, np.nan),
            support=np.zeros(n, dtype=np.int64),
            path=np.where(inside, "baseline", "out_of_scope").astype(object),
        )
    )
    if model["global"]["support"] == 0:
        return result
    g = model["global"]
    for column in ["alpha", "beta", "mean", "support"]:
        result[column] = g[column]
    result["path"] = "global"
    hit = pd.MultiIndex.from_arrays([outs, role])
    for level, table, index in [("outs", model["outs"], pd.Index(outs)), ("role", model["role"], hit)]:
        pos = table.index.get_indexer(index)
        found = pos >= 0
        for column in ["alpha", "beta", "mean", "support"]:
            values = result[column].to_numpy().copy()
            values[found] = table[column].to_numpy()[pos[found]]
            result[column] = values
        result.loc[found, "path"] = level
    result.loc[~inside, ["alpha", "beta", "mean"]] = np.nan
    result.loc[~inside, "support"] = 0
    result.loc[~inside, "path"] = "out_of_scope"
    return result


def predict(model, query, baseline, enabled=False):
    """Return P(score | confirmed attempt) as float64, one value per query row.

    ``baseline`` is a scalar or a vector aligned with ``query``. With
    ``enabled=False`` the baseline is returned unchanged, bit for bit, and the
    model may be None. Enabled, fitted cells replace the baseline, unseen roles
    fall back to their outs mean, unseen outs to the global rate, and a model
    without any attempts keeps the baseline. Label columns on the query are
    ignored. Only the conditional success probability is returned.

    A minimal query with only ``outs`` and ``slot`` is treated as a lone runner
    on third. If the query also carries ``period``, ``inning``, ``origin``,
    ``mask`` or ``s``, rows outside that context (period > 1, inning > 3,
    origin != 3, mask != 4, or s != 8*outs + 4 when ``mask`` is absent) keep
    their baseline exactly, so a mixed simulation
    grid never has another origin's forecast overwritten. A supplied ``s`` that
    disagrees with ``8*outs + mask`` on an in-scope row is rejected.
    """
    _require(query, QUERY, "query")
    base = np.asarray(baseline, dtype=np.float64)
    if base.ndim == 0:
        base = np.full(len(query), float(base))
    else:
        base = base.copy()
    if base.shape != (len(query),):
        raise ValueError("baseline must be a scalar or match the query length")
    if not np.isfinite(base).all() or (base < 0).any() or (base > 1).any():
        raise ValueError("baseline must be finite probabilities")
    _context(query)
    _scope(query)
    if not enabled:
        return base
    if model is None:
        raise ValueError("An enabled prediction needs a fitted model")
    table = explain(model, query)
    fitted = table.path.isin(["role", "outs", "global"]).to_numpy()
    base[fitted] = table["mean"].to_numpy()[fitted]
    return base


def _cdf(array, name, n):
    a = np.asarray(array, dtype=np.float64)
    if a.shape != (n, BINS):
        raise ValueError(f"{name} must have shape ({n}, {BINS})")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} has non-finite values")
    if (a[:, 0] < -ATOL).any() or (np.diff(a, axis=1) < -ATOL).any():
        raise ValueError(f"{name} is not a nondecreasing CDF")
    if not np.allclose(a[:, -1], 1.0, atol=ATOL, rtol=0):
        raise ValueError(f"{name} does not end at unit mass")
    return a


def mix(masses, failure_cdf, success_cdf, unchanged_cdf, q):
    """Recombine fixed class masses with a replacement success probability.

    ``masses`` is (n, 4) ordered other, hold, failure, success and sums to one.
    The three CDFs are (n, 125) conditional normalized distributions over the
    joint (runs, next state) bins from the same proposal. ``unchanged_cdf`` is
    the pooled conditional distribution for other + hold. ``q`` is a scalar or
    (n,) probability. The result is

        (other + hold) * unchanged + (failure + success) * ((1 - q) * failure + q * success)

    so attempt and hold mass stay fixed and the joint run and destination
    probabilities within each class are preserved. With q equal to
    success / (failure + success) the parent distribution is restored. This is
    not ``credit_tables(..., attempt=True)``: its slope interpolates the attempt
    rate and must not be used as a success slope. Zero attempted mass returns the
    unchanged CDF without dividing.
    """
    m = np.asarray(masses, dtype=np.float64)
    if m.ndim != 2 or m.shape[1] != len(CLASSES):
        raise ValueError("masses must have shape (n, 4)")
    if not np.isfinite(m).all() or (m < 0).any():
        raise ValueError("masses must be finite and nonnegative")
    if not np.allclose(m.sum(axis=1), 1.0, atol=ATOL, rtol=0):
        raise ValueError("masses must sum to one per row")
    n = len(m)
    failure = _cdf(failure_cdf, "failure_cdf", n)
    success = _cdf(success_cdf, "success_cdf", n)
    unchanged = _cdf(unchanged_cdf, "unchanged_cdf", n)
    q = np.asarray(q, dtype=np.float64)
    q = np.full(n, float(q)) if q.ndim == 0 else q
    if q.shape != (n,):
        raise ValueError("q must be a scalar or have shape (n,)")
    if not np.isfinite(q).all() or (q < 0).any() or (q > 1).any():
        raise ValueError("q must be finite probabilities")
    kept = (m[:, 0] + m[:, 1])[:, None]
    attempted = (m[:, 2] + m[:, 3])[:, None]
    q = q[:, None]
    return kept * unchanged + attempted * ((1 - q) * failure + q * success)
