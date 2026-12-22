"""Hierarchical batter effects on scoring success from third, beyond a supplied context forecast.

Offline adapter (work order 04), never wired into the simulator by this module. It estimates the
batter's incremental contribution to *conditional* scoring success: among confirmed attempts by a
lone runner on third (origin 3, mask 4), did the runner score? Attempt propensity, runner,
pitcher and team effects are deliberately out of scope.

Shared estimation interface (tasks 04-06)
-----------------------------------------
``fit(history, cutoff_year, ...) -> model``, ``effects(model) -> DataFrame`` and
``predict(model, query, baseline, enabled=False) -> float64 probabilities``.

History columns: the event key D = (game_id, period, inning, turn, appearance, origin), ``year``,
``attempt_y`` (1 attempt, 0 hold, missing unknown), ``success_y`` (1 scored, 0 failed, missing
unknown; must be missing for holds), ``baseline_p`` (the parent model's chronological conditional
success forecast, strictly inside (0, 1) on fitted rows) and ``batter`` (the batter matched to the
actual historical play; a positive integer or missing). An optional ``mask`` column, when present,
must equal 4 for a row to be fitted. Other columns (slot, outs, ...) are ignored: slots, including
joker slots 10-12, are positions and never player IDs.

Model
-----
For one field with levels j and rows i the effect enters once on the logit scale,

    logit P(success_i) = logit(baseline_p_i) + b_{j(i)},   b_j ~ N(0, prior_sd^2) independently,

and ``fit`` maximises sum_i [y_i eta_i - log(1 + exp(eta_i))] - sum_j b_j^2 / (2 prior_sd^2).
This is hierarchical MAP with a Laplace (curvature) uncertainty, not posterior sampling. Effects
are uncentred and there is no new global intercept, so the parent forecast keeps its calibration
and an unseen or missing batter contributes exactly zero. With a single one-hot field the
penalised Hessian is exactly diagonal, so ``sd = 1 / sqrt(sum p(1-p) + prior_sd^-2)`` is the full
Laplace marginal SD at the MAP rather than a diagonal approximation of a joint fit. The problem
separates by batter, so it is solved by a vectorised, step-halving Newton iteration; each
batter's estimate depends only on that batter's own rows.

Effects are associations with conditional scoring success, including selection into attempts and
any tactics correlated with the batter. They are not causal batting skill.

Integration hook: ``lineup(model, line, keys)`` gathers per-position logit increments in
[game, side, slot] order from a lineup table indexed by (game_id, team) with slot columns
"1".."12", exactly as ``hitter.prepare`` gathers IDs; ``shift(baseline, delta)`` then applies an
increment to simulated conditional success probabilities. Both preserve the baseline exactly
wherever the increment is zero or the baseline is 0 or 1.
"""
import numpy as np
import pandas as pd
from scipy.special import expit, logit

FIELD = "batter"
PRIOR_SD = 0.25
ORIGIN = 3
MASK = 4
KEYS = ["game_id", "period", "inning", "turn", "appearance"]
D = KEYS + ["origin"]
REQUIRED = D + ["year", "attempt_y", "success_y", "baseline_p", FIELD]
SLOTS = [str(i) for i in range(1, 13)]
# Optional query context columns at inference: (column, eligible values, low, high). Rows outside
# the fitted lone-third regulation scope keep the parent forecast exactly.
# s = 8 * outs + mask, so the lone-third states are 4, 12 and 20.
CONTEXT = [
    ("origin", [ORIGIN], 0, None),
    ("mask", [MASK], 0, 7),
    ("period", [0, 1], 0, None),
    ("inning", [0, 1, 2, 3], 0, None),
    ("s", [MASK, 8 + MASK, 16 + MASK], 0, 23),
]
COLUMNS = ["field", "entity_id", "n", "hits", "delta", "sd", "prior_sd"]
# Exclusion counts, applied in this order so that every row is counted once.
COUNTS = [
    "rows",
    "future",
    "not_lone_third",
    "hold",
    "unknown_attempt",
    "unknown_success",
    "missing_batter",
    "used",
]
METHOD = "hierarchical MAP, Laplace SD (exact diagonal for one field), not posterior sampling"
# Convergence: max_j |gradient_j| / (n_j + 1) on the summed penalised objective.
GTOL = 1e-12
MAXITER = 200
# float64 represents every integer exactly only up to 2**53.
EXACT = 2**53
INT64_MAX = np.iinfo(np.int64).max


def _integers(values, name, allow_missing=False, low=None, high=None):
    """Exact int64 conversion. Returns (values, missing). Missing entries hold 0.

    Rejects booleans, strings, non-integral or non-finite floats, floats narrower than float64
    and floats at or above 2**53, so large IDs are never rounded through a float.
    """
    if not isinstance(values, (pd.Series, pd.Index, np.ndarray)):
        # Lists stay object so pandas cannot infer a lossy float column.
        values = np.asarray(list(values) if not isinstance(values, list) else values, dtype=object)
    s = pd.Series(values).reset_index(drop=True)
    n = len(s)
    dtype = s.dtype
    out = np.zeros(n, np.int64)
    missing = np.zeros(n, bool)
    if n == 0:
        pass
    elif pd.api.types.is_bool_dtype(dtype):
        raise ValueError(f"{name}: boolean values are not integers")
    elif pd.api.types.is_integer_dtype(dtype):
        missing = s.isna().to_numpy()
        present = s[~missing]
        if pd.api.types.is_unsigned_integer_dtype(dtype) and len(present):
            if int(present.max()) > INT64_MAX:
                raise ValueError(f"{name}: value exceeds int64")
        out[~missing] = present.to_numpy(np.int64)
    elif pd.api.types.is_float_dtype(dtype):
        if np.dtype(getattr(dtype, "numpy_dtype", dtype)) != np.float64:
            raise ValueError(f"{name}: {dtype} cannot represent IDs exactly; use int64")
        v = s.to_numpy(np.float64, na_value=np.nan)
        missing = np.isnan(v)
        present = v[~missing]
        if not np.isfinite(present).all() or (present != np.floor(present)).any():
            raise ValueError(f"{name}: non-integral value")
        if (np.abs(present) >= EXACT).any():
            raise ValueError(f"{name}: float value at or above 2**53 is not exact; use int64")
        out[~missing] = present.astype(np.int64)
    elif dtype == object:
        for i, x in enumerate(s.to_numpy(object)):
            if x is None or x is pd.NA or (isinstance(x, (float, np.floating)) and np.isnan(x)):
                missing[i] = True
            elif isinstance(x, (bool, np.bool_)):
                raise ValueError(f"{name}: boolean value at position {i}")
            elif isinstance(x, (int, np.integer)):
                if not -INT64_MAX <= int(x) <= INT64_MAX:
                    raise ValueError(f"{name}: value exceeds int64 at position {i}")
                out[i] = int(x)
            elif isinstance(x, (float, np.float64)):
                if not np.isfinite(x) or x != np.floor(x) or abs(x) >= EXACT:
                    raise ValueError(f"{name}: inexact value {x!r} at position {i}")
                out[i] = int(x)
            else:
                raise ValueError(f"{name}: malformed value {x!r} at position {i}")
    else:
        raise ValueError(f"{name}: unsupported dtype {dtype}")
    if missing.any() and not allow_missing:
        raise ValueError(f"{name}: missing values")
    present = out[~missing]
    if low is not None and (present < low).any():
        raise ValueError(f"{name}: values below {low}")
    if high is not None and (present > high).any():
        raise ValueError(f"{name}: values above {high}")
    return out, missing


def _ids(values, name):
    """Positive integer IDs or explicit missing values."""
    return _integers(values, name, allow_missing=True, low=1)


def _binary(values, name):
    """0/1 labels as float64 with NaN for missing. Rejects any other value."""
    s = pd.Series(values).reset_index(drop=True)
    if s.dtype == object or pd.api.types.is_bool_dtype(s.dtype):
        missing = s.isna().to_numpy()
        v = np.full(len(s), np.nan)
        for i, x in enumerate(s.to_numpy(object)):
            if missing[i]:
                continue
            if isinstance(x, (bool, np.bool_)):
                v[i] = float(x)
            elif isinstance(x, (int, float, np.integer, np.floating)) and x in (0, 1):
                v[i] = float(x)
            else:
                raise ValueError(f"{name}: labels must be 0, 1 or missing")
        return v
    if not pd.api.types.is_numeric_dtype(s.dtype):
        raise ValueError(f"{name}: labels must be 0, 1 or missing")
    v = s.to_numpy(np.float64, na_value=np.nan)
    if not np.isin(v[~np.isnan(v)], (0.0, 1.0)).all():
        raise ValueError(f"{name}: labels must be 0, 1 or missing")
    return v


def _probabilities(values, n, name, strict):
    """float64 probabilities; strictly interior when strict, else within [0, 1]."""
    if isinstance(values, (pd.Series, pd.Index)):
        values = values.to_numpy()
    v = np.asarray(values)
    if v.dtype == object or v.dtype.kind not in "fiu":
        raise ValueError(f"{name}: must be numeric")
    v = v.astype(np.float64)
    if v.ndim != 1 or len(v) != n:
        raise ValueError(f"{name}: expected a vector of length {n}, got shape {v.shape}")
    if not np.isfinite(v).all():
        raise ValueError(f"{name}: non-finite probability")
    if strict and ((v <= 0) | (v >= 1)).any():
        raise ValueError(f"{name}: training baseline must be strictly inside (0, 1)")
    if ((v < 0) | (v > 1)).any():
        raise ValueError(f"{name}: probability outside [0, 1]")
    return v


def _prior(prior_sd):
    if isinstance(prior_sd, (bool, np.bool_)) or not isinstance(
        prior_sd, (int, float, np.integer, np.floating)
    ):
        raise ValueError("prior_sd must be a positive finite number")
    if not np.isfinite(prior_sd) or prior_sd <= 0:
        raise ValueError("prior_sd must be a positive finite number")
    return float(prior_sd)


def _objective(b, index, offset, y, precision):
    """Per-level penalised negative log likelihood, gradient and curvature (all length m).

    The summed objective is value.sum(); fit minimises it. Uses stable logaddexp and expit.
    """
    m = len(b)
    eta = offset + b[index]
    p = expit(eta)
    value = np.bincount(index, np.logaddexp(0.0, eta) - y * eta, m) + 0.5 * precision * b * b
    grad = np.bincount(index, p - y, m) + precision * b
    curvature = np.bincount(index, p * (1.0 - p), m) + precision
    return value, grad, curvature


def _empty(prior_sd, cutoff_year, counts):
    return dict(
        field=FIELD,
        prior_sd=prior_sd,
        cutoff_year=cutoff_year,
        entity_id=np.zeros(0, np.int64),
        n=np.zeros(0, np.int64),
        hits=np.zeros(0, np.int64),
        delta=np.zeros(0),
        sd=np.zeros(0),
        counts=counts,
        converged=True,
        gradient=0.0,
        iterations=0,
        objective=0.0,
        method=METHOD,
    )


def fit(history, cutoff_year, prior_sd=PRIOR_SD, maxiter=MAXITER, strict=True):
    """Hierarchical MAP batter increments to conditional scoring success from third.

    Rows with ``year >= cutoff_year`` are removed before anything else is read beyond ``year``,
    so later seasons cannot affect validation, vocabulary or estimates. Training rows must have
    unique D keys and valid encodings (ValueError otherwise). Fitted rows are confirmed attempts
    (attempt_y == 1) with a binary success_y, origin 3, mask 4 when a mask column is present, and
    a known batter; every excluded row is counted in ``model["counts"]``. No training rows is a
    valid sparse case and yields a model with no effects. Raises ValueError when ``strict`` and
    the Newton iteration misses the gradient tolerance. ``history`` is not modified.
    """
    if not isinstance(history, pd.DataFrame):
        raise TypeError("history must be a DataFrame")
    if isinstance(cutoff_year, (bool, np.bool_)) or not isinstance(cutoff_year, (int, np.integer)):
        raise ValueError("cutoff_year must be an integer")
    cutoff_year = int(cutoff_year)
    prior_sd = _prior(prior_sd)
    absent = [c for c in REQUIRED if c not in history.columns]
    if absent:
        raise ValueError(f"history is missing columns {absent}")
    if history.columns.duplicated().any():
        raise ValueError("history has duplicate column names")

    year, _ = _integers(history["year"], "year")
    train = year < cutoff_year
    counts = dict.fromkeys(COUNTS, 0)
    counts["rows"] = len(history)
    counts["future"] = int((~train).sum())
    h = history.iloc[np.flatnonzero(train)]

    key = {}
    key["game_id"] = _integers(h["game_id"], "game_id", low=1)[0]
    key["period"] = _integers(h["period"], "period", low=0, high=1)[0]
    key["inning"] = _integers(h["inning"], "inning", low=0, high=3)[0]
    key["turn"] = _integers(h["turn"], "turn", low=0)[0]
    key["appearance"] = _integers(h["appearance"], "appearance", low=1)[0]
    key["origin"] = _integers(h["origin"], "origin", low=1, high=4)[0]
    if pd.DataFrame(key).duplicated().any():
        raise ValueError("duplicate training event keys D")
    batter, unknown = _ids(h[FIELD], FIELD)
    attempt = _binary(h["attempt_y"], "attempt_y")
    success = _binary(h["success_y"], "success_y")
    if (~np.isnan(success) & (attempt == 0)).any():
        raise ValueError("success_y is set on a hold (attempt_y == 0)")
    if (~np.isnan(success) & np.isnan(attempt)).any():
        raise ValueError("success_y is set while attempt_y is unknown")

    keep = key["origin"] == ORIGIN
    if "mask" in h.columns:
        keep &= _integers(h["mask"], "mask", low=0, high=7)[0] == MASK
    counts["not_lone_third"] = int((~keep).sum())
    for name, drop in [
        ("hold", attempt == 0),
        ("unknown_attempt", np.isnan(attempt)),
        ("unknown_success", np.isnan(success)),
        ("missing_batter", unknown),
    ]:
        counts[name] = int((keep & drop).sum())
        keep &= ~drop
    counts["used"] = int(keep.sum())
    if not keep.any():
        return _empty(prior_sd, cutoff_year, counts)

    rows = np.flatnonzero(keep)
    column = h["baseline_p"]
    if pd.api.types.is_bool_dtype(column.dtype) or not pd.api.types.is_numeric_dtype(column.dtype):
        raise ValueError("baseline_p must be a numeric column")
    base = column.to_numpy(np.float64, na_value=np.nan)[rows]
    base = _probabilities(base, len(rows), "baseline_p", True)
    y = success[rows]
    entity, index = np.unique(batter[rows], return_inverse=True)
    m = len(entity)
    n = np.bincount(index, minlength=m)
    offset = logit(base)
    precision = np.full(m, prior_sd**-2.0)
    b = np.zeros(m)
    value, grad, curvature = _objective(b, index, offset, y, precision)
    iterations = 0
    while np.abs(grad / (n + 1)).max() > GTOL and iterations < maxiter:
        step = grad / curvature
        t = np.ones(m)
        for _ in range(60):
            trial = b - t * step
            new = _objective(trial, index, offset, y, precision)
            # Armijo per level, with a rounding allowance near the optimum.
            bad = new[0] > value - 1e-4 * t * grad * step + 1e-13 * (1 + np.abs(value))
            if not bad.any():
                break
            t = np.where(bad, 0.5 * t, t)
        b = trial
        value, grad, curvature = new
        iterations += 1
    gradient = float(np.abs(grad).max())
    converged = bool(np.abs(grad / (n + 1)).max() <= GTOL)
    if strict and not converged:
        raise ValueError(f"MAP fit did not converge: gradient {gradient:.2e}")
    model = _empty(prior_sd, cutoff_year, counts)
    model.update(
        entity_id=entity.astype(np.int64),
        n=n.astype(np.int64),
        hits=np.bincount(index, y, m).round().astype(np.int64),
        delta=b,
        sd=1.0 / np.sqrt(curvature),
        converged=converged,
        gradient=gradient,
        iterations=iterations,
        # Penalised log posterior (up to a constant) at the MAP: larger is better.
        objective=float(-value.sum()),
    )
    return model


def effects(model):
    """One row per fitted batter: field, entity_id, n, hits, delta (MAP logit increment), sd
    (1 / sqrt(penalised curvature), exact diagonal for one field) and prior_sd."""
    m = len(model["entity_id"])
    return pd.DataFrame(
        dict(
            field=pd.Series([model["field"]] * m, dtype=object),
            entity_id=np.asarray(model["entity_id"], np.int64),
            n=np.asarray(model["n"], np.int64),
            hits=np.asarray(model["hits"], np.int64),
            delta=np.asarray(model["delta"], np.float64),
            sd=np.asarray(model["sd"], np.float64),
            prior_sd=np.full(m, model["prior_sd"], np.float64),
        ),
        columns=COLUMNS,
    )


def increments(model, ids):
    """Logit increments for an array of batter IDs (any shape). Missing or unseen IDs get 0."""
    a = ids if isinstance(ids, np.ndarray) else np.asarray(ids, dtype=object)
    flat, missing = _ids(a.ravel(), FIELD)
    entity = np.asarray(model["entity_id"], np.int64)
    delta = np.zeros(len(flat))
    if len(entity):
        pos = np.searchsorted(entity, flat)
        pos = np.minimum(pos, len(entity) - 1)
        hit = ~missing & (entity[pos] == flat)
        delta[hit] = np.asarray(model["delta"], np.float64)[pos[hit]]
    return delta.reshape(a.shape)


def shift(baseline, delta):
    """expit(logit(baseline) + delta), returning the baseline exactly where delta == 0 or the
    baseline is 0 or 1. Arrays broadcast; the result is float64."""
    p = np.asarray(baseline, np.float64)
    d = np.asarray(delta, np.float64)
    if not (np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()):
        raise ValueError("baseline must be finite probabilities in [0, 1]")
    if not np.isfinite(d).all():
        raise ValueError("delta must be finite")
    p, d = np.broadcast_arrays(p, d)
    active = (d != 0) & (p > 0) & (p < 1)
    out = p.copy()
    out[active] = expit(logit(p[active]) + d[active])
    return out


def predict(model, query, baseline, enabled=False):
    """Conditional scoring success probabilities for unlabeled query rows (float64 vector).

    ``baseline`` is the parent model's conditional success forecast for each query row, in [0, 1].
    When ``enabled`` is False the baseline is returned unchanged (``model`` may be None). When
    enabled, ``query[FIELD]`` must hold the announced or simulated batter (positive integer or
    missing); missing and unseen batters, zero effects and boundary baselines return the exact
    baseline. Optional context columns restrict the shift to the fitted scope: when ``origin``,
    ``mask``, ``period``, ``inning`` or ``s`` is supplied, rows with origin != 3, mask != 4, period
    outside the regulation periods 0-1, inning outside 0-3, s not in {4, 12, 20}, or a missing
    value in a supplied context column return the exact baseline. An ``s`` that contradicts a
    supplied ``mask`` or ``outs`` raises ValueError. A batter-only query treats every row as a lone-third regulation attempt. Labels or other columns in ``query`` are ignored. Neither input is modified,
    reordered or expanded.
    """
    if not isinstance(query, pd.DataFrame):
        raise TypeError("query must be a DataFrame")
    p = _probabilities(baseline, len(query), "baseline", False)
    if not enabled:
        return p.copy()
    if model is None:
        raise ValueError("enabled prediction needs a fitted model")
    if FIELD not in query.columns:
        raise ValueError(f"query is missing column {FIELD!r}")
    delta = increments(model, query[FIELD].to_numpy())
    return shift(p, np.where(_eligible(query), delta, 0.0))


def _eligible(query):
    """Rows inside the fitted scope, judged only from the context columns that are supplied:
    origin == 3, mask == 4, regulation period 0-1, inning 0-3 and s in {4, 12, 20}. A missing
    context value is ineligible; malformed values raise ValueError, as does an ``s`` that
    contradicts a supplied ``mask`` (s % 8) or ``outs`` (s // 8) on the same row. With none of
    the columns every row is eligible."""
    keep = np.ones(len(query), bool)
    seen = {}
    for name, value, low, high in CONTEXT:
        if name in query.columns:
            v, missing = _integers(query[name], name, allow_missing=True, low=low, high=high)
            seen[name] = (v, missing)
            keep &= ~missing & np.isin(v, value)
    if "s" in seen:
        s, s_missing = seen["s"]
        partners = [("mask", s % 8)]
        if "outs" in query.columns:
            seen["outs"] = _integers(query["outs"], "outs", allow_missing=True, low=0, high=2)
            partners.append(("outs", s // 8))
        for name, implied in partners:
            if name in seen:
                v, missing = seen[name]
                if (~s_missing & ~missing & (v != implied)).any():
                    raise ValueError(f"s contradicts {name} (s = 8 * outs + mask)")
    return keep


def lineup(model, line, keys, slots=SLOTS):
    """Gather logit increments in [game, side, slot] order.

    ``line`` is a lineup table indexed by (game_id, team) whose slot columns (default "1".."12";
    joker positions 10-12 included) hold player IDs. ``keys`` lists (game_id, team) pairs, game
    major with the two sides consecutive, as in ``hitter.prepare``. Column labels are positions and
    are never read as IDs. Returns float64 of shape (len(keys) // 2, 2, len(slots)).
    """
    if len(keys) % 2:
        raise ValueError("keys must list two sides per game")
    absent = [s for s in slots if s not in line.columns]
    if absent:
        raise ValueError(f"lineup table is missing slot columns {absent}")
    if line.index.has_duplicates:
        raise ValueError("lineup table has duplicate (game_id, team) keys")
    keys = list(keys)
    index = line.index.get_indexer(pd.MultiIndex.from_tuples(keys)) if keys else np.zeros(0, int)
    index = np.asarray(index, int)
    if (index < 0).any():
        raise ValueError("lineup table has no row for some (game_id, team) keys")
    ids = np.empty((len(index), len(slots)), dtype=object)
    for j, s in enumerate(slots):
        column = line[s]
        values, missing = _ids(column, f"slot {s}")
        col = np.where(missing, None, values).astype(object)
        ids[:, j] = col[index] if len(index) else col[:0]
    return increments(model, ids).reshape(-1, 2, len(slots))
