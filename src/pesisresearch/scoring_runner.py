"""Hierarchical runner effects on scoring from third. Offline estimate, off by default.

Work order 05. Among confirmed scoring attempts that start with a lone runner on third
(origin=3, mask=4), estimate one incremental logit effect for the runner who occupied third at
the start of the appearance. The parent probability `baseline_p` is injected: it already
accounts for context and any enabled batter contribution, is chronological (fit on earlier
data only) and stays fixed. The runner effect enters once on the logit scale,

    p = expit(logit(baseline_p) + delta[runner]),

with no new global intercept and no centring. Absolute player probabilities are never added
to the existing HB3 rate.

Estimation is hierarchical MAP with approximate uncertainty, not posterior sampling. Runner
intercepts are independent zero-mean Gaussians with one fixed prior SD (PRIOR_SD = .35 logit,
joint_advance.SCALES["runner"]). The objective is

    -sum_i [y_i * eta_i - logaddexp(0, eta_i)] + sum_j delta_j^2 / (2 * prior_sd^2),
    eta_i = logit(baseline_p_i) + delta[runner_i].

With a single field each row touches one level, so the objective separates by runner and the
penalized curvature is exactly diagonal. Each level is solved by a vectorized, safeguarded
Newton iteration until every gradient is below GTOL. `sd` is 1/sqrt(penalized curvature) at
the MAP, a Laplace approximation. Effects are associations among classified attempts,
including tactics and selection into attempts, not causal running speed.

Shared estimation interface of work orders 04-06: fit, effects and predict. owner_offsets maps
the 12 simulated owner indices of each lineup to their effects for the engine; owner index 12
(unknown) is always zero. See the work order docs/work-orders/05-scoring-runner.md for a
runnable example and the local integration hook.
"""
import numpy as np
import pandas as pd
from scipy.special import expit

FIELD = "runner"
PRIOR_SD = 0.35
ORIGIN = 3
MASK = 4
# Regulation scope of the shared contract: period 0-1, inning 0-3, appearance from 1.
PERIODS = (0, 1)
INNINGS = (0, 3)
A = ["game_id", "period", "inning", "turn", "appearance"]
D = A + ["origin"]
REQUIRED = D + ["year", "attempt_y", "success_y", "baseline_p", FIELD]
# Optional audit columns. `mask` restricts to the lone-runner state. `runner_check` is a second
# source of the starting runner identity (e.g. the replay snapshot); a disagreement excludes
# the row. `batter` is only used to reject a runner ID equal to the batter's.
OPTIONAL = ["mask", "runner_check", "batter"]
# Exclusion checks among training rows, in sequential order. "kept" rows pass all of them.
REASONS = ["not_regulation", "not_third_alone", "hold", "unknown_attempt", "unknown_success"]
REASONS += ["missing_runner", "runner_mismatch"]
EFFECTS = ["field", "entity_id", "n", "hits", "delta", "sd", "prior_sd"]
GTOL = 1e-10
MAXITER = 100
# Largest integer below which float64 represents every integer exactly.
EXACT = 2**53


def ids(values, name="id"):
    """Parse entity IDs into (int64 array, missing mask) without float32 round trips.

    Accepts integer dtypes, float64 and pandas nullable Float64 (NaN / pd.NA = missing, values
    must be whole and below 2**53), pandas nullable integers and object arrays of ints / whole floats / None / NaN / pd.NA.
    IDs must be positive. Raises ValueError for booleans, strings, fractions, non-positive
    values, values beyond int64 and floats narrower than float64, which cannot hold large IDs.
    """
    s = pd.Series(values, copy=True) if not isinstance(values, pd.Series) else values
    if pd.api.types.is_bool_dtype(s.dtype):
        raise ValueError(f"Malformed {name}: booleans are not IDs")
    if pd.api.types.is_extension_array_dtype(s.dtype) and pd.api.types.is_integer_dtype(s.dtype):
        missing = s.isna().to_numpy()
        out = s.fillna(1).to_numpy(np.int64)
    elif pd.api.types.is_integer_dtype(s.dtype):
        raw = s.to_numpy()
        if raw.dtype == np.uint64 and (raw > np.iinfo(np.int64).max).any():
            raise ValueError(f"Malformed {name}: beyond int64")
        out, missing = raw.astype(np.int64), np.zeros(len(raw), bool)
    elif pd.api.types.is_float_dtype(s.dtype):
        # numpy float64 or pandas nullable Float64; pd.NA becomes NaN explicitly.
        width = getattr(s.dtype, "numpy_dtype", s.dtype).itemsize
        if width < 8:
            raise ValueError(f"Malformed {name}: {s.dtype} cannot hold large IDs exactly")
        out, missing = _whole(s.to_numpy(np.float64, na_value=np.nan), name)
    elif s.dtype == object:
        out, missing = np.ones(len(s), np.int64), np.zeros(len(s), bool)
        for i, v in enumerate(s.to_numpy()):
            if v is None or v is pd.NA or (isinstance(v, (float, np.floating)) and np.isnan(v)):
                missing[i] = True
            elif isinstance(v, (bool, np.bool_)):
                raise ValueError(f"Malformed {name}: booleans are not IDs")
            elif isinstance(v, (int, np.integer)):
                if not np.iinfo(np.int64).min <= int(v) <= np.iinfo(np.int64).max:
                    raise ValueError(f"Malformed {name}: beyond int64")
                out[i] = int(v)
            elif isinstance(v, (float, np.floating)):
                if np.asarray(v).dtype.itemsize < 8:
                    raise ValueError(f"Malformed {name}: {type(v).__name__} is too narrow")
                out[i:i + 1], _ = _whole(np.array([v], np.float64), name)
            else:
                raise ValueError(f"Malformed {name}: {v!r}")
    else:
        raise ValueError(f"Malformed {name}: dtype {s.dtype}")
    if (out[~missing] <= 0).any():
        raise ValueError(f"Malformed {name}: IDs must be positive")
    out = out.copy()
    out[missing] = 0
    return out, missing


def _whole(x, name):
    missing = np.isnan(x)
    v = x[~missing]
    if not np.isfinite(v).all() or (v != np.floor(v)).any() or (np.abs(v) >= EXACT).any():
        raise ValueError(f"Malformed {name}: not a whole number below 2**53")
    out = np.zeros(len(x), np.int64)
    out[~missing] = v.astype(np.int64)
    return out, missing


def _num(values):
    """Float64 array with NaN for missing or non-numeric values."""
    x = pd.to_numeric(pd.Series(values), errors="coerce")
    return x.to_numpy(np.float64, na_value=np.nan)


def _binary(values, name):
    """Float64 array of 0, 1 or NaN. Anything else raises."""
    x = _num(values)
    raw = pd.Series(values)
    if (np.isnan(x) & raw.notna().to_numpy()).any() or not np.isin(x[~np.isnan(x)], [0, 1]).all():
        raise ValueError(f"Inconsistent encoding: {name} must be 0, 1 or missing")
    return x


def _whole_keys(t):
    """Validate training period, inning (whole, >= 0) and appearance (whole, >= 1)."""
    for c, low in [("period", 0), ("inning", 0), ("appearance", 1)]:
        x = _num(t[c])
        if np.isnan(x).any() or (x != np.floor(x)).any() or (x < low).any():
            raise ValueError(f"Malformed {c}: whole numbers >= {low} required")


def regulation(frame):
    """Boolean array: rows inside regulation (period 0-1, inning 0-3, appearance >= 1).

    Columns absent from the frame do not restrict. Missing or non-numeric values are outside.
    """
    out = np.ones(len(frame), bool)
    for c, (low, high) in [("period", PERIODS), ("inning", INNINGS), ("appearance", (1, np.inf))]:
        if c in frame:
            x = _num(frame[c])
            out &= (x >= low) & (x <= high) & (x == np.floor(x))
    return out


def _prior(prior_sd):
    s = float(prior_sd)
    if not np.isfinite(s) or s <= 0:
        raise ValueError(f"prior_sd must be finite and positive, got {prior_sd!r}")
    return s


def logit(p):
    """Float64 logit. Use only on strictly interior probabilities."""
    p = np.asarray(p, np.float64)
    return np.log(p) - np.log1p(-p)


def objective(delta, offset, y, index, prior_sd):
    """Penalized negative log likelihood and its gradient (independent check of the fit).

    delta: (levels,) logit increments, offset: (rows,) logit(baseline_p), y: (rows,) 0/1,
    index: (rows,) level of each row. Returns (value, gradient) in float64.
    """
    delta = np.asarray(delta, np.float64)
    eta = offset + delta[index]
    value = float((np.logaddexp(0.0, eta) - y * eta).sum() + (delta**2).sum() / (2 * prior_sd**2))
    grad = np.bincount(index, weights=expit(eta) - y, minlength=len(delta)) + delta / prior_sd**2
    return value, grad


def _solve(offset, y, index, m, prior_sd, maxiter=MAXITER):
    """Vectorized per-level Newton with step halving on the separable objective."""
    delta = np.zeros(m)
    level = lambda d: np.bincount(
        index, weights=np.logaddexp(0.0, offset + d[index]) - y * (offset + d[index]), minlength=m
    ) + d**2 / (2 * prior_sd**2)
    iterations = 0
    while iterations < maxiter:
        p = expit(offset + delta[index])
        grad = np.bincount(index, weights=p - y, minlength=m) + delta / prior_sd**2
        if np.abs(grad).max(initial=0.0) <= GTOL:
            break
        iterations += 1
        hess = np.bincount(index, weights=p * (1 - p), minlength=m) + prior_sd**-2
        step = grad / hess
        current = level(delta)
        t = np.ones(m)
        for _ in range(60):
            trial = delta - t * step
            worse = level(trial) > current + 1e-12 * np.abs(current)
            if not worse.any():
                break
            t[worse] *= 0.5
        delta = delta - t * step
    p = expit(offset + delta[index])
    grad = np.bincount(index, weights=p - y, minlength=m) + delta / prior_sd**2
    hess = np.bincount(index, weights=p * (1 - p), minlength=m) + prior_sd**-2
    return delta, grad, hess, iterations


def screen(history, cutoff_year):
    """Training rows (year < cutoff_year) with their first failing check, before any fit.

    Returns (training frame with a fresh positional index, reason array, runner IDs). Raises
    ValueError for missing columns, malformed years, IDs or labels, duplicate training D and
    success labels on non-attempts, and non-whole or negative period / inning or a non-positive
    appearance. Rows outside regulation (period > 1 or inning > 3) are excluded as
    not_regulation. Later seasons are dropped before any other check.
    """
    missing = [c for c in REQUIRED if c not in history.columns]
    if missing:
        raise ValueError(f"Missing history columns {missing}")
    year = _num(history["year"])
    if np.isnan(year).any() or (year != np.floor(year)).any():
        raise ValueError("Malformed year")
    t = history.loc[year < int(cutoff_year)].reset_index(drop=True)
    if t[D].isna().any().any():
        raise ValueError("Missing appearance keys")
    if t.duplicated(D).any():
        raise ValueError("Duplicate training D")
    _whole_keys(t)
    attempt = _binary(t["attempt_y"], "attempt_y")
    success = _binary(t["success_y"], "success_y")
    if (~np.isnan(success) & (attempt != 1)).any():
        raise ValueError("Inconsistent encoding: success_y without a confirmed attempt")
    runner, absent = ids(t[FIELD], FIELD)
    origin = _num(t["origin"])
    state = origin == ORIGIN
    if "mask" in t:
        state &= _num(t["mask"]) == MASK
    mismatch = np.zeros(len(t), bool)
    for c in ["runner_check", "batter"]:
        if c in t:
            other, gone = ids(t[c], c)
            differ = other != runner if c == "runner_check" else other == runner
            mismatch |= ~gone & ~absent & differ
    checks = [
        ~regulation(t),
        ~state,
        attempt == 0,
        np.isnan(attempt),
        (attempt == 1) & np.isnan(success),
        absent,
        mismatch,
    ]
    reason = np.select(checks, REASONS, "kept")
    keep = reason == "kept"
    b = _num(t["baseline_p"])[keep]
    if not (np.isfinite(b) & (b > 0) & (b < 1)).all():
        raise ValueError("Training baseline_p must be strictly between 0 and 1")
    return t, reason, runner


def fit(history, cutoff_year, prior_sd=PRIOR_SD, strict=True):
    """MAP fit of runner intercepts on confirmed attempts strictly before cutoff_year.

    history needs the D keys, year, attempt_y (1 confirmed, 0 hold, NaN unknown), success_y
    (1/0 for attempts, NaN otherwise), baseline_p (injected parent probability, strictly
    interior on kept rows) and runner. Optional mask, runner_check and batter refine the
    exclusions (see screen). The input is not modified.

    Returns a dict: field, prior_sd, cutoff_year, ids (sorted int64), delta, sd, n, hits,
    exclusions (DataFrame reason, n over REASONS + kept), rows (training rows), kept,
    converged, gradient (max |gradient|), iterations, objective, status ("fit" or
    "no_history"). No kept attempt is a valid sparse fallback with no effects. Raises
    ValueError on invalid input, or when strict and the gradient misses GTOL.
    """
    prior_sd = _prior(prior_sd)
    t, reason, runner = screen(history, cutoff_year)
    keep = reason == "kept"
    counts = pd.Series(reason).value_counts()
    exclusions = pd.DataFrame(
        dict(reason=REASONS + ["kept"], n=[int(counts.get(r, 0)) for r in REASONS + ["kept"]])
    )
    levels = np.unique(runner[keep])
    index = np.searchsorted(levels, runner[keep])
    y = _num(t["success_y"])[keep]
    offset = logit(_num(t["baseline_p"])[keep])
    m = len(levels)
    delta, grad, hess, iterations = _solve(offset, y, index, m, prior_sd)
    gradient = float(np.abs(grad).max(initial=0.0))
    converged = bool(gradient <= 10 * GTOL)
    if strict and not converged:
        raise ValueError(f"MAP fit did not converge: gradient {gradient:.2e}")
    return dict(
        field=FIELD,
        prior_sd=prior_sd,
        cutoff_year=int(cutoff_year),
        ids=levels.astype(np.int64),
        delta=delta,
        sd=1 / np.sqrt(hess),
        n=np.bincount(index, minlength=m).astype(np.int64),
        hits=np.bincount(index, weights=y, minlength=m).astype(np.int64),
        exclusions=exclusions,
        rows=int(len(t)),
        kept=int(keep.sum()),
        converged=converged,
        gradient=gradient,
        iterations=int(iterations),
        objective=objective(delta, offset, y, index, prior_sd)[0],
        status="fit" if m else "no_history",
    )


def effects(model):
    """One row per fitted runner: field, entity_id, n, hits, delta (MAP logit increment), sd
    (1/sqrt of the penalized curvature, exact diagonal for this single field) and prior_sd."""
    return pd.DataFrame(
        dict(
            field=model["field"],
            entity_id=np.asarray(model["ids"], np.int64),
            n=model["n"],
            hits=model["hits"],
            delta=np.asarray(model["delta"], np.float64),
            sd=np.asarray(model["sd"], np.float64),
            prior_sd=float(model["prior_sd"]),
        ),
        columns=EFFECTS,
    )


def increments(model, entity_ids):
    """Logit increments for an ID array of any shape. Missing or unseen IDs give 0.0."""
    if isinstance(entity_ids, pd.Series):
        shape, flat = (len(entity_ids),), entity_ids
    else:
        flat = np.asarray(entity_ids)
        shape, flat = flat.shape, flat.ravel()
    v, missing = ids(flat, FIELD)
    levels = np.asarray(model["ids"], np.int64)
    out = np.zeros(len(v), np.float64)
    if len(levels):
        j = np.minimum(np.searchsorted(levels, v), len(levels) - 1)
        hit = ~missing & (levels[j] == v)
        out[hit] = np.asarray(model["delta"], np.float64)[j[hit]]
    return out.reshape(shape)


def predict(model, query, baseline, enabled=False):
    """Float64 success probabilities for unlabeled queries in their given order.

    baseline: parent probabilities, one per query row, within [0, 1]. Inactive (the default)
    returns the baseline exactly. When enabled, rows with a lone runner on third (origin 3,
    and mask 4 if a mask column is given) and a fitted runner get expit(logit(b) + delta).
    Zero effects, unknown, missing or unseen runners, other states, rows explicitly outside
    regulation (period / inning / appearance columns, when given, outside 0-1 / 0-3 / >= 1)
    and boundary baselines (0 or 1) keep the exact baseline. The query is never modified or reordered.
    """
    b = np.asarray(baseline)
    if b.ndim != 1 or len(b) != len(query):
        raise ValueError("baseline must be one probability per query row")
    out = b.astype(np.float64, copy=True)
    if np.isnan(out).any() or (out < 0).any() or (out > 1).any():
        raise ValueError("baseline must lie within [0, 1]")
    if not enabled:
        return out
    if FIELD not in query.columns:
        raise ValueError(f"Missing query column {FIELD}")
    delta = increments(model, query[FIELD])
    active = delta != 0
    if "origin" in query:
        active &= _num(query["origin"]) == ORIGIN
    if "mask" in query:
        active &= _num(query["mask"]) == MASK
    active &= regulation(query)
    active &= (out > 0) & (out < 1)
    out[active] = expit(logit(out[active]) + delta[active])
    return out


def owner_offsets(model, lineup_ids):
    """Engine lookup (games, 2, 13) of runner increments from lineups (games, 2, 12).

    lineup_ids[g, side, k] is the announced ID of simulated owner index k (batting slot k + 1,
    joker = 11). Owner index 12 means unknown and is always 0.0, as are missing and unseen
    IDs. Game and side order are preserved; the input is not modified. The adapter reads
    offsets[g, side, owners[2]] for the runner on third.
    """
    lineup = np.asarray(lineup_ids)
    if lineup.ndim != 3 or lineup.shape[1:] != (2, 12):
        raise ValueError(f"lineup_ids must have shape (games, 2, 12), got {lineup.shape}")
    out = np.zeros((*lineup.shape[:2], 13), np.float64)
    out[..., :12] = increments(model, lineup)
    return out
