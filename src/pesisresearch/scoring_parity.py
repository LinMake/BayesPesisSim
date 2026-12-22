"""Isolate odd versus even prior-run effects on scoring-attempt decisions.

An even-numbered run in a half resets the batting order allowance
(``conditional.after_pair``). With an odd number of runs already scored, one
more run completes a pair and buys a two-run extension. This module estimates
whether that possible extension shifts attempt timing, holding the supplied
chronological attempt forecast (``baseline_p``) fixed. It only learns a single
log-odds contrast per band of eligible batters remaining (``left`` 1, 2, 3,
4+) and never refits an intercept, conditional success, player strengths,
pair resets or slot consumption.

Contract (new adapter, see docs/work-orders/02-scoring-parity.md):

* A = (game_id, period, inning, turn, appearance), D = A + origin.
* ``prior`` counts runs in the half strictly before the appearance.
* ``left`` counts eligible batters including the current one, 1-12.
* ``x = +0.5`` for odd prior, ``-0.5`` for even prior.
* Training population: lone runner on third (origin 3, mask 4) in regulation
  (period 0-1, inning 0-3). Other rows are excluded explicitly and counted.

All functions are deterministic, do no import-time work and never mutate or
reorder their inputs.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import expit, logit

HALF = ["game_id", "period", "inning", "turn"]
A = HALF + ["appearance"]
D = A + ["origin"]
FIT_COLUMNS = D + ["year", "prior", "left", "attempt_y", "baseline_p"]
BANDS = ("1", "2", "3", "4+")
PRIOR_SD = 0.5
TOLERANCE = 1e-10
MAX_ITER = 50
REGULATION_PERIODS = (0, 1)
REGULATION_INNINGS = (0, 1, 2, 3)


@dataclass(frozen=True)
class ParityModel:
    """Fitted parity offsets.

    beta: log-odds contrast per band of ``left`` (1, 2, 3, 4+). Zero where a
        band is empty, lacks either parity, or has only one outcome.
    support: one row per band with parity counts, attempts, beta, status
        (``fitted``, ``empty``, ``one_parity`` or ``one_outcome``),
        convergence, iterations, curvature (negative log-posterior Hessian)
        and posterior standard deviation.
    counts: sample and exclusion counts (see ``fit``).
    """
    cutoff_year: int
    beta: np.ndarray
    support: pd.DataFrame
    counts: dict = field(default_factory=dict)


def _require(frame, columns):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("expected a pandas DataFrame")
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")


def _integers(values, name, low=None, high=None, allow_missing=False):
    """Return int64 values and a missing mask. Reject non-integer encodings."""
    s = pd.Series(values) if not isinstance(values, pd.Series) else values
    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        raise ValueError(f"{name} must be numeric integers, got dtype {s.dtype}")
    v = s.to_numpy(dtype=float, na_value=np.nan)
    missing = np.isnan(v)
    if missing.any() and not allow_missing:
        raise ValueError(f"{name} has missing values")
    ok = ~missing
    if not np.isfinite(v[ok]).all() or (v[ok] != np.round(v[ok])).any():
        raise ValueError(f"{name} must be finite integers")
    if pd.api.types.is_integer_dtype(s) and not missing.any():
        out = s.to_numpy(dtype=np.int64)
    else:
        out = np.where(ok, v, 0).astype(np.int64)
    if low is not None and (out[ok] < low).any():
        raise ValueError(f"{name} must be >= {low}")
    if high is not None and (out[ok] > high).any():
        raise ValueError(f"{name} must be <= {high}")
    return out, missing


def _keys(frame, columns):
    """Integer key matrix. Appearance starts at 1. Other IDs are >= 0."""
    return np.column_stack([
        _integers(frame[c], c, low=1 if c in ("appearance", "origin") else 0)[0]
        for c in columns])


def _cutoff(cutoff_year):
    """Return an integer cutoff. Reject bools, fractions and non-finite values."""
    if isinstance(cutoff_year, (bool, np.bool_)):
        raise ValueError("cutoff_year must be an integer year")
    if isinstance(cutoff_year, (int, np.integer)):
        return int(cutoff_year)
    if isinstance(cutoff_year, (float, np.floating)) and np.isfinite(cutoff_year) \
            and float(cutoff_year).is_integer():
        return int(cutoff_year)
    raise ValueError(f"cutoff_year must be an integer year, got {cutoff_year!r}")


def _population(frame, required=True):
    """Classify rows against the lone-runner-on-third regulation population.

    Returns (keep, reasons) where ``reasons`` maps each exclusion reason to a
    boolean mask; every excluded row is assigned to its first failing reason
    in the order origin, state, period, inning. Raises ValueError on
    malformed or contradictory supplied context columns.

    With ``required`` (training) origin, period and inning must be present
    and complete. Without it (prediction) every context column is optional
    and an absent column or missing value means unknown, which never
    excludes a row.
    """
    n = len(frame)

    def known(column, low, high, optional=True):
        if column not in frame.columns:
            return np.zeros(n, np.int64), np.ones(n, bool)
        return _integers(frame[column], column, low=low, high=high, allow_missing=optional)

    origin, no_origin = known("origin", 1, 3, not required)
    period, no_period = known("period", 0, None, not required)
    inning, no_inning = known("inning", 0, None, not required)
    mask, no_mask = known("mask", 0, 7)
    outs, no_outs = known("outs", 0, 2)
    s, no_s = known("s", 0, 23)
    if ((s % 8 != mask) & ~no_s & ~no_mask).any():
        raise ValueError("supplied s contradicts mask (s = 8*outs + mask)")
    if ((s // 8 != outs) & ~no_s & ~no_outs).any():
        raise ValueError("supplied s contradicts outs (s = 8*outs + mask)")
    mask = np.where(no_mask, s % 8, mask)
    no_mask = no_mask & no_s
    if (((mask >> (np.maximum(origin, 1) - 1)) & 1 == 0) & ~no_mask & ~no_origin).any():
        raise ValueError("supplied mask has no runner on the origin base")
    bad_origin = ~no_origin & (origin != 3)
    bad_state = ~bad_origin & ~no_mask & (mask != 4)
    bad_period = ~bad_origin & ~bad_state & ~no_period & ~np.isin(period, REGULATION_PERIODS)
    bad_inning = (~bad_origin & ~bad_state & ~bad_period & ~no_inning
                  & ~np.isin(inning, REGULATION_INNINGS))
    keep = ~(bad_origin | bad_state | bad_period | bad_inning)
    return keep, dict(origin=bad_origin, state=bad_state, period=bad_period, inning=bad_inning)


def _duplicated(keys):
    return pd.DataFrame(keys).duplicated().to_numpy()


def parity(prior):
    """Return x = +0.5 for odd prior runs and -0.5 for even prior runs."""
    prior = np.asarray(prior, dtype=np.int64)
    return np.where(prior % 2 == 1, 0.5, -0.5)


def band(left):
    """Map eligible batters 1-12 to band index 0, 1, 2, 3 (4+)."""
    return np.minimum(np.asarray(left, dtype=np.int64), 4) - 1


def prior_runs(appearances):
    """Runs scored in the half strictly before each appearance.

    ``appearances`` has one row per appearance with the A key columns and a
    nonnegative integer ``runs``. Do this before filtering to third-base
    situations, and never on a table that repeats a turn per origin.

    Returns an int64 vector aligned with the input rows in their original
    order. Raises ValueError on duplicate A, missing or non-integer values,
    negative runs, or appearance numbers that are not contiguous from 1
    within a half.
    """
    _require(appearances, A + ["runs"])
    n = len(appearances)
    keys = _keys(appearances, A)
    runs = _integers(appearances["runs"], "runs", low=0)[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if _duplicated(keys).any():
        raise ValueError("duplicate appearance keys A; pass one row per appearance")
    order = np.lexsort(keys.T[::-1])
    k, r = keys[order], runs[order]
    start = np.ones(n, dtype=bool)
    start[1:] = (k[1:, :4] != k[:-1, :4]).any(axis=1)
    half = np.cumsum(start) - 1
    first = np.flatnonzero(start)
    position = np.arange(n) - first[half] + 1
    if (k[:, 4] != position).any():
        bad = k[np.flatnonzero(k[:, 4] != position)[0], :4]
        raise ValueError(f"appearances not contiguous from 1 in half {tuple(bad)}")
    before = np.cumsum(r) - r
    result = np.empty(n, dtype=np.int64)
    result[order] = before - before[first][half]
    return result


def _penalized(x, y, offset, prior_sd=PRIOR_SD):
    """Newton ascent for one coefficient with a fixed offset and Normal prior."""
    precision = 1.0 / prior_sd**2

    def objective(b):
        eta = offset + x * b
        return -(np.logaddexp(0, -eta)[y == 1].sum()
                 + np.logaddexp(0, eta)[y == 0].sum()) - 0.5 * precision * b * b

    b, value = 0.0, objective(0.0)
    converged = False
    iterations = 0
    for iterations in range(1, MAX_ITER + 1):
        p = expit(offset + x * b)
        grad = np.dot(x, y - p) - precision * b
        curvature = np.dot(x * x, p * (1 - p)) + precision
        if abs(grad) < TOLERANCE:
            converged = True
            break
        step = grad / curvature
        for _ in range(60):
            candidate = objective(b + step)
            if candidate >= value:
                break
            step *= 0.5
        b, value = b + step, candidate
        if abs(step) < TOLERANCE:
            converged = True
            break
    p = expit(offset + x * b)
    curvature = float(np.dot(x * x, p * (1 - p)) + precision)
    return float(b), converged, iterations, curvature


def fit(history, cutoff_year):
    """Fit one odd/even log-odds contrast per band of eligible batters.

    ``history`` columns: D (game_id, period, inning, turn, appearance,
    origin), year, prior, left, attempt_y and baseline_p. Optional state
    columns ``mask`` (0-7, bit 1 << (base - 1)), ``outs`` (0-2) and ``s``
    (8*outs + mask) are checked for consistency where supplied; missing
    values mean unknown for that row.
    ``baseline_p`` is the supplied chronological parent attempt forecast; it
    is used as a fixed offset logit(baseline_p) and is never refitted here.
    ``attempt_y`` must be the actual binary decision (exclude unresolved rows
    upstream). ``cutoff_year`` must be an integer (2025 or 2025.0); fractional
    values raise ValueError instead of being truncated.

    Rows with year >= cutoff_year are dropped before any validation of their
    values or any counting, so future rows cannot change the estimate.
    Past rows are then validated (duplicate D, origin 1-3, contradictory
    state columns raise ValueError) and restricted to the assigned
    population: origin 3, mask 4 when a mask or s is supplied, period 0-1
    and inning 0-3. Out-of-population rows are excluded, never fitted, and
    counted in ``counts`` under ``excluded_origin``, ``excluded_state``,
    ``excluded_period`` and ``excluded_inning`` (first failing reason).

    For each band, maximize the Bernoulli log likelihood of
    logit(p) = logit(baseline_p) + x * beta, x = +0.5 odd / -0.5 even, plus a
    Normal(0, 0.5^2) log prior on beta. A band falls back to beta = 0 when it
    is empty, lacks either parity (``one_parity``) or has only attempts or
    only non-attempts (``one_outcome``): without an intercept the contrast
    is not identified there. Returns a ParityModel.
    """
    _require(history, FIT_COLUMNS)
    cutoff_year = _cutoff(cutoff_year)
    year = _integers(history["year"], "year")[0]
    past = history[year < cutoff_year]
    keys = _keys(past, D)
    if len(past) and _duplicated(keys).any():
        raise ValueError("duplicate training keys D")
    keep, reasons = _population(past)
    train = past[keep]
    prior = _integers(train["prior"], "prior", low=0)[0]
    left = _integers(train["left"], "left", low=1, high=12)[0]
    y = _integers(train["attempt_y"], "attempt_y", low=0, high=1)[0]
    column = train["baseline_p"]
    if pd.api.types.is_bool_dtype(column) or not pd.api.types.is_numeric_dtype(column):
        raise ValueError("baseline_p must be numeric probabilities")
    p = train["baseline_p"].to_numpy(dtype=float, na_value=np.nan)
    if not (np.isfinite(p) & (p > 0) & (p < 1)).all():
        raise ValueError("training baseline_p must be finite and strictly inside (0, 1)")

    x, offset, b = parity(prior), logit(p), band(left)
    beta = np.zeros(len(BANDS))
    rows = []
    for j, name in enumerate(BANDS):
        m = b == j
        odd, even = m & (x > 0), m & (x < 0)
        row = dict(band=name, n=int(m.sum()), n_odd=int(odd.sum()), n_even=int(even.sum()),
                   attempts_odd=int(y[odd].sum()), attempts_even=int(y[even].sum()),
                   expected_odd=float(p[odd].sum()), expected_even=float(p[even].sum()))
        attempts = row["attempts_odd"] + row["attempts_even"]
        if row["n_odd"] and row["n_even"] and 0 < attempts < row["n"]:
            beta[j], converged, iterations, curvature = _penalized(x[m], y[m], offset[m])
            status = "fitted"
        else:
            converged, iterations, curvature = True, 0, 1.0 / PRIOR_SD**2
            status = ("empty" if not row["n"] else
                      "one_parity" if not (row["n_odd"] and row["n_even"]) else "one_outcome")
        row.update(beta=float(beta[j]), status=status, converged=bool(converged),
                   iterations=int(iterations), curvature=curvature,
                   sd=float(curvature ** -0.5))
        rows.append(row)
    counts = dict(rows=len(history), trained=len(train),
                  excluded_future=int(len(history) - len(past)),
                  **{f"excluded_{k}": int(v.sum()) for k, v in reasons.items()},
                  fitted_bands=int(sum(r["status"] == "fitted" for r in rows)))
    beta.setflags(write=False)
    return ParityModel(cutoff_year, beta, pd.DataFrame(rows), counts)


def predict(model, query, baseline, enabled=False):
    """Apply parity offsets to injected attempt forecasts.

    ``query`` needs ``prior`` (supplied simulated runs before the appearance)
    and ``left``; it is never reordered or mutated, and its index is ignored.
    Optional context columns ``origin``, ``mask``, ``outs``, ``s``, ``period``
    and ``inning`` are honored when present: a row whose known context is
    outside the fitted population (origin != 3, mask != 4, period outside
    0-1, inning outside 0-3) keeps its baseline exactly. Absent columns or
    missing values mean unknown and do not block the offset, so the minimal
    prior/left interface still works; the caller then owns eligibility.
    Malformed or contradictory supplied context raises ValueError.
    ``baseline`` is the attempt probability per query row. When ``enabled``
    is False the baseline is returned unchanged as float64 without reading
    the query. When enabled, return expit(logit(baseline) + x * beta[band]).
    Baseline values of exactly 0 or 1, rows with missing prior or left,
    out-of-population rows and bands with beta == 0 keep the baseline value
    exactly. Each row depends only on its own values. Pair resets and slot
    consumption are not touched.
    """
    p = np.asarray(baseline, dtype=np.float64).copy()
    if p.ndim != 1 or len(p) != len(query):
        raise ValueError("baseline must be a vector with one value per query row")
    if not enabled:
        return p
    _require(query, ["prior", "left"])
    if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
        raise ValueError("baseline must be finite probabilities in [0, 1]")
    prior, gone_prior = _integers(query["prior"], "prior", low=0, allow_missing=True)
    left, gone_left = _integers(query["left"], "left", low=1, high=12, allow_missing=True)
    usable = ~(gone_prior | gone_left) & _population(query, required=False)[0]
    shift = np.where(usable, parity(prior) * np.asarray(model.beta)[band(np.where(usable, left, 1))], 0.0)
    change = (shift != 0) & (p > 0) & (p < 1)
    p[change] = expit(logit(p[change]) + shift[change])
    return p
