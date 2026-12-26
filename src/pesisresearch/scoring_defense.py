"""Opposing pitcher and defending team effects on scoring from a lone runner on third.

Work order 06. Offline estimation layer, not wired into any simulator or production default.

Target: success_y (the starting runner scored) among confirmed scoring attempts (attempt_y = 1)
in regulation (period 0-1, inning 0-3) that start with a lone runner on third (origin = 3, and
mask = 4 when a mask column is given). Extra-period or extra-inning rows, holds (attempt_y = 0)
and unknown attempts or outcomes are dropped and counted; a success_y on a hold or on an unknown
attempt is a contradiction and raises. Every training
row carries baseline_p, an injected, strictly interior, chronological conditional success
probability from the parent model (which already includes any enabled offensive effects).

Model (hierarchical MAP, not posterior sampling). For mode "pitcher", "team" or "joint":

    logit P(success) = logit(baseline_p) + b_pitcher[pitcher] + b_opp[opp]

with only the mode's fields present, independent zero-mean Gaussian group intercepts with a
fixed shared prior SD per field (pitcher_sd, team_sd), no new global intercept and no
centring. The MAP maximises the summed Bernoulli log likelihood minus sum(b^2) / (2 SD^2),
solved by damped Newton steps on the sparse penalised Hessian; a fit whose largest absolute
gradient misses GTOL raises ValueError. `sd` is 1 / sqrt(diagonal of the penalised curvature at
the mode). In a single-field mode the curvature is diagonal, so this is the usual Laplace SD; in
joint mode it ignores the pitcher-team correlation and is labelled "diagonal_laplace".

Sign: positive delta raises the offense's scoring probability. For a run-prevention display of
a pitcher or defense use -delta.

Identifiability: the joint likelihood only sees b_pitcher + b_opp on each row. In a disconnected
one-pitcher/one-team component the two MAP increments split in the ratio
pitcher_sd^2 : team_sd^2. More generally the likelihood is invariant to adding a constant
to all pitchers and subtracting it from all teams in each connected component; the priors
anchor that shift. With pitchers nested within teams, only their combined effects are
identified by the likelihood. `partners` (unique partners per level)
and `single_partner` (levels with only one partner) flag this. The joint fit is one penalised
objective over both blocks; it is never stacked on a pitcher-only baseline. Effects are
associations with scoring among confirmed attempts, including selection into attempts.

The defending team `opp` is the team in the field for that appearance, never the batting team
and never a season-series number. If a `team` or `offense` (batting team) column is supplied,
rows where it equals `opp` are rejected as a home/away inversion.

Shared estimation interface of work orders 04-06: fit(history, cutoff_year, ...) -> model,
effects(model) -> DataFrame, predict(model, query, baseline, enabled=False) -> float64 vector.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.special import expit, logit

KEYS = ["game_id", "period", "inning", "turn", "appearance"]
D = KEYS + ["origin"]
MODES = dict(pitcher=("pitcher",), team=("opp",), joint=("pitcher", "opp"))
FIELDS = ("pitcher", "opp")
# Batting-team columns used only to reject a defensive ID that is really the offense.
OFFENSE = ("team", "offense")
LABELS = ["attempt_y", "success_y", "baseline_p", "year"]
GTOL = 1e-8
MAXITER = 100
INT64_MAX = np.iinfo(np.int64).max
EXACT = 2**53
# Regulation bounds of the shared contract; larger values are valid extra periods/innings.
REGULATION = dict(period=1, inning=3)
STAGES = ["rows", "post_cutoff", "past", "non_regulation", "not_lone_third", "hold", "unknown", "missing_id", "used"]
COLUMNS = ["mode", "field", "entity_id", "n", "hits", "delta", "sd", "prior_sd", "partners"]
COLUMNS += ["sd_method"]


def _ids(values, name):
    """Validate an ID column. Returns (int64 ids with 0 where missing, missing mask).

    IDs are positive integers or explicitly missing (None, NaN, pd.NA). Integer, nullable
    integer and object columns of Python/NumPy ints are exact. Float64 scalars in object
    columns follow the same rule as float64 columns. float64 is accepted only for
    integral values below 2**53; float32, booleans, strings and non-positive values raise.
    """
    s = pd.Series(values).reset_index(drop=True)
    missing = s.isna().to_numpy(bool)
    present = s[~missing]
    dtype = s.dtype
    if pd.api.types.is_bool_dtype(dtype):
        raise ValueError(f"{name}: boolean IDs")
    if pd.api.types.is_integer_dtype(dtype):
        if pd.api.types.is_unsigned_integer_dtype(dtype) and len(present):
            if int(present.max()) > INT64_MAX:
                raise ValueError(f"{name}: ID exceeds int64")
        vals = present.to_numpy(dtype=np.int64)
    elif pd.api.types.is_float_dtype(dtype):
        if dtype != np.float64 and str(dtype) != "Float64":
            raise ValueError(f"{name}: {dtype} IDs cannot be represented exactly")
        v = present.to_numpy(dtype=np.float64)
        if not (np.isfinite(v).all() and (v == np.floor(v)).all() and (np.abs(v) < EXACT).all()):
            raise ValueError(f"{name}: non-integral or inexact float IDs")
        vals = v.astype(np.int64)
    elif dtype == object:
        out = []
        for x in present:
            if isinstance(x, (float, np.float64)) and not isinstance(x, np.float32):
                # Appending malformed future rows can promote an otherwise valid float64
                # column to object. Retain the same exact-integer rule after the cutoff.
                if not np.isfinite(x) or x != np.floor(x) or abs(x) >= EXACT:
                    raise ValueError(f"{name}: non-integral or inexact float ID {x!r}")
            elif isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
                raise ValueError(f"{name}: malformed ID {x!r}")
            if int(x) <= 0 or int(x) > INT64_MAX:
                raise ValueError(f"{name}: ID must be positive and within int64")
            out.append(int(x))
        vals = np.array(out, dtype=np.int64)
    else:
        raise ValueError(f"{name}: unsupported ID dtype {dtype}")
    if (vals <= 0).any():
        raise ValueError(f"{name}: IDs must be positive")
    ids = np.zeros(len(s), np.int64)
    ids[~missing] = vals
    return ids, missing


def _binary(values, name):
    """0/1 label (bool or numeric) with NaN where explicitly missing; anything else raises."""
    s = pd.Series(values).reset_index(drop=True)
    missing = s.isna().to_numpy(bool)
    # Later rows can promote a nullable column to object before the cutoff.
    # Convert only the known past labels and reject lossy complex conversions.
    known = s[~missing]
    for value in known:
        if not isinstance(value, (bool, np.bool_, int, np.integer, float, np.floating)):
            raise ValueError(f"{name}: malformed labels")
        if value not in (0, 1):
            raise ValueError(f"{name}: labels must be 0, 1 or missing")
    v = np.full(len(s), np.nan)
    v[~missing] = known.to_numpy(dtype=np.float64)
    return v


def _integers(values, name):
    """Non-missing integer-valued column as int64 (years, origin, mask)."""
    # Validate exact integer values without converting large
    # integers to float or accepting numeric strings / mixed booleans.
    series = pd.Series(values).reset_index(drop=True)
    if series.isna().any():
        raise ValueError(f"{name}: missing values")
    out = []
    for value in series:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name}: boolean values")
        if isinstance(value, (float, np.float64)) and not isinstance(value, np.float32):
            if not np.isfinite(value) or value != np.floor(value) or abs(value) >= EXACT:
                raise ValueError(f"{name}: non-integer or inexact float values")
        elif not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name}: malformed integer values")
        integer = int(value)
        if not -INT64_MAX - 1 <= integer <= INT64_MAX:
            raise ValueError(f"{name}: integer exceeds int64")
        out.append(integer)
    # Reject low precision numeric columns before iteration converts their scalars.
    if pd.api.types.is_float_dtype(series.dtype) and str(series.dtype) not in ("float64", "Float64"):
        raise ValueError(f"{name}: inexact float dtype")
    return np.array(out, dtype=np.int64)


def _inversion(frame, opp, missing):
    """Raise if a batting-team column equals the defending team on any row."""
    for c in OFFENSE:
        if c in frame:
            team, absent = _ids(frame[c], c)
            if ((team == opp) & ~absent & ~missing).any():
                raise ValueError(f"opp equals the batting team column {c!r}: home/away inversion")


def _regulation(frame):
    """Regulation rows, gating independently on each supplied period/inning column.

    Negative values are malformed and raise; values above the regulation bound are valid extra
    periods or innings and are simply outside the population.
    """
    ok = np.ones(len(frame), bool)
    for c, top in REGULATION.items():
        if c in frame:
            v = _integers(frame[c], c)
            if (v < 0).any():
                raise ValueError(f"{c}: negative values")
            ok &= v <= top
    if "appearance" in frame:
        ok &= _integers(frame["appearance"], "appearance") >= 1
    return ok


def _lone_third(frame):
    """Lone-third starts, gating independently on each supplied origin/mask column."""
    ok = np.ones(len(frame), bool)
    if "origin" in frame:
        ok &= _integers(frame["origin"], "origin") == 3
    if "mask" in frame:
        ok &= _integers(frame["mask"], "mask") == 4
    return ok


def _objective(theta, x, y, offset, precision):
    """Penalised negative log likelihood and its gradient (summed, not averaged)."""
    eta = offset + x @ theta
    value = np.sum(np.logaddexp(0.0, eta) - y * eta) + 0.5 * np.sum(precision * theta * theta)
    return float(value), x.T @ (expit(eta) - y) + precision * theta


def _newton(x, y, offset, precision):
    """Damped Newton MAP. Returns (theta, penalised curvature diagonal, diagnostics)."""
    theta = np.zeros(x.shape[1])
    value, grad = _objective(theta, x, y, offset, precision)
    it = 0
    while np.abs(grad).max(initial=0.0) > GTOL:
        if it == MAXITER:
            raise ValueError(f"MAP fit did not converge in {MAXITER} Newton steps")
        p = expit(offset + x @ theta)
        hess = (x.T @ sparse.diags(p * (1 - p)) @ x + sparse.diags(precision)).tocsc()
        step = np.atleast_1d(spsolve(hess, grad))
        decrease, t = float(grad @ step), 1.0
        while True:
            new = theta - t * step
            new_value, new_grad = _objective(new, x, y, offset, precision)
            better = np.abs(new_grad).max() < np.abs(grad).max()
            if new_value <= value - 1e-4 * t * decrease or (t == 1.0 and better):
                break
            t /= 2
            if t < 1e-12:
                raise ValueError("MAP fit did not converge: line search failed")
        theta, value, grad = new, new_value, new_grad
        it += 1
    p = expit(offset + x @ theta)
    curvature = np.asarray((x.T @ sparse.diags(p * (1 - p)) @ x).diagonal()).ravel() + precision
    gradient = float(np.abs(grad).max(initial=0.0))
    if (not np.isfinite(theta).all() or not np.isfinite(curvature).all()
            or (curvature <= 0).any() or not np.isfinite(value)
            or not np.isfinite(gradient) or gradient > GTOL):
        raise ValueError("MAP fit did not converge to finite estimates")
    return theta, curvature, dict(iterations=it, gradient=gradient, objective=value)


def _check_scale(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite positive prior SD")
    value = float(value)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        precision = np.float64(value) ** -2
    if not np.isfinite(value) or value <= 0 or not np.isfinite(precision) or precision <= 0:
        raise ValueError(f"{name} must have finite positive prior SD and precision")
    return value


def fit(history, cutoff_year, mode="joint", pitcher_sd=0.20, team_sd=0.20):
    """Fit pitcher and/or defending-team (opp) logit increments on scoring success.

    history needs D (game_id, period, inning, turn, appearance, origin), year, attempt_y,
    success_y, baseline_p and the mode's ID fields (pitcher, opp); `mask`, `team` and `offense`
    are optional checks. Rows with year >= cutoff_year are dropped before any validation of
    labels, IDs, vocabulary or support, so future rows cannot change the fit. The remaining
    rows must have unique D keys, positive appearance numbers, non-negative period/inning and
    consistent labels (no success label on a hold or on an unknown attempt). Only regulation
    rows (period 0-1, inning 0-3) are used; levels, support and partners come from used rows only.

    Returns a model dict: mode, fields, prior_sd, levels/delta/sd/n/hits/partners per field
    (sorted int64 IDs), single_partner, exclusions (sequential counts, STAGES order), n,
    converged, iterations, gradient, objective, sd_method. Without usable history the model has
    no levels and predicts the baseline. Raises ValueError on malformed input or a fit that
    misses GTOL.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    if isinstance(cutoff_year, (bool, np.bool_)) or not isinstance(cutoff_year, (int, np.integer)):
        raise ValueError("cutoff_year must be an integer")
    scales = dict(pitcher=_check_scale(pitcher_sd, "pitcher_sd"), opp=_check_scale(team_sd, "team_sd"))
    fields = MODES[mode]
    missing_cols = [c for c in D + LABELS + list(fields) if c not in history]
    if missing_cols:
        raise ValueError(f"Missing history columns {missing_cols}")
    year = _integers(history["year"], "year")
    past = year < int(cutoff_year)
    h = history.iloc[np.flatnonzero(past)].reset_index(drop=True)
    counts = dict(rows=len(history), post_cutoff=int((~past).sum()), past=len(h))
    game_ids, missing = _ids(h["game_id"], "game_id")
    if missing.any():
        raise ValueError("Missing appearance key values")
    # Canonicalize all key components before checking uniqueness. Numeric strings
    # are malformed, and exact int/float representations denote the same event.
    keys = pd.DataFrame({"game_id": game_ids, **{
        c: _integers(h[c], c) for c in D if c != "game_id"
    }})
    if not keys["turn"].isin([0, 1]).all():
        raise ValueError("turn must be 0 or 1")
    if keys.duplicated(D).any():
        raise ValueError("Duplicate training appearance keys D")
    if (_integers(h["appearance"], "appearance") < 1).any():
        raise ValueError("appearance numbers must be positive")
    regulation = _regulation(h)
    attempt = _binary(h["attempt_y"], "attempt_y")
    success = _binary(h["success_y"], "success_y")
    if ((attempt == 0) & ~np.isnan(success)).any():
        raise ValueError("success_y set on a hold (attempt_y = 0)")
    if (np.isnan(attempt) & ~np.isnan(success)).any():
        raise ValueError("success_y set while attempt_y is unknown")
    ids = {c: _ids(h[c], c) for c in FIELDS if c in h}
    if "opp" in ids:
        _inversion(h, *ids["opp"])
    third = regulation & _lone_third(h)
    hold = third & (attempt == 0)
    unknown = third & ~hold & (np.isnan(attempt) | np.isnan(success))
    labelled = third & ~hold & ~unknown
    absent = np.zeros(len(h), bool)
    for c in fields:
        absent |= ids[c][1]
    use = labelled & ~absent
    counts.update(
        non_regulation=int((~regulation).sum()),
        not_lone_third=int((regulation & ~third).sum()),
        hold=int(hold.sum()),
        unknown=int(unknown.sum()),
        missing_id=int((labelled & absent).sum()),
        used=int(use.sum()),
    )
    rows = np.flatnonzero(use)
    try:
        base = h["baseline_p"].iloc[rows].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("baseline_p must be numeric") from error
    if not (np.isfinite(base).all() and ((base > 0) & (base < 1)).all()):
        raise ValueError("Training baseline_p must be strictly inside (0, 1)")
    y = success[rows]
    model = dict(
        mode=mode,
        fields=list(fields),
        prior_sd={c: scales[c] for c in fields},
        sd_method="diagonal_laplace" if mode == "joint" else "laplace",
        exclusions=counts,
        n=len(rows),
        cutoff_year=int(cutoff_year),
        levels={}, delta={}, sd={}, count={}, hits={}, partners={}, single_partner={},
    )
    blocks, cols, offset = [], [], 0
    for c in fields:
        v = ids[c][0][rows]
        levels, index = np.unique(v, return_inverse=True)
        model["levels"][c] = levels.astype(np.int64)
        blocks.append(np.full(len(levels), np.float64(scales[c]) ** -2.0))
        cols.append(offset + index)
        offset += len(levels)
    if not len(rows):
        for c in fields:
            model["delta"][c] = model["sd"][c] = np.zeros(0)
            for k in ["count", "hits", "partners"]:
                model[k][c] = np.zeros(0, np.int64)
            model["single_partner"][c] = 0
        model.update(converged=True, iterations=0, gradient=0.0, objective=0.0)
        return model
    precision = np.concatenate(blocks)
    r = np.tile(np.arange(len(rows)), len(fields))
    x = sparse.csr_matrix(
        (np.ones(len(r)), (r, np.concatenate(cols))), shape=(len(rows), offset)
    )
    theta, curvature, info = _newton(x, y, logit(base), precision)
    model.update(converged=True, **info)
    start = 0
    for c, col in zip(fields, cols):
        m = len(model["levels"][c])
        index = col - start
        model["delta"][c] = theta[start : start + m].copy()
        model["sd"][c] = 1.0 / np.sqrt(curvature[start : start + m])
        model["count"][c] = np.bincount(index, minlength=m).astype(np.int64)
        model["hits"][c] = np.bincount(index, weights=y, minlength=m).round().astype(np.int64)
        # Unique partners of the other field on used rows where that ID is known.
        other = "opp" if c == "pitcher" else "pitcher"
        partners = np.zeros(m, np.int64)
        if other in ids:
            known = ~ids[other][1][rows]
            pairs = pd.DataFrame(dict(level=index[known], other=ids[other][0][rows][known]))
            n_unique = pairs.drop_duplicates().groupby("level").size()
            partners[n_unique.index.to_numpy()] = n_unique.to_numpy()
        model["partners"][c] = partners
        model["single_partner"][c] = int((partners == 1).sum())
        start += m
    return model


def effects(model):
    """One row per fitted level: mode, field, entity_id, n, hits, delta (MAP logit increment,
    positive = more offense scoring), sd, prior_sd, partners, sd_method. Ordered by field then
    ascending entity_id."""
    frames = [
        pd.DataFrame(
            dict(
                mode=model["mode"],
                field=c,
                entity_id=model["levels"][c].astype(np.int64),
                n=model["count"][c],
                hits=model["hits"][c],
                delta=model["delta"][c],
                sd=model["sd"][c],
                prior_sd=model["prior_sd"][c],
                partners=model["partners"][c],
                sd_method=model["sd_method"],
            ),
            columns=COLUMNS,
        )
        for c in model["fields"]
    ]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    return out.astype(dict(entity_id=np.int64, n=np.int64, hits=np.int64, partners=np.int64))


def predict(model, query, baseline, enabled=False):
    """Scoring probabilities for unlabeled query rows (projected pitcher and opp IDs).

    baseline is the parent probability per query row. Context columns are optional and gated
    independently: a row whose supplied origin is not 3, mask not 4, period above 1 or inning
    above 3 or appearance below 1 keeps its exact baseline; absent context columns do not restrict (pitcher/opp-only
    queries are valid). Disabled, without a model, for zero total effect, for boundary
    baselines (0 or 1) and for ineligible rows the exact baseline value is returned as float64. Otherwise
    expit(logit(baseline) + sum of known deltas); unknown or missing IDs contribute zero.
    The query is never mutated or reordered. Malformed IDs or baselines raise ValueError.
    """
    base = np.array(baseline, dtype=np.float64, copy=True)
    if base.ndim != 1 or len(base) != len(query):
        raise ValueError("baseline must be a vector with one value per query row")
    if not enabled or model is None:
        return base
    if not (np.isfinite(base).all() and ((base >= 0) & (base <= 1)).all()):
        raise ValueError("baseline must be probabilities in [0, 1]")
    shift = np.zeros(len(base))
    for c in model["fields"]:
        if c not in query:
            raise ValueError(f"Query lacks the {c!r} column")
        ids, missing = _ids(query[c], c)
        if c == "opp":
            _inversion(query, ids, missing)
        levels = model["levels"][c]
        if not len(levels):
            continue
        pos = np.minimum(np.searchsorted(levels, ids), len(levels) - 1)
        found = ~missing & (levels[pos] == ids)
        shift[found] += model["delta"][c][pos[found]]
    active = (shift != 0) & (base > 0) & (base < 1) & _regulation(query) & _lone_third(query)
    base[active] = expit(logit(base[active]) + shift[active])
    return base
