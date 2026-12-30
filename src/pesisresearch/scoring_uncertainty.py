"""Opt-in propagation of player-effect uncertainty through paired match draws.

Inputs are per-player logit increments from MAP fits (for example `joint_advance.fit`, whose
`coef` and `sd` blocks give `delta` and a diagonal Laplace `sd`). This module draws one value
per player and posterior draw, gathers those values onto appearance rows, applies them to a
baseline probability and summarizes precomputed match outcomes. It never runs, edits or seeds
the simulator.

Approximation. Each (field, entity) increment is drawn independently from
Normal(delta, (scale * sd)^2). This is an independent diagonal Gaussian approximation around the
MAP estimate, not full Bayesian posterior sampling. It ignores posterior correlation between
players and between fields; in particular a pitcher who always throws for one defense is only
identified jointly with that defense (see joint_advance), so drawing both terms independently
and summing them overstates or understates the spread of their sum. Summing independently
sampled offensive (batter, runner) and defensive (pitcher, opp) terms is therefore approximate.
No pitcher/team correlation is modelled.

Why logits. The fits are additive on the logit scale and the Laplace curvature is computed
there, so the Gaussian approximation lives on logits. Drawing on logits keeps every applied
probability inside (0, 1), composes several players by addition and leaves the baseline
unchanged when all increments are zero. Sampling probabilities directly would need clipping.

Determinism. A draw is a pure function of (seed, game_id, draw_id, field code, entity_id):
a SplitMix64 hash chain (the same finalizer as `conditional.splitmix`, with a domain tag to
separate its namespace from `conditional.identity_key` streams) gives 53 uniform bits, mapped to a
standard normal by the exact inverse CDF. No Python `hash`, global RNG, Generator, thread ID
or iteration order is involved, so results do not change when unrelated entities are added,
draws are reordered or the work is split into chunks. The match seed sequence (for example
`second.synchronized` and `runner_seeds.replicate` offsets) is never consumed; run MAP and
uncertainty arms on the same match seeds to pair them.

Reuse. Within one simulated match (game_id, draw_id) a player has exactly one value per field,
reused on every appearance. The same integer in different fields (batter 101 vs pitcher 101)
gets separate, independent values.

Field codes: batter=0, runner=1, pitcher=2, opp=3. Keys are ordered by (code, entity_id).

Identifiers. Entity IDs are parsed exactly, value by value, never through a float array, so
adjacent large IDs (2**53 and 2**53 + 1) stay distinct. Accepted: Python/NumPy integers
(including pandas nullable Int64/UInt64 values), decimal digit strings such as "101", and
integral float64 values below 2**53 (an integer column upcast by NaN).
Non-missing nonzero low-precision float IDs are rejected; use integer columns. Rejected with ValueError:
booleans, fractions, non-finite floats, integral floats at or above 2**53 (they may already have
aliased a neighbouring ID), malformed strings, other objects, negative values and values at or
above 2**63. `table` and `gather` share this parser; `table` additionally rejects missing values
and 0.

Missing policy. A true missing ID (None, NaN, pd.NA, pd.NaT) or the sentinel 0 is "no
player" and always contributes zero under either policy. A valid ID absent from the effects
table contributes zero, a neutral increment relative to the supplied parent, under
`missing="zero"`; `gather(..., missing="raise")` turns it into an error instead. Invalid IDs
raise under either policy.
"""
import numbers
import re

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtri

FIELDS = ("batter", "runner", "pitcher", "opp")
CODES = {f: i for i, f in enumerate(FIELDS)}
COLUMNS = ["field", "entity_id", "delta", "sd"]
# Maximum (draws x levels) cells hashed per batch. Lineup-sized inputs fit in one batch.
BATCH = 1 << 16
QUANTILES = (0.05, 0.5, 0.95)

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
# Domain tag ("scoreunc") separating these streams from conditional.identity_key.
_TAG = np.uint64(0x73636F7265756E63)
_LIMIT = 1 << 63
# Floats at or above 2**53 cannot distinguish adjacent integers.
_EXACT_FLOAT = 1 << 53
_DIGITS = re.compile(r"[0-9]+")


def _splitmix(z):
    z = (z ^ (z >> np.uint64(30))) * _M1
    z = (z ^ (z >> np.uint64(27))) * _M2
    return z ^ (z >> np.uint64(31))


def _mix(h, x):
    """Absorb one non-negative integer array into the hash state."""
    return _splitmix(h ^ _splitmix(x + _GOLDEN))


def _integer(value, name, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    value = int(value)
    if not (1 if positive else 0) <= value < _LIMIT:
        raise ValueError(f"{name} out of range: {value}")
    return value


def _is_missing(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    return isinstance(value, (float, np.floating)) and np.isnan(value)


def _entity_id(value, where):
    """Exact int from one ID value, or None if missing. 0 is returned as 0 (the sentinel)."""
    if _is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{where}: boolean is not an ID: {value!r}")
    if isinstance(value, numbers.Integral):
        parsed = int(value)
    elif isinstance(value, (float, np.floating)):
        if isinstance(value, np.floating) and value.dtype.itemsize < 8 and value != 0:
            raise ValueError(f"{where}: low-precision float ID; use an integer column")
        if not np.isfinite(value) or value % 1 != 0:
            raise ValueError(f"{where}: ID must be an integer, got {value!r}")
        if abs(value) >= _EXACT_FLOAT:
            raise ValueError(f"{where}: float ID {value!r} is too large to be exact; "
                             "use an integer column")
        parsed = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not _DIGITS.fullmatch(text):
            raise ValueError(f"{where}: malformed ID string {value!r}")
        parsed = int(text)
    else:
        raise ValueError(f"{where}: unsupported ID {value!r}")
    if not 0 <= parsed < _LIMIT:
        raise ValueError(f"{where}: ID out of range: {parsed}")
    return parsed


def _entity_ids(column, name):
    """Parse a Series of IDs element-wise (no float round-trip). Missing -> None."""
    if pd.api.types.is_float_dtype(column.dtype) and str(column.dtype) not in ("float64", "Float64"):
        if (column.notna() & column.ne(0)).any():
            raise ValueError(f"{name}: low-precision float ID column; use an integer column")
    return [_entity_id(v, f"{name}[{i}]") for i, v in enumerate(column.tolist())]


def _integer_vector(values, name, positive=False):
    """Validate original scalars before NumPy can coerce mixed bool/int or large IDs."""
    raw = np.asarray(values, dtype=object)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return np.array([_integer(v, name, positive=positive) for v in raw], dtype=np.uint64)


def _draw_ids(draw_ids):
    ids = _integer_vector(draw_ids, "draw_id")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate draw_ids")
    return ids


def _scale(scale):
    if isinstance(scale, (bool, np.bool_)) or not isinstance(scale, numbers.Real):
        raise ValueError("scale must be a real number")
    try:
        scale = float(scale)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"scale must be a finite real number, got {scale!r}") from None
    if not np.isfinite(scale) or scale < 0:
        raise ValueError(f"scale must be finite and non-negative, got {scale}")
    return scale


def _real_array(values, name):
    """Reject complex values before float conversion; never discard imaginary parts."""
    raw = np.asarray(values)
    if np.iscomplexobj(raw) or (raw.dtype == object and any(
            isinstance(v, (complex, np.complexfloating)) for v in raw.flat)):
        raise ValueError(f"{name} must be real")
    try:
        return np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be numeric") from None


def table(effects):
    """Validated copy of an effects frame, sorted by (field code, entity_id).

    Requires columns field, entity_id, delta, sd. Raises ValueError on unknown fields,
    missing, zero or invalid IDs (see module docstring), duplicate keys, nonfinite delta or
    negative/nonfinite sd.
    """
    if not effects.columns.is_unique:
        raise ValueError("Duplicate effect column names")
    missing = [c for c in COLUMNS if c not in effects.columns]
    if missing:
        raise ValueError(f"Missing effect columns: {missing}")
    frame = effects[COLUMNS].copy()
    if not frame.field.isin(FIELDS).all():
        raise ValueError("Unknown or missing effect field")
    ids = _entity_ids(frame.entity_id, "entity_id")
    if any(v is None or v == 0 for v in ids):
        raise ValueError("entity_id must be positive integers, not missing or 0")
    frame["entity_id"] = np.array(ids, dtype=np.int64)
    for column in ("delta", "sd"):
        frame[column] = _real_array(frame[column], column)
    if not np.isfinite(frame.delta.to_numpy()).all():
        raise ValueError("delta must be finite")
    sd = frame.sd.to_numpy()
    if not np.isfinite(sd).all() or (sd < 0).any():
        raise ValueError("sd must be finite and non-negative")
    if frame.duplicated(["field", "entity_id"]).any():
        raise ValueError("Duplicate (field, entity_id) rows")
    frame["code"] = frame.field.map(CODES).astype(np.int64)
    return frame.sort_values(["code", "entity_id"], kind="mergesort").reset_index(drop=True)


def normals(seed, game_id, draw_ids, codes, entity_ids, batch=None):
    """Standard normals of shape (len(draw_ids), len(codes)), one per keyed cell.

    Each cell depends only on (seed, game_id, draw_id, code, entity_id). Work is split into
    batches of at most `batch` cells (default BATCH).
    """
    seed = _integer(seed, "seed")
    game_id = _integer(game_id, "game_id", positive=True)
    draws = _draw_ids(draw_ids)
    codes = _integer_vector(codes, "field code")
    entities = _integer_vector(entity_ids, "entity_id", positive=True)
    if len(codes) != len(entities) or (codes >= len(FIELDS)).any():
        raise ValueError("codes and entity_ids must align and use known field codes")
    batch = _integer(BATCH if batch is None else batch, "batch", positive=True)
    out = np.empty((len(draws), len(codes)))
    if out.size == 0:
        return out
    rows = max(1, batch // max(1, len(codes)))
    cols = min(len(codes), batch)
    with np.errstate(over="ignore"):
        base = _mix(_mix(np.full(1, _TAG), np.full(1, np.uint64(seed))), np.uint64(game_id))
        for i in range(0, len(draws), rows):
            h = _mix(base, draws[i : i + rows])[:, None]
            for j in range(0, len(codes), cols):
                k = _mix(_mix(h, codes[None, j : j + cols]), entities[None, j : j + cols])
                u = ((k >> np.uint64(11)).astype(np.float64) + 0.5) / 9007199254740992.0
                # The highest midpoint rounds to 1 in binary64. Preserve ordinary
                # keyed draws and explicitly stay within the open uniform interval.
                u = np.minimum(u, np.nextafter(1.0, 0.0))
                out[i : i + rows, j : j + cols] = ndtri(u)
    return out


def sample(effects, game_id, draw_ids, seed, enabled=False, scale=1.0):
    """Per-draw logit increments for one simulated fixture.

    Returns (ordered_keys, values): a tuple of (field, entity_id) pairs ordered by field code
    then ID, and a float64 array of shape (len(draw_ids), len(ordered_keys)). Row r belongs to
    draw_ids[r]. When disabled or scale == 0 every row is exactly the MAP delta and no random
    numbers are generated. Otherwise values are delta + scale * sd * z with keyed normals z;
    columns with sd == 0 stay exactly delta. Inputs are not mutated.
    """
    if not isinstance(enabled, (bool, np.bool_)):
        raise ValueError("enabled must be boolean")
    frame = table(effects)
    scale = _scale(scale)
    draws = _draw_ids(draw_ids)
    seed = _integer(seed, "seed")
    game_id = _integer(game_id, "game_id", positive=True)
    keys = tuple(zip(frame.field.tolist(), frame.entity_id.tolist()))
    delta = frame.delta.to_numpy(np.float64)
    values = np.tile(delta, (len(draws), 1))
    if not enabled or scale == 0:
        return keys, values
    sd = frame.sd.to_numpy(np.float64)
    live = np.flatnonzero(sd > 0)
    if live.size:
        with np.errstate(over="ignore", invalid="ignore"):
            spread = scale * sd[live]
        if not np.isfinite(spread).all():
            raise ValueError("Scaled SD must be finite")
        z = normals(seed, game_id, draws, frame.code.to_numpy()[live],
                    frame.entity_id.to_numpy()[live])
        with np.errstate(over="ignore", invalid="ignore"):
            values[:, live] = delta[live] + spread * z
        if not np.isfinite(values[:, live]).all():
            raise ValueError("Sampled increments must be finite")
    return keys, values


def gather(ordered_keys, values, rows, fields=FIELDS, missing="zero"):
    """Gather sampled increments onto appearance rows.

    rows is a frame with one ID column per field. Returns an array of shape
    (n_draws, len(rows), len(fields)). IDs are parsed exactly (see module docstring) before
    lookup; invalid IDs (fractions, booleans, malformed strings, out of range) raise ValueError
    under either policy. Missing IDs (None/NaN/pd.NA) and the sentinel 0 always give 0. Valid
    unknown IDs give 0 under missing="zero" and raise ValueError under missing="raise".
    ordered_keys must be unique (field, positive ID) pairs, as returned by sample.
    """
    if missing not in ("zero", "raise"):
        raise ValueError("missing must be 'zero' or 'raise'")
    values = _real_array(values, "sampled values")
    if not np.isfinite(values).all():
        raise ValueError("Sampled values must be finite")
    if values.ndim != 2 or values.shape[1] != len(ordered_keys):
        raise ValueError("values must have shape (n_draws, len(ordered_keys))")
    lookup = {}
    for i, (field, entity) in enumerate(ordered_keys):
        if field not in CODES:
            raise ValueError(f"Unknown field in ordered_keys: {field!r}")
        entity = _entity_id(entity, f"ordered_keys[{i}]")
        if entity is None or entity == 0:
            raise ValueError(f"ordered_keys[{i}]: entity_id must be a positive integer")
        if (field, entity) in lookup:
            raise ValueError(f"Duplicate key in ordered_keys: {(field, entity)}")
        lookup[(field, entity)] = i
    fields = tuple(fields)
    if any(field not in FIELDS for field in fields):
        raise ValueError("Unknown requested field")
    if len(set(fields)) != len(fields):
        raise ValueError("Duplicate requested fields would apply an effect twice")
    if not rows.columns.is_unique:
        raise ValueError("Duplicate query column names")
    for field in fields:
        if field not in CODES:
            raise ValueError(f"Unknown field {field!r}")
        if field not in rows.columns:
            raise ValueError(f"rows has no {field!r} column")
    parsed = [_entity_ids(rows[field], field) for field in fields]  # validate before lookup
    out = np.zeros((values.shape[0], len(rows), len(fields)))
    for f, (field, ids) in enumerate(zip(fields, parsed)):
        for r, v in enumerate(ids):
            if v is None or v == 0:
                continue
            ix = lookup.get((field, v))
            if ix is None:
                if missing == "raise":
                    raise ValueError(f"Unknown {field} {v} at row {r}")
                continue
            out[:, r, f] = values[:, ix]
    return out


def apply(baseline, gathered_deltas):
    """expit(logit(baseline) + sum of increments over the last axis).

    baseline excludes the same effects and broadcasts against gathered_deltas.sum(-1).
    Endpoints 0 and 1 are returned exactly; a zero total returns the baseline unchanged.
    """
    p = _real_array(baseline, "baseline")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("baseline must lie in [0, 1]")
    increments = _real_array(gathered_deltas, "increments")
    if increments.ndim == 0 or not np.isfinite(increments).all():
        raise ValueError("increments need a finite last (field) axis")
    with np.errstate(over="ignore", invalid="ignore"):
        total = increments.sum(axis=-1)
    if not np.isfinite(total).all():
        raise ValueError("increments must be finite")
    p, total = np.broadcast_arrays(p, total)
    inner = (p > 0) & (p < 1) & (total != 0)
    out = p.astype(np.float64, copy=True)
    out[inner] = expit(logit(p[inner]) + total[inner])
    return out


def summarize(probabilities, outcomes):
    """Simulation summary of conditional match probabilities across posterior draws.

    probabilities: one conditional probability per posterior draw (shape D). outcomes: a
    rectangular binary matrix (D posterior draws, R inner match replications). Returns
    mean, q05/q50/q95 (linear quantiles of the D probabilities, labelled as simulation
    summaries, not credible or prediction intervals), between-draw variance of the
    probabilities (ddof=1) and the mean over draws of the within-draw Monte Carlo variance of
    the conditional mean, var(outcomes row, ddof=1) / R. With D == 1 the between-draw
    variance is NaN and every quantile equals the single probability. With R == 1 the
    within-draw variance is NaN. Quantiles of individual binary wins are never reported.
    """
    p = _real_array(probabilities, "probabilities")
    y = _real_array(outcomes, "outcomes")
    if p.ndim != 1 or p.size == 0:
        raise ValueError("probabilities must be a non-empty vector")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities must lie in [0, 1]")
    if y.ndim != 2 or y.shape[0] != p.size or y.shape[1] == 0:
        raise ValueError("outcomes must be a (draws, replications) matrix matching probabilities")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("outcomes must be binary")
    d, r = y.shape
    within = y.var(axis=1, ddof=1) / r if r > 1 else np.full(d, np.nan)
    q = np.quantile(p, QUANTILES)
    return dict(
        n_draws=d,
        n_inner=r,
        mean=float(p.mean()),
        q05=float(q[0]),
        q50=float(q[1]),
        q95=float(q[2]),
        between_var=float(p.var(ddof=1)) if d > 1 else float("nan"),
        within_mc_var=float(within.mean()),
        label="simulation summary across posterior draws; not an interval for single wins",
    )
