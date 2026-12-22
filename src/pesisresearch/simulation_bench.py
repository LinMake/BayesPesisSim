"""Isolated benchmark and one experimental optimization of the inverse-CDF lookup.

Work order 09. Production code in ``conditional`` is imported and timed, never
modified. The candidate, :func:`choose_candidate`, is a branchless fixed-depth
form of :func:`pesisresearch.conditional.choose`. It visits exactly the same
probe sequence, evaluates the same expression ``u < intercept[mid] + q *
slope[mid]`` at every probe and therefore returns the same index for every
input, including non-monotone rows produced by roundoff, NaN and the final-bin
clamp. Only the control flow changes: data-dependent branches become selects.

Everything here is synthetic and in memory. No fit, history, network, files,
shell commands, threads or RNG/thread settings at import. Usage::

    python -m pesisresearch.simulation_bench --seed 42 --repeats 7 --size 100000
    python -m pesisresearch.simulation_bench --smoke

The CLI prints one JSON document to stdout. Timings are wall-clock medians of
repeated compiled batch loops. There is no speed threshold anywhere.
"""
import json
import os
import platform
import sys
import time
from argparse import ArgumentParser
from importlib import metadata

import numpy as np
from numba import njit

from .conditional import choose, turn

BINS = 125
# Production geometry of extra[0] and extra[1]: role x ability x outs x item.
TABLE_SHAPE = (4, 261, 3)
PATTERNS = ("repeated", "scattered")
LIMITATIONS = (
    "Lookups run in a tight loop with pre-generated uniforms; the simulator interleaves "
    "them with np.random draws, joker and skip logic and counter updates.",
    "The candidate is not wired into turn(); whole-turn effect is an Amdahl estimate from "
    "counted first-base lookups per turn, not a measurement.",
    "partition_draw, first_draw with an overridden attempt rate and np.searchsorted on the "
    "base CDF are separate searches and are not changed.",
    "The synthetic turn uses inning=4 defaults: no pressure, skill, matchup, tracking, "
    "inning policy, clock or late rows, and no games() fixture loop or threads.",
    "Synthetic tables are smooth Dirichlet mixtures; real tables differ in sparsity and in "
    "which (role, ability, outs) rows are hot.",
)


@njit(cache=False, inline="always")
def _probe(intercept, slope, q, u, left, right):
    """One bisection step as integer arithmetic. Inactive when left == right."""
    mid = (left + right) >> 1
    below = np.int64(u < intercept[mid] + q * slope[mid])
    active = np.int64(left < right)
    take = active * below
    skip = active - take
    return left + skip * (mid + 1 - left), right + take * (mid - right)


@njit(cache=False)
def choose_candidate(intercept, slope, q, u):
    """Drop-in for ``conditional.choose`` with the same probe sequence.

    Runs ceil(log2(n)) iterations, a constant seven for the production 125
    bins. An inactive iteration (left == right) reads a valid element and
    leaves both bounds unchanged, so the result equals the early-exit loop bit
    for bit. Returns 0 for n <= 1, as the original does.
    """
    n = len(intercept)
    left = 0
    right = n - 1
    if n == 125:
        # Constant trip count lets LLVM unroll the seven selects.
        for _ in range(7):
            left, right = _probe(intercept, slope, q, u, left, right)
        return left
    depth = 0
    while (1 << depth) < n:
        depth += 1
    for _ in range(depth):
        left, right = _probe(intercept, slope, q, u, left, right)
    return left


@njit(cache=False)
def _baseline_loop(intercept, slope, q, u, rows, out):
    total = 0
    for i in range(len(u)):
        k = rows[i]
        item = choose(intercept[k], slope[k], q[i], u[i])
        out[i] = item
        total += item
    return total


@njit(cache=False)
def _candidate_loop(intercept, slope, q, u, rows, out):
    total = 0
    for i in range(len(u)):
        k = rows[i]
        item = choose_candidate(intercept[k], slope[k], q[i], u[i])
        out[i] = item
        total += item
    return total


def _validate(intercept, slope, q, u, rows):
    intercept = np.asarray(intercept)
    slope = np.asarray(slope)
    q = np.asarray(q)
    u = np.asarray(u)
    if intercept.ndim != 2 or intercept.shape != slope.shape:
        raise ValueError("intercept and slope must be matching (rows, bins) arrays")
    if q.ndim != 1 or u.shape != q.shape:
        raise ValueError("q and u must be matching 1-D arrays")
    for name, a in (("intercept", intercept), ("slope", slope), ("q", q), ("u", u)):
        if a.dtype != np.float64:
            raise ValueError(f"{name} must be float64")
    if rows is None:
        if len(intercept) != len(u):
            raise ValueError("Without rows, one table row is needed per lookup")
        rows = np.arange(len(u), dtype=np.int64)
    rows = np.asarray(rows)
    if rows.shape != u.shape or rows.dtype.kind not in "iu":
        raise ValueError("rows must be an integer array with one entry per lookup")
    if len(rows) and (rows.min() < 0 or rows.max() >= len(intercept)):
        raise ValueError("rows out of range")
    if len(u) and intercept.shape[1] == 0:
        raise ValueError("Empty CDF rows")
    return intercept, slope, q, u, rows.astype(np.int64, copy=False)


def lookup(intercept, slope, q, u, rows=None, candidate=False, chunk=None):
    """Right-sided inverse-CDF index for each lookup i.

    Row ``rows[i]`` (default i) of the (rows, bins) ``intercept`` and ``slope``
    tables is searched for ``u[i]`` at mixing rate ``q[i]``. ``candidate``
    selects the experimental kernel. ``chunk`` splits the batch without
    changing results. Inputs are never written. Returns int64 indices.
    """
    intercept, slope, q, u, rows = _validate(intercept, slope, q, u, rows)
    out = np.empty(len(u), np.int64)
    step = len(u) if not chunk else int(chunk)
    if step < 1 and len(u):
        raise ValueError("chunk must be positive")
    kernel = _candidate_loop if candidate else _baseline_loop
    for start in range(0, len(u), max(step, 1)):
        part = slice(start, start + step)
        kernel(intercept, slope, q[part], u[part], rows[part], out[part])
    return out


def synthetic_tables(seed, rows=int(np.prod(TABLE_SHAPE)), bins=BINS, sparsity=0.6):
    """Deterministic (rows, bins) intercept and slope built like ``credit_tables``.

    Each row mixes other, failure and success destination distributions with a
    confirmed share c: intercept = cumsum((1-c) other + c failure) and slope =
    cumsum(c (success - failure)), so intercept + q slope is a CDF for q in
    [0, 1]. About ``sparsity`` of bins carry no mass in each class, giving
    repeated flat segments. Returns (intercept, slope, confirmed).
    """
    rng = np.random.default_rng(seed)
    classes = rng.gamma(0.7, size=(3, rows, bins))
    classes *= rng.random((3, rows, bins)) >= sparsity
    # Every class keeps at least one bin so normalization is defined.
    classes[:, :, -1] += classes.sum(-1) == 0
    classes /= classes.sum(-1, keepdims=True)
    other, failure, success = classes
    confirmed = rng.uniform(0.05, 0.6, rows)
    c = confirmed[:, None]
    intercept = ((1 - c) * other + c * failure).cumsum(-1)
    slope = (c * (success - failure)).cumsum(-1)
    return intercept, slope, confirmed


def synthetic_queries(seed, size, rows, pattern="scattered", hot=12):
    """Deterministic (rows_index, q, u) for ``size`` lookups.

    ``scattered`` draws table rows uniformly. ``repeated`` mimics one match, in
    which a few (role, ability, outs) rows are reused: ``hot`` rows in runs of
    1-8 consecutive lookups. q is drawn on [0, 1] with exact 0 and 1 mixed in.
    """
    if pattern not in PATTERNS:
        raise ValueError(f"pattern must be one of {PATTERNS}")
    rng = np.random.default_rng(seed)
    if pattern == "scattered":
        index = rng.integers(0, rows, size)
    else:
        pool = rng.choice(rows, size=min(hot, rows), replace=False)
        lengths = rng.integers(1, 9, size)
        index = np.repeat(pool[rng.integers(0, len(pool), size)], lengths)[:size]
    q = rng.random(size)
    q[rng.random(size) < 0.05] = 0.0
    q[rng.random(size) < 0.05] = 1.0
    u = rng.random(size)
    return index.astype(np.int64), q, u


def edge_cases(bins=BINS):
    """Constructed rows and probes for the equivalence checks.

    Returns (intercept, slope, q, u, rows) covering q=0/1, u=0, exact CDF
    knots, nextafter(1, 0), repeated zero-mass bins, a final CDF just below
    one, all mass at the last bin and a slightly non-monotone roundoff row.
    """
    tables = []
    flat = np.zeros(bins)
    flat[[0, 10, 11, 12, 60, bins - 1]] = [0.1, 0.2, 0.0, 0.3, 0.2, 0.2]
    tables.append((flat.cumsum(), np.zeros(bins)))
    last = np.zeros(bins)
    last[-1] = 1.0
    tables.append((last.copy(), np.zeros(bins)))
    below = np.full(bins, 1.0 / bins).cumsum()
    below[-1] = np.nextafter(1.0, 0.0)
    below[-3:-1] = np.minimum(below[-3:-1], below[-1])
    tables.append((below, np.zeros(bins)))
    a = np.zeros(bins)
    a[[3, 4, 5]] = [0.5, 0.0, 0.5]
    b = np.zeros(bins)
    b[[3, bins - 1]] = [-0.25, 0.25]
    tables.append((a.cumsum(), b.cumsum()))
    wobble = np.linspace(0.0, 1.0, bins)
    wobble[40] = wobble[41] + 1e-16
    tables.append((wobble, np.zeros(bins)))
    intercept = np.array([t[0] for t in tables])
    slope = np.array([t[1] for t in tables])
    probes = [0.0, np.nextafter(0.0, 1.0), 0.5, np.nextafter(1.0, 0.0), 1.0]
    rows, qs, us = [], [], []
    for k in range(len(tables)):
        for q in (0.0, 0.3, 1.0):
            cdf = intercept[k] + q * slope[k]
            knots = np.concatenate([cdf, np.nextafter(cdf, -np.inf), np.nextafter(cdf, np.inf)])
            for u in np.concatenate([probes, knots]):
                rows.append(k)
                qs.append(q)
                us.append(u)
    return intercept, slope, np.array(qs), np.array(us), np.array(rows, np.int64)


def turn_fixture(seed, bins=BINS):
    """Synthetic arguments for ``conditional.turn`` on its simple regulation path.

    A valid base CDF per (role, ability, state), cumulative joker and skip
    thresholds, regular abilities spread over the ability grid and first-base
    rates q >= 0 so that every lone-runner-on-first state uses ``choose`` via
    ``first_draw``. Every state has substantial out mass, so halves end well
    before the 150-appearance limit.
    """
    rng = np.random.default_rng(seed)
    items = np.arange(bins)
    dest = items % 25
    runs = items // 25
    outs_after = np.where(dest == 24, 3, dest // 8)
    base = np.empty((4, 261, 24, bins))
    for state in range(24):
        outs = state // 8
        allowed = (outs_after >= outs) & (outs_after <= outs + 1) & (runs <= 2)
        # Mostly scoreless plays, as in regulation pesis.
        weight = rng.gamma(1.0, size=(4, bins)) * allowed * 0.15 ** runs
        weight[:, (outs_after == outs + 1) & allowed] *= 4.0
        weight /= weight.sum(-1, keepdims=True)
        tilt = np.linspace(0.8, 1.2, 261)[:, None] ** (runs[None, :] - 1)
        cell = weight[:, None, :] * tilt[None, :, :]
        cell /= cell.sum(-1, keepdims=True)
        base[:, :, state, :] = cell.cumsum(-1)
        # searchsorted on the base CDF must never run past the last item.
        base[:, :, state, -1] = 1.0
    intercept, slope, confirmed = synthetic_tables(seed + 1, rows=4 * 3, bins=bins)
    intercept = np.broadcast_to(intercept.reshape(4, 1, 3, bins), (4, 261, 3, bins))
    slope = np.broadcast_to(slope.reshape(4, 1, 3, bins), (4, 261, 3, bins))
    intercept = np.ascontiguousarray(np.concatenate([intercept, intercept], axis=2))
    slope = np.ascontiguousarray(np.concatenate([slope, slope], axis=2))
    confirmed = np.ascontiguousarray(
        np.broadcast_to(np.tile(confirmed.reshape(4, 1, 3), (1, 1, 2)), (4, 261, 6))
    )
    joker = np.cumsum(rng.uniform(0.0, 0.05, (24, 9, 3)), axis=-1)
    skip = np.cumsum(rng.uniform(0.0, 0.02, (3, 9, 9)), axis=-1)
    theta = rng.normal(0.0, 0.3, 12)
    probs = rng.uniform(0.0, 1.0, (12, 3))
    return dict(
        base=base,
        joker=joker,
        skip=skip,
        theta=theta,
        extra=(intercept, slope, confirmed, confirmed.copy()),
        probs=probs,
    )


@njit(cache=False)
def turn_batch(count, seed, base, joker, skip, theta, extra, probs, totals):
    """Seed the engine stream and play ``count`` synthetic halves in sequence.

    Returns a checksum (runs, cursor sum). Counters accumulate into ``totals``;
    ``totals[:, 0].sum()`` counts first-base ``choose`` lookups.
    """
    np.random.seed(seed)
    cursor = 0
    total_runs = 0
    total_cursor = 0
    for i in range(count):
        shift = 0.1 * ((i % 7) - 3)
        runs, cursor = turn(base, joker, skip, theta, cursor, shift, extra, probs, totals)
        total_runs += runs
        total_cursor += cursor
    return total_runs, total_cursor


def _versions():
    names = ("numpy", "pandas", "scipy", "numba", "llvmlite")
    return dict(python=platform.python_version(), **{n: metadata.version(n) for n in names})


def _threads():
    import numba

    keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")
    return dict(
        numba_config_threads=int(numba.config.NUMBA_NUM_THREADS),
        cpu_count=os.cpu_count(),
        env={k: os.environ.get(k) for k in keys},
        timed_kernels="serial njit, no parallel or prange",
    )


def _summary(ns, work):
    ns = [int(x) for x in ns]
    median = float(np.median(ns))
    return dict(
        raw_ns=ns,
        median_ns=median,
        min_ns=min(ns),
        throughput_per_s=work / (median * 1e-9) if median else None,
        throughput_per_s_at_min=work / (min(ns) * 1e-9) if min(ns) else None,
    )


def _time_pair(repeats, first, second):
    """Alternate the order each repeat. Returns raw ns lists and checksums."""
    times = ([], [])
    sums = ([], [])
    calls = (first, second)
    for rep in range(repeats):
        order = (0, 1) if rep % 2 == 0 else (1, 0)
        for k in order:
            start = time.perf_counter_ns()
            value = calls[k]()
            times[k].append(time.perf_counter_ns() - start)
            sums[k].append(int(value))
    return times, sums


def correctness_checks(seed, size=20000):
    """Exact-equality checks of baseline versus candidate. Returns a dict of bools."""
    intercept, slope, _ = synthetic_tables(seed, rows=257)
    rows, q, u = synthetic_queries(seed + 1, size, 257, "scattered")
    before = [a.copy() for a in (intercept, slope, q, u, rows)]
    baseline = lookup(intercept, slope, q, u, rows)
    candidate = lookup(intercept, slope, q, u, rows, candidate=True)
    chunks = all(
        np.array_equal(lookup(intercept, slope, q, u, rows, candidate=True, chunk=c), baseline)
        for c in (1, 7, 128, size)
    )
    unchanged = all(
        np.array_equal(a, b) for a, b in zip(before, (intercept, slope, q, u, rows))
    )
    edges = edge_cases()
    edge_ok = np.array_equal(lookup(*edges[:4], rows=edges[4]),
                             lookup(*edges[:4], rows=edges[4], candidate=True))
    return dict(
        random_equal=bool(np.array_equal(baseline, candidate)),
        random_lookups=size,
        edge_equal=bool(edge_ok),
        edge_lookups=int(len(edges[3])),
        chunk_invariant=bool(chunks),
        inputs_unchanged=bool(unchanged),
    )


def run(seed=42, repeats=7, size=100_000, turns=None, smoke=False):
    """Run every benchmark and return a JSON-serializable dict."""
    if repeats < 1 or size < 1:
        raise ValueError("repeats and size must be positive")
    if smoke:
        size, repeats = min(size, 2000), min(repeats, 2)
    turns = turns if turns is not None else (50 if smoke else max(1, size // 20))

    started = time.perf_counter()
    intercept, slope, _ = synthetic_tables(seed)
    workloads = {p: synthetic_queries(seed + 1 + i, size, len(intercept), p)
                 for i, p in enumerate(PATTERNS)}
    fixture = turn_fixture(seed + 7)
    totals = np.zeros((12, 3))
    inputs_seconds = time.perf_counter() - started

    # Compilation (or cache load for conditional.turn) on tiny inputs.
    compile_seconds = {}
    tiny = workloads["scattered"]
    out = np.empty(2, np.int64)
    for name, kernel in (("baseline", _baseline_loop), ("candidate", _candidate_loop)):
        start = time.perf_counter()
        kernel(intercept, slope, tiny[1][:2], tiny[2][:2], tiny[0][:2], out)
        compile_seconds[name] = time.perf_counter() - start
    start = time.perf_counter()
    turn_batch(1, seed, totals=np.zeros((12, 3)), **fixture)
    compile_seconds["turn"] = time.perf_counter() - start

    lookups = {}
    for pattern, (rows, q, u) in workloads.items():
        outs = (np.empty(size, np.int64), np.empty(size, np.int64))
        # One untimed steady-state pass of each before timing.
        _baseline_loop(intercept, slope, q, u, rows, outs[0])
        _candidate_loop(intercept, slope, q, u, rows, outs[1])
        times, sums = _time_pair(
            repeats,
            lambda: _baseline_loop(intercept, slope, q, u, rows, outs[0]),
            lambda: _candidate_loop(intercept, slope, q, u, rows, outs[1]),
        )
        base, cand = _summary(times[0], size), _summary(times[1], size)
        lookups[pattern] = dict(
            size=size,
            baseline=base,
            candidate=cand,
            speed_ratio_median=base["median_ns"] / cand["median_ns"],
            speed_ratio_min=base["min_ns"] / cand["min_ns"],
            checksums_equal=sums[0] == sums[1],
            checksum=sums[0][0],
            indices_equal=bool(np.array_equal(outs[0], outs[1])),
            ns_per_lookup_baseline_min=base["min_ns"] / size,
            ns_per_lookup_candidate_min=cand["min_ns"] / size,
        )

    turn_ns, checks = [], []
    for rep in range(repeats):
        totals[:] = 0
        start = time.perf_counter_ns()
        value = turn_batch(turns, seed, totals=totals, **fixture)
        turn_ns.append(time.perf_counter_ns() - start)
        checks.append([int(v) for v in value])
    calls = float(totals[:, 0].sum())
    turn_summary = _summary(turn_ns, turns)
    saved = (lookups["repeated"]["ns_per_lookup_baseline_min"]
             - lookups["repeated"]["ns_per_lookup_candidate_min"])
    per_turn_min = turn_summary["min_ns"] / turns
    whole = dict(
        turns=turns,
        timings=turn_summary,
        checksum_runs_cursor=checks[0],
        checksum_stable=all(c == checks[0] for c in checks),
        choose_calls=calls,
        choose_calls_per_turn=calls / turns,
        ns_per_turn_min=per_turn_min,
        estimated_saving_fraction=calls / turns * saved / per_turn_min,
        note="Amdahl estimate from the repeated-pattern minimum; turn() itself is unchanged.",
    )

    memory = dict(
        table_bytes=int(intercept.nbytes + slope.nbytes),
        query_bytes_per_pattern=int(sum(a.nbytes for a in workloads["scattered"])),
        output_bytes_per_kernel=int(size * 8),
        turn_fixture_bytes=int(
            sum(a.nbytes for k, a in fixture.items() if k != "extra")
            + sum(a.nbytes for a in fixture["extra"])
            + totals.nbytes
        ),
    )
    return dict(
        work_order="09-simulation-bench",
        command=dict(seed=seed, repeats=repeats, size=size, turns=turns, smoke=smoke),
        versions=_versions(),
        os=dict(system=platform.system(), release=platform.release(),
                machine=platform.machine()),
        threads=_threads(),
        timer="time.perf_counter_ns, alternating baseline/candidate order",
        setup_seconds=dict(inputs=inputs_seconds, compile_or_cache_load=compile_seconds),
        table_shape=[int(x) for x in intercept.shape],
        lookups=lookups,
        whole_turn=whole,
        correctness=correctness_checks(seed),
        memory_bytes=memory,
        limitations=list(LIMITATIONS),
    )


def main(argv=None):
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--size", type=int, default=100_000)
    parser.add_argument("--turns", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    result = run(args.seed, args.repeats, args.size, args.turns, args.smoke)
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return result


if __name__ == "__main__":
    main()
