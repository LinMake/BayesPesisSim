"""Offline integration check for the runner identity branches. Synthetic data only.

Core chain: #1 movement_rows (extract) -> #4 movement_checks (audit) -> #3 movement_model
(chronological lookup) -> #5 movement_chains (half-inning scoring) -> #2 runner_tracking and
conditional (compiled owner update in the engine). --events adds a schema smoke check of #6
runner_outcomes -> #7 joint_advance, kept apart from the simulator.

Sibling modules are imported lazily inside the stages. A missing module or API is a failure
(exit 2) and nothing runs. Any failed check exits 1. Only a complete run exits 0.

Shared contract: s = 8 * outs + mask (first=1, second=2, third=4), item = 25 * runs + t with
t = 24 ending the half, source codes 0 empty, 1-3 pre-play base, 4 batter, -1 unresolved. The
lookup maps (s, item) to (sources (K,3) int8, cdf (K,) float64) with cdf[-1] == 1.0.
"""
import importlib
import inspect
import sys
import tempfile
import traceback
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

HALF = ["game_id", "period", "inning", "turn"]
KEYS = HALF + ["appearance"]
SOURCES = ["src1", "src2", "src3"]
ROWS = ["year", "game_id", "s", "item", *SOURCES, "valid"]
TRAIN = (2021, 2022)
EVAL = 2023
GAMES = 3
SUB = 99999
BASES = ["first", "second", "third"]
# "module": [attribute or "function:parameter"]. Owner branch in the label.
REQUIRED = {
    "pesisresearch.movement_rows": ["build_rows", "reasons", "coverage"],
    "pesisresearch.movement_checks": [
        "validate_assignment", "row_reasons", "audit", "pack_sources",
    ],
    "pesisresearch.movement_model": [
        "fit_lookup:min_support", "audit", "diagnostics", "evaluate", "reason", "read",
    ],
    "pesisresearch.movement_chains": ["track:owners_fn", "summarize", "evaluate:fit", "read"],
    "pesisresearch.runner_tracking": ["compile_lookup", "fold_lookup:fit", "read_rows"],
    "pesisresearch.conditional": [
        "track_owners", "identity_key", "next_owners", "turn:tracking", "games:tracking",
    ],
    "pesisresearch.second": ["synchronized:tracking"],
}
EVENTS = {
    "pesisresearch.runner_outcomes": ["outcomes", "link"],
    "pesisresearch.joint_advance": ["adapt", "COLUMNS"],
}
OWNERS = {
    "movement_rows": "#1 research/runner-extract",
    "movement_checks": "#4 research/runner-legality",
    "movement_model": "#3 research/runner-estimate",
    "movement_chains": "#5 research/runner-chains",
    "runner_tracking": "#2 research/runner-simulate",
    "conditional": "#2 research/runner-simulate",
    "second": "#2 research/runner-simulate",
    "runner_outcomes": "#6 research/runner-outcomes",
    "joint_advance": "#7 research/runner-joint",
}


def missing(required=REQUIRED):
    """Names of required modules, attributes or parameters that cannot be found."""
    out = []
    for name, attrs in required.items():
        owner = OWNERS.get(name.rsplit(".", 1)[-1], "unknown branch")
        try:
            module = importlib.import_module(name)
        except ImportError as e:
            out.append(f"module {name} ({owner}): {e}")
            continue
        for attr in attrs:
            attr, _, param = attr.partition(":")
            if not hasattr(module, attr):
                out.append(f"{name}.{attr} ({owner})")
                continue
            if param:
                f = getattr(module, attr)
                if param not in inspect.signature(getattr(f, "py_func", f)).parameters:
                    out.append(f"{name}.{attr}(..., {param}=) ({owner})")
    return out


# Contract checks, independent of every sibling.


def check_rows(rows):
    """Problems with a training frame under the shared contract. Empty list means OK."""
    gone = [c for c in ROWS if c not in rows.columns]
    if gone:
        return [f"missing columns {gone}"]
    bad = [c for c in ROWS[:-1] if not pd.api.types.is_integer_dtype(rows[c])]
    if not pd.api.types.is_bool_dtype(rows.valid):
        bad.append("valid")
    if bad:
        return [f"wrong dtypes {bad}"]
    out = []
    src = rows[SOURCES].to_numpy()
    s, item = rows.s.to_numpy(), rows["item"].to_numpy()
    if not ((s >= 0) & (s < 24)).all() or not ((item >= 0) & (item < 125)).all():
        out.append("s or item out of range")
    if not ((src >= -1) & (src <= 4)).all():
        out.append("source out of range")
    v = rows.valid.to_numpy(bool)
    t = item % 25
    dest = np.array([(t < 24) & ((t >> b) & 1 == 1) for b in range(3)]).T
    if ((src != 0) != dest)[v].any():
        out.append("valid row with occupancy mismatch or terminal not cleared")
    origin = np.array([[c < 1 or c > 3 or bool(m >> (c - 1) & 1) for c in r] for r, m in
                       zip(src, s % 8)]).reshape(-1, 3)
    if (~origin)[v].any():
        out.append("valid row with a source from an empty base")
    srt = np.sort(np.where(src > 0, src, -np.arange(1, 4)), axis=1)
    if (srt[:, 1:] == srt[:, :-1]).any(axis=1)[v].any():
        out.append("valid row with a duplicate source")
    return out


def check_lookup(lookup):
    """Problems with a portable lookup {(s, item): (sources (K,3) int8, cdf (K,) float64)}."""
    out = []
    for key, value in lookup.items():
        if not (isinstance(key, tuple) and len(key) == 2 and 0 <= key[0] < 24
                and 0 <= key[1] < 125 and all(isinstance(k, (int, np.integer)) for k in key)):
            out.append(f"bad key {key!r}")
            continue
        src, cdf = value
        if src.dtype != np.int8 or cdf.dtype != np.float64:
            out.append(f"{key}: dtypes {src.dtype}, {cdf.dtype}")
        if src.ndim != 2 or src.shape[1] != 3 or cdf.shape != (len(src),) or not len(src):
            out.append(f"{key}: shapes {src.shape}, {cdf.shape}")
            continue
        if cdf[-1] != 1.0 or cdf[0] <= 0 or (np.diff(cdf) <= 0).any():
            out.append(f"{key}: cdf {cdf.tolist()}")
        if len(np.unique(src, axis=0)) < len(src):
            out.append(f"{key}: repeated assignment")
        rows = pd.DataFrame(src.astype(np.int64), columns=SOURCES)
        rows = rows.assign(year=0, game_id=0, s=key[0], item=key[1], valid=True)
        if (src < 0).any() or check_rows(rows[ROWS]):
            out.append(f"{key}: incomplete or illegal assignment")
    return out


def check_compiled(compiled, lookup):
    """The engine arrays hold exactly the lookup, key by key."""
    index, src, cdf = compiled
    out = []
    if index.shape != (24, 125, 2) or src.dtype != np.int8 or cdf.dtype != np.float64:
        return [f"compiled shapes {index.shape}, {src.dtype}, {cdf.dtype}"]
    if set(zip(*np.nonzero(index[:, :, 1]))) != set(lookup):
        out.append("compiled keys differ from the lookup")
    for (s, item), (a, c) in lookup.items():
        start, n = index[s, item]
        part = slice(start, start + n)
        if not (np.array_equal(src[part], a) and np.array_equal(cdf[part], c)):
            out.append(f"compiled entry differs for {(s, item)}")
    return out


def same_lookup(a, b):
    return a.keys() == b.keys() and all(
        np.array_equal(a[k][0], b[k][0]) and np.array_equal(a[k][1], b[k][1]) for k in a
    )


# Synthetic replay. A play is (after, runs, outs[, actors]). After entries: None empty,
# "b" batter, 1-3 the occupant of that base before the play, "x" an unlinked substitute.
H1 = [  # first through third, stranded: (0,1) (1,10) (10,20) (20,24)
    [(("b", None, None), 0, 0)],
    [((None, 1, None), 0, 1)],
    [((None, None, 2), 0, 1)],
    [((None, None, None), 0, 1)],
]
H2 = [  # scoring in a two-play appearance: (0,4) (4,26) (1,9) (9,17) (17,24)
    [((None, None, "b"), 0, 0)],
    [((None, None, None), 1, 0), (("b", None, None), 0, 0)],
    [((1, None, None), 0, 1)],
    [((1, None, None), 0, 1)],
    [((None, None, None), 0, 1)],
]
H3A = [  # ambiguous (3,13): the runner from second reaches third
    [(("b", None, None), 0, 0)],
    [(("b", 1, None), 0, 0)],
    [(("b", None, 2), 0, 1)],
    [((1, None, 3), 0, 1)],
    [((None, None, None), 0, 1)],
]
H3B = [H3A[0], H3A[1], [(("b", None, 1), 0, 1)], H3A[3], H3A[4]]  # first to third instead
HS = [  # sparse keys, once per season: (0,2) (2,12) (12,20)
    [((None, "b", None), 0, 0)],
    [((None, None, 2), 0, 1)],
    [((None, None, 3), 0, 1)],
    [((None, None, None), 0, 1)],
]
HI = [  # invalid labels: missing actors, then an unlinked substitute
    H1[0],
    [((None, 1, None), 0, 1, "")],
    [((None, None, "x"), 0, 1)],
    H1[3],
]
HC = [  # contract probe: one out while the batter reaches first, nobody else on base (0,9)
    [(("b", None, None), 0, 1)],
    [((1, None, None), 0, 1)],
    [((None, None, None), 0, 1)],
]
HU = [  # evaluation season only: (1,6) (6,14) (14,22) never seen in training
    H1[0],
    [((None, "b", 1), 0, 0)],
    [((None, 2, 3), 0, 1)],
    [((None, 2, 3), 0, 1)],
    [((None, None, None), 0, 1)],
]


def actors(before, after, batter, runs, outs):
    """Actor IDs and replay labels for one play: movers "eteni", the removed "paloi"."""
    ids, labels = [], []
    scored = runs
    for b in (2, 1, 0):
        p = before[b]
        if p is None or p in after and after.index(p) == b:
            continue
        ids.append(p)
        if p in after:
            labels.append("eteni")
        elif scored:
            scored -= 1
            labels.append("eteni")
        else:
            outs -= 1
            labels.append("paloi")
    if batter in after or scored:
        ids.append(batter)
        labels.append("eteni")
    elif outs > 0:
        ids.append(batter)
        labels.append("paloi")
    return ",".join(map(str, ids)), "|".join(labels)


def replay(years=TRAIN + (EVAL,), games=GAMES, shuffle=None, extra=()):
    """Synthetic states, plays and expected labels in the repository column names.

    Each season has `games` games of H1, H2, H3A, H3A, H3B. The first game of each season
    adds HS, and of each training season HI. The evaluation season's first game adds HU.
    shuffle: a year whose ambiguous halves swap H3A and H3B (changes labels, not states).
    extra: further half scripts for the first game of every season.
    """
    states, plays, labels = [], [], []
    for year in years:
        for g in range(games):
            game = year * 100 + g
            halves = [H1, H2, H3A, H3A, H3B]
            if year == shuffle:
                halves = [H1, H2, H3B, H3B, H3A]
            if g == 0:
                halves += [HS] + ([HI] if year < EVAL else []) + ([HU] if year == EVAL else [])
                halves += list(extra)
            seq = 0
            for h, script in enumerate(halves):
                key = dict(game_id=game, period=h // 6, inning=(h % 6) // 2, turn=h % 2)
                before, outs = [None] * 3, 0
                for a, appearance in enumerate(script, 1):
                    batter = game * 1000 + h * 20 + a
                    start, s, runs = list(before), 8 * outs + sum(
                        1 << b for b in range(3) if before[b] is not None
                    ), 0
                    for play in appearance:
                        target, r, o = play[:3]
                        after = [
                            None if c is None else batter if c == "b" else SUB if c == "x"
                            else before[c - 1] for c in target
                        ]
                        ids, acts = actors(before, after, batter, r, o)
                        if len(play) > 3:
                            ids, acts = play[3], ""
                        seq += 1
                        plays.append(
                            dict(key, appearance=a, sequence=seq, batter=batter,
                                 **{f"{n}_before": v for n, v in zip(BASES, before)},
                                 **{f"{n}_after": v for n, v in zip(BASES, after)},
                                 runs_added=r, actors=ids, actions=acts, outs_before=outs,
                                 outs_added=o, outs_after=outs + o)
                        )
                        before, outs, runs = after, outs + o, runs + r
                    t = 24 if outs >= 3 else 8 * outs + sum(
                        1 << b for b in range(3) if before[b] is not None
                    )
                    src = [0 if t == 24 or p is None else 4 if p == batter else
                           start.index(p) + 1 if p in start else -1 for p in before]
                    invalid = any(len(p) > 3 for p in appearance) or -1 in src
                    states.append(
                        dict(key, appearance=a, year=year, s=s, t=t, runs=runs, mask=s % 8,
                             usable=True, batter=batter, outs=s // 8, slot=(a - 1) % 12 + 1,
                             pitcher=900_000 + game, opp=2 - h % 2, date=f"{year}-06-{g + 1:02d}")
                    )
                    labels.append(
                        dict(key, appearance=a, year=year, s=s, item=25 * runs + t,
                             **dict(zip(SOURCES, [-1] * 3 if invalid else src)), valid=not invalid)
                    )
                    if t == 24:
                        before = [None] * 3
    p = pd.DataFrame(plays)
    cols = [c for c in p if c.endswith(("_before", "_after")) and c[0] in "fst" and "outs" not in c]
    p[cols] = p[cols].astype("Int64")
    return pd.DataFrame(states), p, pd.DataFrame(labels)



# Stages. Each returns a list of (check, passed, detail).


class Checks(list):
    def add(self, name, ok, detail=""):
        self.append((name, bool(ok), detail))


def stage_extract(ctx, out):
    from .movement_rows import build_rows, coverage, reasons

    states, plays, labels = ctx["states"], ctx["plays"], ctx["labels"]
    rows = build_rows(states, plays)
    ctx["rows"] = rows
    out.add("rows follow the shared contract", not check_rows(rows), check_rows(rows))
    got = rows.merge(labels, on=KEYS, suffixes=("", "_expected"), validate="1:1")
    ok = len(got) == len(labels) == len(rows)
    for c in ["year", "s", "item", *SOURCES, "valid"]:
        ok &= got[c].eq(got[c + "_expected"]).all()
    out.add("labels recovered for every appearance", ok, f"{len(rows)} rows")
    why = sorted(set(rows.reason[~rows.valid]))
    out.add("invalid evidence kept with a reason", why == ["missing_actors", "unknown_runner"], why)
    rng = np.random.default_rng(0)
    again = build_rows(states.sample(frac=1, random_state=1),
                       plays.iloc[rng.permutation(len(plays))])
    out.add("input order does not change rows", again.equals(rows))
    out.add("reasons and coverage tables", {"year", "reason", "n"} <= set(reasons(rows))
            and {"year", "base", "share"} <= set(coverage(rows)))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rows.csv"
        rows.to_csv(path, index=False)
        from .movement_chains import read as chains_read
        from .movement_model import read as model_read
        from .runner_tracking import read_rows

        back = [f(path) for f in (model_read, chains_read, read_rows)]
    ok = all(b[ROWS].equals(rows[ROWS]) for b in back)
    out.add("rows.csv round trip readable by #3, #5 and #2", ok)


def stage_audit(ctx, out):
    from .movement_checks import audit, pack_sources, validate_assignment
    from .movement_model import audit as status
    from .movement_model import reason

    rows = ctx["rows"]
    a = audit(rows)
    out.add("#4: no valid row impossible or unresolved",
            a["valid_impossible_rows"] == 0 and a["valid_unresolved_rows"] == 0, a["reasons"])
    st = status(rows)
    out.add("#3 audit: valid rows complete, none malformed",
            st.eq("complete").sum() == rows.valid.sum() and not st.str.startswith("malf").any())
    v = rows[rows.valid]
    agree = all(
        validate_assignment(s, i, (a1, a2, a3)) == () and reason(s, i, (a1, a2, a3)) == ""
        for s, i, a1, a2, a3 in v[["s", "item", *SOURCES]].itertuples(index=False)
    )
    out.add("#4 and #3 accept every valid row", agree)
    packed = pack_sources(v)
    out.add("#4 pack_sources int8", packed.dtype == np.int8 and packed.shape == (len(v), 3))
    # Contract probe, reported but not scored: the three conservation rules differ.
    from .movement_model import fit_lookup
    from .movement_rows import build_rows

    states, plays, _ = replay(years=(EVAL - 1,), games=1, extra=[HC])
    extra = build_rows(states, plays)
    row = extra[(extra.s == 0) & (extra["item"] == 9)]
    try:
        fit_lookup(pd.concat([rows, extra], ignore_index=True), EVAL)
        fit = "fits"
    except ValueError as e:
        fit = f"raises ValueError: {e}"
    ctx["notes"].append(
        f"(s=0, item=9, sources 4,0,0): #1 valid={row.valid.tolist()}, #4 "
        f"{validate_assignment(0, 9, (4, 0, 0))}, #3 reason={reason(0, 9, (4, 0, 0))!r}; "
        f"#3 fit_lookup on rows with it {fit}"
    )


def stage_lookup(ctx, out):
    from .movement_model import diagnostics, evaluate, fit_lookup
    from .movement_rows import build_rows

    rows = ctx["rows"]
    lookup = fit_lookup(rows, EVAL)
    ctx["lookup"] = lookup
    out.add("lookup follows the shared contract", not check_lookup(lookup), check_lookup(lookup))
    need = {(0, 1), (1, 10), (10, 20), (20, 24), (4, 26), (3, 13)}
    out.add("supported keys present", need <= set(lookup), sorted(need - set(lookup)))
    src, cdf = lookup.get((3, 13), (np.zeros((0, 3)), np.zeros(0)))
    out.add("ambiguous (3,13) keeps both assignments",
            src.tolist() == [[4, 0, 2], [4, 0, 1]] and np.allclose(cdf, [2 / 3, 1]),
            [src.tolist(), cdf.tolist()])
    d = diagnostics(rows, EVAL).set_index(["s", "item"]).status
    out.add("sparse (0,2) and unseen (1,6) left to the fallback",
            (0, 2) not in lookup and (1, 6) not in lookup
            and d.get((0, 2)) == "sparse" and d.get((1, 6)) == "unseen")
    ctx["early"] = fit_lookup(rows, TRAIN[1])
    out.add("single-season fold has no supported H1 key", (1, 10) not in ctx["early"])
    out.add("invalid rows never reach the lookup",
            same_lookup(fit_lookup(rows[rows.valid], EVAL), lookup))
    # Leakage: evaluation-season labels must not move the lookup, earlier ones must.
    rng = np.random.default_rng(5)
    noisy = rows.copy()
    late = noisy.year >= EVAL
    noisy.loc[late, SOURCES] = rng.integers(-1, 5, (late.sum(), 3))
    noisy.loc[late, "valid"] = rng.random(late.sum()) < 0.5
    out.add("evaluation labels cannot reach the lookup",
            same_lookup(fit_lookup(noisy, EVAL), lookup))
    states, plays, _ = replay(shuffle=EVAL)
    swapped = build_rows(states, plays)
    changed = not swapped[swapped.year == EVAL][SOURCES].equals(rows[rows.year == EVAL][SOURCES])
    out.add("re-extracted evaluation replays change labels, not the lookup",
            changed and same_lookup(fit_lookup(swapped, EVAL), lookup))
    states, plays, _ = replay(shuffle=TRAIN[1])
    out.add("positive control: training labels move the lookup",
            not same_lookup(fit_lookup(build_rows(states, plays), EVAL), lookup))
    ctx["swapped"] = swapped
    table = evaluate(rows, EVAL)
    out.add("#3 evaluate methods",
            set(table.method) == {"next_owners", "lookup", "lookup+fallback"})


def stage_chains(ctx, out):
    from .movement_chains import evaluate, summarize, track
    from .movement_model import fit_lookup

    rows, lookup = ctx["rows"], ctx["lookup"]
    late = rows[rows.year == EVAL]
    rec, exc, steps = track(late, lookup, 42)
    h1 = rec[(rec["base"] == 3) & (rec.s == 10) & (rec["item"] == 20)]
    out.add("chains: sampled path carries the H1 runner to third",
            len(h1) == GAMES and h1.sampled.eq(h1.truth).all() and h1.next_owners.eq(-1).all())
    unseen = steps[(steps.s == 1) & (steps["item"] == 6)]
    out.add("chains: unseen (1,6) is not covered", len(unseen) == 1 and not unseen.covered.any())
    table = summarize(rec)
    a = table[(table["base"] == "all") & (table.depth == "all")].set_index("method")
    out.add("chains: sampled knows more runners than next_owners",
            a.loc["sampled", "known"] > a.loc["next_owners", "known"],
            a[["eligible", "known", "correct", "wrong"]].to_dict("index"))
    other = track(ctx["swapped"][ctx["swapped"].year == EVAL], lookup, 42)[0]
    out.add("chains: estimates ignore evaluation labels",
            other.sampled.equals(rec.sampled) and not other.truth.equals(rec.truth))
    summary, _, _ = evaluate(rows, [EVAL], fit=fit_lookup)
    out.add("chains: evaluate with #3 fit_lookup",
            set(summary.method) == {"sampled", "next_owners"})


_reseed = []


def half(base, matchup, tracking, key, seed):
    """One regulation half through the compiled turn, as in the #2 tests."""
    from .conditional import turn

    if not _reseed:
        from numba import njit

        # Python-level np.random.seed does not reach the compiled generator.
        _reseed.append(njit(lambda x: np.random.seed(x)))
    _reseed[0](seed)
    totals = np.zeros((12, 133))
    cdf = np.zeros((4, 261, 6, 125))
    rate = np.ones((4, 261, 6))
    runs, _ = turn(
        base, np.zeros((24, 9, 3)), np.ones((3, 9, 9)), np.zeros(12), 0, 0.0,
        (cdf, cdf, rate, rate), np.full((12, 6), -1.0), totals, 4, False, False, 0, -1, False,
        None, np.ones((12, 24, 125), np.float32), matchup, tracking, np.uint64(key),
    )
    return runs, totals


def engine(lookup, fixtures=12, seed=0):
    """Stochastic synthetic inputs for conditional.games that visit the lookup keys."""
    rng = np.random.default_rng(seed)
    base = np.empty((24, 125))
    for s in range(24):
        legal = [i for i in range(125) if i % 25 < 24 and (i % 25) // 8 >= s // 8]
        known = [i for (k, i) in lookup if k == s]
        p = np.zeros(125)
        p[rng.choice(legal, 4, replace=False)] += rng.dirichlet(np.ones(4)) * (
            0.35 if known else 0.75
        )
        p[known] += 0.4 / max(len(known), 1)
        p[24] += 0.2
        p[49] += 0.05
        base[s] = np.cumsum(p)
        base[s, -1] = 1.0
    cdf = np.zeros((4, 261, 6, 125))
    rate = np.ones((4, 261, 6))
    k = fixtures
    return dict(
        base=np.ascontiguousarray(np.broadcast_to(base, (4, 261, 24, 125))),
        joker=np.zeros((24, 9, 3)),
        skip=np.ones((3, 9, 9)),
        theta=rng.normal(0, 0.1, (k, 2, 12)),
        effects=np.tile([[0.2, 0.0], [0.1, 0.15]], (k, 1, 1)),
        mode=np.zeros(k, np.int64),
        shoot=np.full(k, 0.5),
        extra=(cdf, cdf, rate, rate),
        probs=np.full((k, 2, 12, 6), -1.0),
        skills=rng.uniform(0.5, 1.0, (k, 2, 12, 24, 125)).astype(np.float32),
    )


def stage_simulator(ctx, out):
    from .conditional import games, identity_key, next_owners, track_owners
    from .movement_model import fit_lookup
    from .runner_tracking import compile_lookup, fold_lookup
    from .second import synchronized

    rows, lookup = ctx["rows"], ctx["lookup"]
    compiled = compile_lookup(lookup)
    out.add("#2 compile_lookup holds the #3 lookup", not check_compiled(compiled, lookup))
    n, folded = fold_lookup(rows, EVAL)
    out.add("#2 fold_lookup uses #3 fit_lookup", n == len(lookup)
            and all(np.array_equal(a, b) for a, b in zip(folded, compiled)))
    early = compile_lookup(ctx["early"])
    stream = identity_key(1, 0)

    def owners(c, state, item, before, slot=6, counter=0):
        result = np.empty(3, np.int64)
        ok = track_owners(*c, state, item, slot, np.array(before, np.int64), result, stream,
                          counter)
        return ok, result.tolist()

    def fallback(state, item, before, slot=6):
        return next_owners(state % 8, item, slot, np.array(before, np.int64),
                           np.empty(3, np.int64)).tolist()

    out.add("engine: scoring play keeps the batter", owners(compiled, 4, 26, [12, 12, 3])
            == (True, [6, 12, 12]) and fallback(4, 26, [12, 12, 3]) == [12, 12, 12])
    draws = [tuple(owners(compiled, 3, 13, [5, 7, 12], 2, i)[1]) for i in range(3000)]
    share = draws.count((2, 12, 7)) / len(draws)
    out.add("engine: ambiguous sources sampled by the cdf",
            set(draws) == {(2, 12, 7), (2, 12, 5)} and abs(share - 2 / 3) < 0.04, round(share, 3))
    out.add("engine: terminal clears", owners(compiled, 20, 24, [12, 12, 4]) == (True, [12] * 3))
    out.add("engine: missing key falls back to unknown",
            owners(early, 1, 10, [3, 12, 12]) == (False, fallback(1, 10, [3, 12, 12]))
            and fallback(1, 10, [3, 12, 12]) == [12] * 3)
    out.add("engine: unseen transition uses next_owners",
            owners(compiled, 1, 6, [3, 12, 12]) == (False, fallback(1, 6, [3, 12, 12])))
    # Deterministic H1 half: slot 3 cannot bring slot 0 home once slot 0 is known on third.
    base = np.ones((4, 261, 24, 125))
    for s, item in {0: 1, 1: 10, 10: 20, 16: 24}.items():
        base[:, :, s, :item] = 0
    base[:, :, 20, :24] = 0
    base[:, :, 20, 24:41] = 0.5
    tilt = np.zeros((3, 12, 13))
    tilt[2, 3, 0] = -50.0
    known, lost = [], []
    for seed in range(30):
        key = identity_key(seed, 0)
        r1, t1 = half(base, tilt, compiled, key, seed)
        r0, t0 = half(base, tilt, early, key, seed)
        known.append((r1, t1[3, 120:122].tolist(), t1[:, 131].sum()))
        lost.append((r0, t0[3, 120:122].tolist()))
    out.add("engine turn: lookup tracks slot 0 to third",
            all(k[:2] == (0, [1.0, 1.0]) and k[2] >= 3 for k in known), known[:2])
    out.add("engine turn: fallback fold loses the runner",
            all(x[1] == [1.0, 0.0] for x in lost) and 0 < sum(x[0] for x in lost) < 30)
    e = engine(lookup)
    zero = np.zeros((12, 2, 3, 12, 13))

    def play(trials, seed, matchups=None, tracking=None):
        return games(trials, seed, e["base"], e["joker"], e["skip"], e["theta"], e["effects"],
                     e["mode"], e["shoot"], e["extra"], e["probs"], paired=True, target=4,
                     audit=2, skills=e["skills"], matchups=matchups, tracking=tracking)

    plain, s0 = play(30, 7)
    placebo, s2 = play(30, 7, zero, compiled)
    t = s2.sum((0, 1, 2))
    out.add("placebo: zero effects with tracking reproduce original scores",
            np.array_equal(plain, placebo) and np.array_equal(s0[..., :116], s2[..., :116]))
    out.add("placebo: lookup and fallback both used", t[131] > 0 and t[132] > 0,
            dict(sampled=t[131], fallback=t[132]))

    def sync(matchups=None, tracking=None):
        return synchronized(20, 42 + EVAL, e["base"], e["joker"], e["skip"], e["theta"],
                            e["effects"], e["mode"], e["shoot"], e["extra"], e["probs"],
                            target=4, audit=2, skills=e["skills"], matchups=matchups,
                            tracking=tracking)[0]

    out.add("placebo: synchronized matched seeds unchanged",
            np.array_equal(sync(), sync(zero, compiled)))
    tilted = zero.copy()
    tilted[..., :12] = np.random.default_rng(3).normal(0, 0.5, (12, 2, 3, 12, 12))
    out.add("sensitivity: nonzero effects respond to tracking",
            not np.array_equal(play(20, 9, tilted)[0], play(20, 9, tilted, compiled)[0]))
    out.add("fold fit is chronological", same_lookup(fit_lookup(rows[rows.year < EVAL], EVAL),
                                                     lookup))


def stage_events(ctx, out):
    from .joint_advance import COLUMNS, adapt
    from .runner_outcomes import link, outcomes

    states, plays = ctx["states"], ctx["plays"]
    records = outcomes(plays)
    first = plays.sort_values("sequence").drop_duplicates(KEYS)
    starts = int(first[[f"{b}_before" for b in BASES]].notna().to_numpy().sum())
    out.add("#6 one record per starting runner",
            len(records) == starts and not records.duplicated(KEYS + ["origin"]).any())
    linked = link(records, states)
    out.add("#6 link joins every record", linked.linked.all())
    frame, exclusions = adapt(linked)
    kept = exclusions[exclusions.reason == "kept"].n.sum()
    out.add("#7 adapt schema", list(frame.columns[: len(COLUMNS)]) == COLUMNS
            and frame.outcome.isin([0, 1]).all() and kept == len(frame) > 0,
            exclusions.groupby("reason").n.sum().to_dict())


STAGES = [
    ("extract #1", stage_extract),
    ("audit #4", stage_audit),
    ("lookup #3", stage_lookup),
    ("chains #5", stage_chains),
    ("simulator #2", stage_simulator),
]


def main(argv=None, required=None):
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events", action="store_true", help="Also smoke-test #6 -> #7")
    args = parser.parse_args(argv)
    if required is None:
        required = {**REQUIRED, **(EVENTS if args.events else {})}
    gone = missing(required)
    if gone:
        print("INTEGRATION FAILED: required implementations are missing. Nothing was run.")
        for g in gone:
            print(f"  missing {g}")
        return 2
    for name in required:
        print(f"using {name} from {Path(sys.modules[name].__file__).as_posix()}")
    states, plays, labels = replay()
    ctx = dict(states=states, plays=plays, labels=labels, notes=[])
    stages = STAGES + ([("events #6->#7", stage_events)] if args.events else [])
    checks = Checks()
    for name, stage in stages:
        out = Checks()
        try:
            stage(ctx, out)
        except Exception:
            out.add("stage raised", False, traceback.format_exc(limit=3))
        for check, ok, detail in out:
            tail = f" | {detail}" if detail else ""
            print(f"{'PASS' if ok else 'FAIL'} {name}: {check}{tail}")
        checks += [(name, ok) for _, ok, _ in out]
        if not all(ok for _, ok, _ in out):
            print(f"Stopping after {name}.")
            break
    for note in ctx["notes"]:
        print(f"NOTE {note}")
    failed = sum(not ok for _, ok in checks)
    ran = {name for name, _ in checks}
    print(f"{len(checks) - failed} passed, {failed} failed, stages run {len(ran)}/{len(stages)}")
    ok = not failed and len(ran) == len(stages)
    print("INTEGRATION PASSED" if ok else "INTEGRATION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
