"""Offline integration check for the runner identity branches. Synthetic data only.

Core chain: #1 movement_rows (extract) -> #4 movement_checks (audit) -> #3 movement_model
(chronological lookup) -> #5 movement_chains (half-inning scoring) -> #2 runner_tracking and
conditional (compiled owner update in the engine). --events adds a schema smoke check of #6
runner_outcomes -> #7 joint_advance, kept apart from the simulator.

Trailing skips: a second replay adds verified state-neutral skip records of later batters after
an active batter's plays, plus genuine batter changes. The core chain checks that #1 recovers
exactly the scripted rows with movement and kunnari credit intact and that they flow through #4,
#3, #5 and #2 exactly like the same replay without the skip records. --events checks that #1
and #6 mark the same plays as a plain reading of the rule (also on shuffled, randomly perturbed
inputs), that #6 labels do not change and that #7 keeps the recovered records. Genuine changes
stay quarantined everywhere. Raw (normalize=False) and normalized counts are printed as notes.

Sibling modules are imported lazily inside the stages. A missing module or API is a failure
(exit 2) and nothing runs. Any failed check exits 1. Only a complete run exits 0.

Shared contract: s = 8 * outs + mask (first=1, second=2, third=4), item = 25 * runs + t with
t = 24 ending the half, source codes 0 empty, 1-3 pre-play base, 4 batter, -1 unresolved. The
lookup maps (s, item) to (sources (K,3) int8, cdf (K,) float64) with cdf[-1] == 1.0. Kunnari
evidence (#1 columns kunnari, marker, technical, evidence) is audit data: a verified kunnari
batter scores and stays on third (e.g. (0, 29, [0, 0, 4])), and evidence never enters the key.
"""
import importlib
import inspect
import itertools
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
RAW = ["raw1", "raw2", "raw3"]
ROWS = ["year", "game_id", "s", "item", *SOURCES, "valid"]
EVIDENCE = ["kunnari", "marker", "technical", "evidence"]
TRAIN = (2021, 2022)
EVAL = 2023
GAMES = 3
SUB = 99999
BASES = ["first", "second", "third"]
KUNNARI = "löi kunnarin!"
# #1 reasons decided by run and out accounting alone, so #3 and #4 can judge the raw tuple.
COUNTED = (
    "kunnari_contradicted", "kunnari_unverified", "runs_exceed_departures", "technical_out",
    "outs_exceed_departures",
)
# "module": [attribute or "function:parameter"]. Owner branch in the label.
REQUIRED = {
    "pesisresearch.movement_rows": [
        "build_rows:credit", "build_rows:normalize", "reasons", "coverage", "compare",
        "transitions", "recoveries", "trailing_skips", "AUDIT",
    ],
    "pesisresearch.batter_conflicts": ["batter_conflicts:normalize", "summary"],
    "pesisresearch.movement_checks": [
        "validate_assignment:kunnari", "validate_assignment:technical", "row_reasons", "audit",
        "prefilter", "pack_sources",
    ],
    "pesisresearch.movement_model": [
        "fit_lookup:min_support", "audit", "diagnostics", "evaluate", "reason:kunnari", "read",
    ],
    "pesisresearch.movement_chains": [
        "track:owners_fn", "track:audit_fn", "summarize", "evaluate:fit", "compare", "read",
        "matched:draws",
    ],
    "pesisresearch.runner_tracking": ["compile_lookup", "fold_lookup:fit", "read_rows"],
    "pesisresearch.conditional": [
        "track_owners", "identity_key", "next_owners", "turn:tracking", "games:tracking",
    ],
    "pesisresearch.second": ["synchronized:tracking"],
}
EVENTS = {
    "pesisresearch.runner_outcomes": [
        "outcomes:normalize", "link", "RECORD", "trailing_skips", "skip_changes",
    ],
    "pesisresearch.joint_advance": [
        "adapt", "COLUMNS", "funnel", "common", "reasons", "shifts", "summary", "KNOWN",
    ],
}
OWNERS = {
    "movement_rows": "#1 research/runner-extract",
    "batter_conflicts": "#1 research/runner-extract",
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


# Round trips. Integer width is platform dependent (int32 is the default on Windows with
# NumPy 1.x, readers return int64), so declared integral columns are compared as int64 after
# checking type, range and missing values. Everything else is compared exactly, by position.
INT64 = (int(np.iinfo(np.int64).min), int(np.iinfo(np.int64).max))
INTEGRAL = {
    **{c: (0, INT64[1]) for c in ["year", "game_id", *HALF[1:], "appearance"]},
    "s": (0, 23), "t": (0, 24), "item": (0, 124), "runs": (0, 4), "kunnari": (0, 1),
    **{c: (-1, 4) for c in SOURCES + RAW},
}
FLAGS = ("valid", "marker", "technical")


def integral(values, name, bounds=INTEGRAL):
    """(int64 array, None) for an integer column within its declared range, else (None, why).

    Booleans, floats (integral or not), objects and missing values are rejected rather than
    cast, so a lossy or partial conversion can never pass.
    """
    dtype = values.dtype
    if pd.api.types.is_bool_dtype(dtype) or not pd.api.types.is_integer_dtype(dtype):
        return None, f"{name}: dtype {dtype} is not an integer type"
    if values.isna().any():
        return None, f"{name}: {int(values.isna().sum())} missing values"
    lo, hi = bounds.get(name, INT64)
    if len(values) and (values.min() < lo or values.max() > hi):
        return None, f"{name}: values outside [{lo}, {hi}]"
    return values.to_numpy(np.int64), None


def same_rows(expected, got, bounds=INTEGRAL, flags=FLAGS):
    """Problems comparing a frame with its read-back copy; empty means identical.

    Columns of expected must exist in got. Rows are compared by position (order is strict).
    Declared integral columns may differ in integer width only; flags must be boolean on
    both sides; all other columns must be equal including dtype.
    """
    out = []
    gone = [c for c in expected.columns if c not in got.columns]
    if gone:
        return [f"missing columns {gone}"]
    if len(expected) != len(got):
        return [f"{len(expected)} rows expected, {len(got)} read"]
    for c in expected.columns:
        a, b = expected[c].reset_index(drop=True), got[c].reset_index(drop=True)
        if c in bounds:
            (x, why_a), (y, why_b) = integral(a, c, bounds), integral(b, c, bounds)
            problems = [w for w in (why_a, why_b) if w]
            if problems:
                out += problems
            elif not np.array_equal(x, y):
                out.append(f"{c}: values differ in {int((x != y).sum())} rows")
        elif c in flags:
            if not (pd.api.types.is_bool_dtype(a.dtype) and pd.api.types.is_bool_dtype(b.dtype)):
                out.append(f"{c}: dtypes {a.dtype}, {b.dtype} are not both boolean")
            elif not np.array_equal(a.to_numpy(bool), b.to_numpy(bool)):
                out.append(f"{c}: values differ")
        elif not a.equals(b):
            out.append(f"{c}: values or dtype differ ({a.dtype}, {b.dtype})")
    return out


# Synthetic replay. A play is (after, runs, outs[, options]). After entries: None empty,
# "b" the play's batter, 1-3 the occupant of that base before the play, "x" an unlinked
# substitute. Options: actors/actions (replace the generated ones), kunnari (True: marker on
# the batter; "unaligned": an extra action name without an actor; "runner": the marker on the
# first scoring runner), technical (a technical action), batter (offset of this play's batter
# ID) and reason (the #1 reason expected for the appearance). Without a reason the appearance
# is expected valid unless a destination has no traceable source (unknown_runner). Skip
# records: skip (the action text; the only actor is the play's own batter, or the appearance's
# first batter with actor="original"), wound (the first "paloi" label becomes "haavoittui", a
# runner removed without an out) and trim (a verified trailing skip that #1 and #6 must
# drop; replay(drop=True) leaves these plays out).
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
    [((None, 1, None), 0, 1, dict(actors="", actions="", reason="missing_actors"))],
    [((None, None, "x"), 0, 1)],
    H1[3],
]
HC = [  # one out while the batter reaches first, nobody else on base: (0,9) is impossible
    [(("b", None, None), 0, 1, dict(reason="outs_exceed_departures"))],
    [((1, None, None), 0, 1)],
    [((None, None, None), 0, 1)],
]
HCT = [  # the same with a technical out: review category, still excluded
    [(("b", None, None), 0, 1, dict(technical=True, reason="technical_out"))],
    HC[1],
    HC[2],
]
HU = [  # evaluation season only: (1,6) (6,14) (14,22) never seen in training
    H1[0],
    [((None, "b", 1), 0, 0)],
    [((None, 2, 3), 0, 1)],
    [((None, 2, 3), 0, 1)],
    [((None, None, None), 0, 1)],
]
# Kunnari: the batter scores and stays on third. Then the next batter either leaves him on
# third with an out (A) or brings him home with an out (B), and the half ends.
K1 = ((None, None, "b"), 1, 0, dict(kunnari=True))  # (0,29,[0,0,4])
HOLD = [((None, None, 3), 0, 1)]  # (4,12,[0,0,3]) or (12,20,[0,0,3])
HOME = [((None, None, None), 1, 1)]  # (4,33,[0,0,0]) or (12,41,[0,0,0])
END = [((None, None, None), 0, 2)]  # (12,24) (8,24)
HK1A = [[K1], HOLD, END]
HK1B = [[K1], HOME, END]
# Loaded first and second; the lead runner scores, the other is out, the batter's kunnari:
# (0,1) (1,3) (3,62,[0,0,4]), then (12,20) or (12,41), then (20,24) or (16,24).
K2 = ((None, None, "b"), 2, 1, dict(kunnari=True))
HK2A = [H3A[0], H3A[1], [K2], HOLD, [((None, None, None), 0, 1)]]
HK2B = [H3A[0], H3A[1], [K2], HOME, [((None, None, None), 0, 1)]]
# A runner from first scores alongside the kunnari: (0,1) (1,54,[0,0,4]), then as HK1.
K3 = ((None, None, "b"), 2, 0, dict(kunnari=True))
HK3A = [H3A[0], [K3], HOLD, END]
HK3B = [H3A[0], [K3], HOME, END]
KUNNARI_HALVES = ["HK1A", "HK1B", "HK2A", "HK2B", "HK3A", "HK3B"]
# Disputed evidence, excluded by #1 under its own reason and never accepted.
HKU = [  # marker present but actions and actors cannot be aligned (absent evidence)
    [((None, None, "b"), 1, 0, dict(kunnari="unaligned", reason="kunnari_unverified"))],
    HOLD,
    END,
]
HKN = [  # the same transition without any marker
    [((None, None, "b"), 1, 0, dict(reason="runs_exceed_departures"))],
    HOLD,
    END,
]
HKC = [  # marker aligned to the scoring runner, not the batter (contradicted)
    H3A[0], H3A[1],
    [((None, None, "b"), 2, 1, dict(kunnari="runner", reason="kunnari_contradicted"))],
    HOLD,
    [((None, None, None), 0, 1)],
]
HT = [  # ordinary technical out of the runner from first: (1,9,[4,0,0]) is legal
    H3A[0],
    [(("b", None, None), 0, 1, dict(technical=True))],
    [((None, None, None), 0, 2)],
]
HB = [  # the batter ID changes inside an appearance: (1,3) with a second batter
    H3A[0],
    [((1, None, None), 0, 0, dict(actors="", actions="")),
     (("b", 1, None), 0, 0, dict(batter=500, reason="batter_conflict"))],
    [((None, None, None), 0, 3)],
]
NEGATIVE = ["HKU", "HKN", "HKC", "HT", "HC", "HCT", "HB"]
CONFLICT = "batter_conflict"


def skip(batter=500, action="skip", runs=0, outs=0, target=(1, 2, 3), **o):
    """A record of the batter at this offset; a state-neutral pure skip unless told otherwise."""
    return (target, runs, outs, dict(batter=batter, skip=action, **o))


def trim(batter=500):
    """A verified trailing skip record of a later batter."""
    return skip(batter, trim=True)


# Verified trailing skips: the active batter's movement or runner credit followed only by
# state-neutral skip records of one or more later batters. #1 and #6 drop them.
SK1 = [[H1[0][0], trim()], [H1[1][0], trim()], H1[2], H1[3]]  # batter to first; runner credit
SK2 = [H2[0], H2[1] + [trim(), trim(501)], H2[2] + [trim(), trim(501), trim()], H2[3], H2[4]]
SK3 = [[K1, trim(), trim(501)], HOME + [trim()], END]  # kunnari credit, then a runner scores
SK4 = [  # a runner out (1,9), then a runner wounded (9,9), each followed by a skip record
    H1[0], [(("b", None, None), 0, 1), trim()],
    [(("b", None, None), 0, 0, dict(wound=True)), trim(501)], END,
]
SKI = [[HC[0][0], trim()], HC[1], HC[2]]  # trimmed, then still rejected (outs_exceed_departures)
# Genuine batter changes, never trimmed: a later batter's record after (1,10), runner from
# first to second and the batter out.
A2 = H1[1][0]
GR = [H1[0], [A2, skip(reason=CONFLICT), skip(0)], H1[2], H1[3]]  # the original batter returns
GL = [H1[0], [A2, skip(action="laiton", reason=CONFLICT)], H1[2], H1[3]]  # live action
GLS = [H1[0], [A2, skip(action="laiton", reason=CONFLICT), skip()], H1[2], H1[3]]  # live, skip
GM = [H1[0], [A2, skip(action="skip|eteni", reason=CONFLICT)], H1[2], H1[3]]  # extra label
GO = [H1[0], [A2, skip(outs=1, reason=CONFLICT)], H1[2]]  # an out on the skip record
GRUN = [H1[0], [A2, skip(runs=1, reason=CONFLICT)], H1[2], H1[3]]  # a run on the skip record
GN = [H1[0], [A2, skip(target=(None, None, 2), reason=CONFLICT)], [((None, None, 3), 0, 1)],
      H1[3]]  # the snapshot changes on the skip record (second to third)
GW = [H1[0], [A2, skip(actor="original", reason=CONFLICT)], H1[2], H1[3]]  # wrong actor
GA = [H1[0], [skip(0), skip(reason=CONFLICT)], H1[1], H1[2], H1[3]]  # all skips
TRIMMED = ["SK1", "SK2", "SK3", "SK4", "SKI"]
GENUINE = ["GR", "GL", "GLS", "GM", "GO", "GRUN", "GN", "GW", "GA"]
SCRIPTS = dict(
    H1=H1, H2=H2, H3A=H3A, H3B=H3B, HS=HS, HI=HI, HC=HC, HCT=HCT, HU=HU, HK1A=HK1A, HK1B=HK1B,
    HK2A=HK2A, HK2B=HK2B, HK3A=HK3A, HK3B=HK3B, HKU=HKU, HKN=HKN, HKC=HKC, HT=HT, HB=HB,
    SK1=SK1, SK2=SK2, SK3=SK3, SK4=SK4, SKI=SKI, GR=GR, GL=GL, GLS=GLS, GM=GM, GO=GO,
    GRUN=GRUN, GN=GN, GW=GW, GA=GA,
)
EXPECTED = {
    "kunnari_unverified": (("needs_evidence",), "unverified kunnari"),
    "runs_exceed_departures": (("needs_evidence",), "unverified kunnari"),
    "kunnari_contradicted": (("needs_evidence",), "unverified kunnari"),
    "outs_exceed_departures": (("excess_outs",), "conservation"),
    "technical_out": (("technical_review",), "conservation"),
}
# Engine halves along the learned kunnari keys: moves, split (fail, success) of the next
# batter, hitter slot, next slot, runs on the kunnari item.
KCASES = [
    ({0: 29, 12: 24, 8: 24}, {4: (12, 33)}, 0, 1, 1),
    ({0: 1, 1: 3, 3: 62, 20: 24, 16: 24}, {12: (20, 41)}, 2, 3, 2),
    ({0: 1, 1: 54, 12: 24, 8: 24}, {4: (12, 33)}, 1, 2, 2),
]
KKEYS = [(0, 29), (3, 62), (1, 54)]


def actors(before, after, batter, runs, outs, kunnari=None):
    """Actor IDs and replay labels for one play: movers "eteni", the removed "paloi".

    With a kunnari the batter keeps one run and gets the "löi kunnarin!" label (on the first
    scoring runner instead for kunnari="runner"; plus an unpaired action name for
    "unaligned").
    """
    ids, labels = [], []
    scored = runs - bool(kunnari)
    marker = kunnari == "runner"
    for b in (2, 1, 0):
        p = before[b]
        if p is None or p in after and after.index(p) == b:
            continue
        ids.append(p)
        if p in after:
            labels.append("eteni")
        elif scored:
            scored -= 1
            labels.append(KUNNARI if marker else "eteni")
            marker = False
        else:
            outs -= 1
            labels.append("paloi")
    if kunnari in (True, "unaligned"):
        ids.append(batter)
        labels.append(KUNNARI)
    elif batter in after or scored:
        ids.append(batter)
        labels.append("eteni")
    elif outs > 0:
        ids.append(batter)
        labels.append("paloi")
    if kunnari == "unaligned":
        labels.append("eteni")
    return ",".join(map(str, ids)), "|".join(labels)


def schedule(year, game, shuffle=None, extra=()):
    """Half script names of one synthetic game."""
    halves = ["H1", "H2", "H3A", "H3A", "H3B"]
    if year == shuffle:
        halves = ["H1", "H2", "H3B", "H3B", "H3A"]
    halves += KUNNARI_HALVES
    if game == 0:
        halves += ["HS"] + (["HI"] if year < EVAL else []) + (["HU"] if year == EVAL else [])
        halves += NEGATIVE
    return halves + list(extra)


def replay(years=TRAIN + (EVAL,), games=GAMES, shuffle=None, extra=(), drop=False):
    """Synthetic states, plays and expected labels in the repository column names.

    Each season has `games` games of H1, H2, H3A, H3A, H3B and the six kunnari halves. The
    first game of each season adds HS, the disputed-evidence, technical, impossible-out and
    batter-change halves (NEGATIVE), and HI in training seasons or HU in the evaluation season.
    shuffle: a year whose ambiguous halves swap H3A and H3B (changes labels, not states).
    extra: further half script names (or scripts) for the first game of every season.
    drop: leave out the plays scripted as verified trailing skips (trim). States, labels and
    the sequence numbers of all other plays stay the same.

    The expected labels are for checking only and never enter the pipeline: masked sources,
    valid and reason as #1 should export them, raw1-raw3 the unmasked sources, the kunnari
    evidence columns, trimmed (scripted trailing skips) and raw_reason (the reason without
    normalization: batter_conflict wherever a play is trimmed).
    """
    states, plays, labels, trims = [], [], [], []
    for year in years:
        for g in range(games):
            game = year * 100 + g
            seq = 0
            halves = schedule(year, g, shuffle, extra if g == 0 else ())
            for h, name in enumerate(halves):
                script = SCRIPTS[name] if isinstance(name, str) else name
                key = dict(game_id=game, period=(h // 2) % 2, inning=h // 4, turn=h % 2)
                before, outs = [None] * 3, 0
                for a, appearance in enumerate(script, 1):
                    batter = game * 1000 + h * 20 + a
                    start, s, runs = list(before), 8 * outs + sum(
                        1 << b for b in range(3) if before[b] is not None
                    ), 0
                    opts = [dict(p[3]) if len(p) > 3 else {} for p in appearance]
                    for play, o in zip(appearance, opts):
                        target, r, added = play[:3]
                        hitter = batter + o.get("batter", 0)
                        after = [
                            None if c is None else hitter if c == "b" else SUB if c == "x"
                            else before[c - 1] for c in target
                        ]
                        ids, acts = actors(before, after, hitter, r, added, o.get("kunnari"))
                        if "actors" in o:
                            ids, acts = o["actors"], o["actions"]
                        if o.get("wound"):
                            acts = acts.replace("paloi", "haavoittui", 1)
                        if "skip" in o:
                            ids = str(batter if o.get("actor") == "original" else hitter)
                            acts = o["skip"]
                        if o.get("technical"):
                            acts = "|".join(["technical"] + [x for x in acts.split("|") if x])
                        seq += 1
                        plays.append(
                            dict(key, appearance=a, sequence=seq, batter=hitter,
                                 **{f"{n}_before": v for n, v in zip(BASES, before)},
                                 **{f"{n}_after": v for n, v in zip(BASES, after)},
                                 runs_added=r, actors=ids, actions=acts, outs_before=outs,
                                 outs_added=added, outs_after=outs + added)
                        )
                        trims.append(bool(o.get("trim")))
                        before, outs, runs = after, outs + added, runs + r
                    t = 24 if outs >= 3 else 8 * outs + sum(
                        1 << b for b in range(3) if before[b] is not None
                    )
                    src = [0 if t == 24 or p is None else 4 if p == batter else
                           start.index(p) + 1 if p in start else -1 for p in before]
                    why = [o["reason"] for o in opts if "reason" in o]
                    reason = why[0] if why else "unknown_runner" if -1 in src else "ok"
                    trimmed = sum(bool(o.get("trim")) for o in opts)
                    marks = [o.get("kunnari") for o in opts if o.get("kunnari")]
                    evidence = (
                        "none" if not marks else "kunnari" if marks == [True]
                        else "unaligned" if marks == ["unaligned"] else "contradicted"
                    )
                    states.append(
                        dict(key, appearance=a, year=year, s=s, t=t, runs=runs, mask=s % 8,
                             usable=True, batter=batter, outs=s // 8, slot=(a - 1) % 12 + 1,
                             pitcher=900_000 + game, opp=2 - h % 2, date=f"{year}-06-{g + 1:02d}")
                    )
                    labels.append(
                        dict(key, appearance=a, year=year, s=s, item=25 * runs + t,
                             **dict(zip(SOURCES, src if reason == "ok" else [-1] * 3)),
                             valid=reason == "ok", reason=reason, **dict(zip(RAW, src)),
                             kunnari=int(evidence == "kunnari"), marker=bool(marks),
                             technical=any(o.get("technical", False) for o in opts),
                             evidence=evidence, script=name if isinstance(name, str) else "",
                             trimmed=trimmed, raw_reason=CONFLICT if trimmed else reason)
                    )
                    if t == 24:
                        before = [None] * 3
    p = pd.DataFrame(plays)
    cols = [c for c in p if c.endswith(("_before", "_after")) and c[0] in "fst" and "outs" not in c]
    p[cols] = p[cols].astype("Int64")
    if drop:
        p = p[~np.array(trims, bool)].reset_index(drop=True)
    return pd.DataFrame(states), p, pd.DataFrame(labels)


def skipped(ctx):
    """The trailing-skip replay (default halves plus TRIMMED and GENUINE in the first game of
    every season) and its plays without the scripted skips, built once per run."""
    if "skip_replay" not in ctx:
        states, plays, labels = replay(extra=TRIMMED + GENUINE)
        ctx["skip_replay"] = states, plays, labels, replay(extra=TRIMMED + GENUINE, drop=True)[1]
    return ctx["skip_replay"]


def scripted(plays, twin):
    """True for plays of `plays` missing from `twin` (by game and sequence), aligned to plays."""
    gone = pd.MultiIndex.from_frame(twin[["game_id", "sequence"]])
    keys = pd.MultiIndex.from_frame(plays[["game_id", "sequence"]])
    return pd.Series(~keys.isin(gone), index=plays.index)


def reference_skips(plays):
    """A plain per-group reading of the shared trailing-skip rule, aligned to plays.index.

    Per HALF + appearance in sequence order, original is the first non-null batter. The suffix
    from the first play of a non-null other batter to the end is marked when the group has an
    earlier play of original that is not a pure skip and every suffix play is a pure skip
    (actions exactly skip) of a non-null later batter whose only actor is himself, with no run,
    no added out (and outs_after == outs_before), unchanged bases and an unbroken chain.
    """
    p = plays.reset_index(drop=True)
    mark = np.zeros(len(p), bool)
    first = p.groupby(KEYS, sort=False, dropna=False).batter.transform("first")
    later = p.batter.notna() & first.notna() & p.batter.ne(first)
    wanted = set(map(tuple, p.loc[later, KEYS].to_numpy().tolist()))
    outs = "outs_before" in p and "outs_after" in p

    def snap(r, when):
        return tuple(None if pd.isna(r[f"{b}_{when}"]) else int(r[f"{b}_{when}"]) for b in BASES)

    def pure(r):
        return pd.notna(r.actions) and [a for a in str(r.actions).split("|") if a] == ["skip"]

    for key, g in p.groupby(KEYS, sort=False, dropna=False):
        if tuple(key) not in wanted:
            continue
        g = g.sort_values("sequence", kind="mergesort")
        rows = [r for _, r in g.iterrows()]
        original = next(r.batter for r in rows if pd.notna(r.batter))
        start = next(i for i, r in enumerate(rows) if pd.notna(r.batter) and r.batter != original)
        if not any(pd.notna(r.batter) and r.batter == original and not pure(r)
                   for r in rows[:start]):
            continue
        ok = True
        for prev, r in zip(rows[start - 1:], rows[start:]):
            ok = ok and pd.notna(r.batter) and bool(r.batter != original) and pure(r)
            ok = ok and pd.notna(r.actors) and str(r.actors).split(",") == [str(int(r.batter))]
            ok = ok and bool(r.runs_added == 0) and bool(r.outs_added == 0)
            ok = ok and (not outs or bool(r.outs_after == r.outs_before))
            ok = ok and snap(r, "before") == snap(r, "after") == snap(prev, "after")
        if ok:
            mark[g.index[start:]] = True
    return pd.Series(mark, index=plays.index)


def perturb(plays, rng, share=0.5):
    """A shuffled copy of plays (new index, new row order) in which about `share` of the plays
    of appearances with a later batter get one random change that may break the rule."""
    p = plays.copy()
    p["batter"] = p.batter.astype("Int64")
    first = p.groupby(KEYS).batter.transform("first")
    later = p.batter.ne(first)
    touched = p[KEYS].merge(p.loc[later, KEYS].drop_duplicates().assign(_t=True), on=KEYS,
                            how="left")._t.eq(True).to_numpy()
    edits = 0
    for i in np.flatnonzero(touched):
        if rng.random() > share:
            continue
        edits += 1
        own, orig = p.batter.iat[i], first.iat[i]
        kind = rng.integers(9)
        col = p.columns.get_loc
        if kind == 0:
            p.iat[i, col("actors")] = rng.choice([str(orig), "", f"{own},{own}", str(own + 1)])
        elif kind == 1:
            p.iat[i, col("actions")] = rng.choice(["skip|eteni", "laiton", "", "skip|skip"])
        elif kind == 2:
            p.iat[i, col("runs_added")] = 1
        elif kind == 3:
            p.iat[i, col("outs_added")] = 1
        elif kind == 4:
            p.iat[i, col("outs_after")] = p.outs_after.iat[i] + 1
        elif kind == 5:
            b = BASES[rng.integers(3)]
            p.iat[i, col(f"{b}_after")] = pd.NA if rng.random() < 0.5 else SUB
        elif kind == 6:
            p.iat[i, col(f"{BASES[rng.integers(3)]}_before")] = SUB
        elif kind == 7:
            p.iat[i, col("batter")] = orig if rng.random() < 0.5 else pd.NA
        else:  # turn the play into a pure skip of its own batter
            p.iat[i, col("actions")] = "skip"
            p.iat[i, col("actors")] = str(own) if pd.notna(own) else ""
    order = rng.permutation(len(p))
    p = p.iloc[order]
    p.index = pd.Index(rng.permutation(len(p)) * 7 + 3)
    return p, edits


def deterministic(moves, split=None):
    """Engine base CDFs where each state moves to one item. split: state -> (fail, success)."""
    base = np.ones((4, 261, 24, 125))
    for s, item in moves.items():
        base[:, :, s, :item] = 0
    for s, (fail, success) in (split or {}).items():
        base[:, :, s, :fail] = 0
        base[:, :, s, fail:success] = 0.5
    return base


# Stages. Each returns a list of (check, passed, detail).


class Checks(list):
    def add(self, name, ok, detail=""):
        self.append((name, bool(ok), detail))


def stage_extract(ctx, out):
    from .batter_conflicts import batter_conflicts
    from .movement_rows import build_rows, compare, coverage, reasons, transitions

    states, plays, labels = ctx["states"], ctx["plays"], ctx["labels"]
    rows = build_rows(states, plays)
    ctx["rows"] = rows
    out.add("rows follow the shared contract", not check_rows(rows), check_rows(rows))
    got = rows.merge(labels, on=KEYS, suffixes=("", "_expected"), validate="1:1")
    ok = len(got) == len(labels) == len(rows)
    for c in ["year", "s", "item", *SOURCES, "valid", "reason"]:
        ok &= got[c].eq(got[c + "_expected"]).all()
    why = sorted(set(rows.reason[~rows.valid]))
    out.add("labels and reasons recovered for every appearance", ok, f"{len(rows)} rows, {why}")
    ok = all(got[c].astype(object).eq(got[c + "_expected"].astype(object)).all()
             for c in EVIDENCE)
    out.add("kunnari evidence columns as expected", ok and rows.kunnari.isin([0, 1]).all(),
            got.groupby(["evidence", "reason"]).size().to_dict())
    k = got[got.kunnari.eq(1)]
    out.add("verified kunnari only with a batter-aligned marker and the batter on third",
            len(k) == len(KUNNARI_HALVES) * GAMES * 3 and k.valid.all() and k.marker.all()
            and k.src3.eq(4).all() and (k["item"] // 25 >= 1).all())
    p = plays.groupby(HALF).runs_added.sum()
    r = rows.groupby(HALF)["item"].apply(lambda x: (x // 25).sum())
    out.add("no duplicate score: item runs equal replay runs in every half",
            rows["item"].floordiv(25).eq(rows.runs).all() and r.sort_index().equals(p.sort_index()),
            dict(item_runs=int(r.sum()), replay_runs=int(p.sum())))
    rng = np.random.default_rng(0)
    again = build_rows(states.sample(frac=1, random_state=1),
                       plays.iloc[rng.permutation(len(plays))])
    out.add("input order does not change rows", again.equals(rows))
    out.add("reasons and coverage tables", {"year", "reason", "n"} <= set(reasons(rows))
            and {"year", "base", "share"} <= set(coverage(rows)))
    old = build_rows(states, plays, credit=False)
    ctx["old"] = old
    flow = transitions(old, rows)
    moved = flow[flow.before.ne(flow.after)]
    gained, lost = moved[moved.after.eq("ok")], moved[moved.before.eq("ok")]
    out.add("#1 transitions: only verified kunnari rows become valid, none lost",
            gained.n.sum() == len(k) and gained.evidence.eq("kunnari").all() and lost.empty,
            moved[["before", "after", "evidence", "n"]].to_dict("records"))
    c = compare(old, rows)
    out.add("#1 comparison by marker and status",
            {"year", "marker", "status", "reason", "before", "after", "change"} <= set(c)
            and c.before.sum() == c.after.sum() == len(rows))
    diag = batter_conflicts(rows, states, plays)
    expected = labels.reason.eq("batter_conflict").sum()
    out.add("#1 batter_conflicts diagnoses each conflict",
            len(diag) == expected > 0 and diag.replay_batters.eq(2).all(),
            diag[["replay_batters", "category", "other_reason"]].value_counts().to_dict())
    cols = KEYS + ["year", "s", "t", "runs", "item", *SOURCES, "valid", "reason", *EVIDENCE]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rows.csv"
        rows.to_csv(path, index=False)
        from .movement_chains import read as chains_read
        from .movement_model import read as model_read
        from .runner_tracking import read_rows

        back = {n: f(path) for n, f in [("#3", model_read), ("#5", chains_read),
                                         ("#2", read_rows)]}
    problems = {n: same_rows(rows[cols], b) for n, b in back.items()}
    widths = {c: str(rows[c].dtype) for c in ["year", "game_id", "item", "kunnari"]}
    out.add("rows.csv round trip readable by #3, #5 and #2",
            not any(problems.values()), {**{n: p for n, p in problems.items() if p}, **widths})


def stage_audit(ctx, out):
    from .movement_checks import audit, pack_sources, prefilter, validate_assignment
    from .movement_model import audit as status
    from .movement_model import fit_lookup, reason

    rows, labels = ctx["rows"], ctx["labels"]
    a = audit(rows)
    out.add("#4: no valid row impossible, exceptional or unresolved, no evidence conflicts",
            a["valid_impossible_rows"] == 0 and a["valid_exception_rows"] == 0
            and a["valid_unresolved_rows"] == 0 and a["evidence_conflicts"] == 0,
            {k: v for k, v in a["reasons"].items() if v})
    st = status(rows)
    out.add("#3 audit: valid rows complete, none malformed",
            st.eq("complete").sum() == rows.valid.sum() and not st.str.startswith("malf").any())
    # Parity on the raw tuples, each row with its own #1 evidence.
    z = rows.merge(labels[KEYS + RAW + ["script"]], on=KEYS, validate="1:1")
    judged = z[z.reason.isin(("ok",) + COUNTED)]
    found = []
    for row in judged.itertuples(index=False):
        raw = (row.raw1, row.raw2, row.raw3)
        v4 = validate_assignment(row.s, row.item, raw, row.kunnari, row.technical)
        v3 = reason(row.s, row.item, raw, row.kunnari)
        found.append((row.reason, row.s, row.item, raw, row.technical, v4, v3))
    agree = [f for f in found if (f[0] == "ok") == (f[5] == ()) == (f[6] == "")]
    out.add("#1 valid, #4 verdict and #3 reason agree on every accounting-decidable row",
            len(agree) == len(found) == len(judged) > 0,
            f"{len(agree)}/{len(found)}; skipped identity reasons "
            f"{sorted(set(z.reason) - set(judged.reason))}")
    codes = {(f[0], f[1], f[2], f[3], bool(f[4]), f[5], f[6]) for f in found if f[0] != "ok"}
    ok = all(EXPECTED[c[0]] == c[5:] for c in codes)
    probe = {c for c in codes if c[1:4] == (0, 9, (4, 0, 0))}
    out.add("(0,9,[4,0,0]) rejected by #1, #4 and #3; technical => technical_out/review",
            ok and probe == {
                ("outs_exceed_departures", 0, 9, (4, 0, 0), False, ("excess_outs",),
                 "conservation"),
                ("technical_out", 0, 9, (4, 0, 0), True, ("technical_review",), "conservation"),
            }, sorted(codes))
    tech = z[z.script.eq("HT") & z.s.eq(1) & z["item"].eq(9)]
    out.add("ordinary technical out (1,9,[4,0,0]) accepted by all three",
            len(tech) == 3 and tech.valid.all() and tech.technical.all()
            and validate_assignment(1, 9, (4, 0, 0), 0, True) == ()
            and reason(1, 9, (4, 0, 0)) == "")
    diff = [
        (s, item, src, k) for s, item in itertools.product(range(24), range(125))
        for src in itertools.product(range(5), repeat=3) for k in (0, 1)
        if (validate_assignment(s, item, src, k) == ()) != (reason(s, item, src, k) == "")
    ]
    out.add("#4 and #3 agree on every complete tuple with kunnari 0 and 1",
            not diff, diff[:5])
    pre = prefilter(rows)
    out.add("#4 prefilter: no potential false exclusions",
            pre["potential_false_exclusions"] == 0 and pre["accepted"] == rows.valid.sum(),
            pre["excluded_verdicts"])
    # Negative control: hand-accepting the disputed rows must be caught by #3 and #4.
    edited = rows.copy()
    bad = z.reason.isin(["kunnari_unverified", "kunnari_contradicted", "runs_exceed_departures"])
    edited.loc[bad.to_numpy(), SOURCES] = z.loc[bad, RAW].to_numpy()
    edited.loc[bad.to_numpy(), "valid"] = True
    try:
        fit_lookup(edited, EVAL)
        raised = False
    except ValueError:
        raised = True
    out.add("negative control: hand-edited validity flags are rejected by #3 and #4",
            bad.sum() > 0 and raised and audit(edited)["valid_exception_rows"] == bad.sum())
    packed = pack_sources(rows[rows.valid])
    out.add("#4 pack_sources int8",
            packed.dtype == np.int8 and packed.shape == (rows.valid.sum(), 3))
    table = pd.Series([f"{f[0]} -> {'+'.join(f[5])} / {f[6]}" for f in found if f[0] != "ok"])
    ctx["notes"].append(f"rejections #1 -> #4 / #3: {table.value_counts().to_dict()}")


def stage_lookup(ctx, out):
    from .movement_model import diagnostics, evaluate, fit_lookup
    from .movement_rows import build_rows

    rows, labels = ctx["rows"], ctx["labels"]
    lookup = fit_lookup(rows, EVAL)
    ctx["lookup"] = lookup
    out.add("lookup follows the shared contract", not check_lookup(lookup), check_lookup(lookup))
    need = {(0, 1), (1, 10), (10, 20), (20, 24), (4, 26), (3, 13)}
    out.add("supported keys present", need <= set(lookup), sorted(need - set(lookup)))
    src, cdf = lookup.get((3, 13), (np.zeros((0, 3)), np.zeros(0)))
    out.add("ambiguous (3,13) keeps both assignments",
            src.tolist() == [[4, 0, 2], [4, 0, 1]] and np.allclose(cdf, [2 / 3, 1]),
            [src.tolist(), cdf.tolist()])
    got = {k: (lookup[k][0].tolist(), lookup[k][1].tolist()) for k in KKEYS if k in lookup}
    out.add("learned kunnari keys hold only the batter on third",
            got == {k: ([[0, 0, 4]], [1.0]) for k in KKEYS}, got)
    after = {(4, 12), (4, 33), (12, 20), (12, 41), (12, 24), (8, 24), (16, 24), (20, 24)}
    out.add("plays after the kunnari supported", after <= set(lookup), sorted(after - set(lookup)))
    d = diagnostics(rows, EVAL).set_index(["s", "item"])
    past = labels[labels.year < EVAL]
    k29 = past[past.s.eq(0) & past["item"].eq(29)]
    expect = (int(k29.valid.sum()), int(k29.evidence.isin(["unaligned", "contradicted"]).sum()))
    seen = tuple(int(d.loc[(0, 29), c]) for c in ["train_kunnari", "train_evidence"])
    out.add("#3 diagnostics: (0,29) support from verified rows, disputed rows counted apart",
            seen == expect and expect[0] >= 5 and expect[1] > 0
            and d.loc[(0, 29), "train"] == expect[0], dict(zip(["kunnari", "disputed"], seen)))
    old = fit_lookup(ctx["old"], EVAL)
    out.add("positive control: without the kunnari credit the keys fall back",
            not set(KKEYS) & set(old) and set(old) <= set(lookup))
    ctx["old_lookup"] = old
    out.add("sparse (0,2) and unseen (1,6) left to the fallback",
            (0, 2) not in lookup and (1, 6) not in lookup
            and d.status.get((0, 2)) == "sparse" and d.status.get((1, 6)) == "unseen")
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
    noisy.loc[late, "kunnari"] = rng.integers(0, 2, late.sum()).astype(np.int8)
    out.add("evaluation labels and evidence cannot reach the lookup",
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
    from .movement_chains import compare, evaluate, summarize, track
    from .movement_model import audit, fit_lookup

    rows, lookup = ctx["rows"], ctx["lookup"]
    late = rows[rows.year == EVAL]
    rec, exc, steps = track(late, lookup, 42)
    h1 = rec[(rec["base"] == 3) & (rec.s == 10) & (rec["item"] == 20)]
    out.add("chains: sampled path carries the H1 runner to third",
            len(h1) == GAMES and h1.sampled.eq(h1.truth).all() and h1.next_owners.eq(-1).all())
    third = rec[rec["base"].eq(3)].set_index(["s", "item"]).sort_index()
    k = third.loc[[x for x in KKEYS if x in third.index]]
    held = third.loc[[x for x in [(4, 12), (12, 20)] if x in third.index]]
    held = held[held.depth.eq(1)]
    out.add("chains: kunnari batter tracked on third, then through the next play",
            len(k) == 2 * len(KKEYS) * GAMES and k.sampled.eq(k.truth).all()
            and k.depth.eq(0).all() and k.next_owners.eq(-1).all()
            and len(held) == 3 * GAMES and held.sampled.eq(held.truth).all())
    why = set(exc.reason)
    out.add("chains: disputed evidence censors truth",
            {f"invalid:{r}" for r in ["kunnari_unverified", "kunnari_contradicted",
                                      "runs_exceed_departures", "technical_out"]} <= why,
            sorted(why))
    unseen = steps[(steps.s == 1) & (steps["item"] == 6)]
    out.add("chains: unseen (1,6) is not covered", len(unseen) == 1 and not unseen.covered.any())
    audited = track(late, lookup, 42, audit_fn=audit)[0]
    out.add("chains: #3 audit censors no accepted row", audited.equals(rec))
    table = summarize(rec)
    a = table[(table["base"] == "all") & (table.depth == "all")].set_index("method")
    out.add("chains: sampled knows more runners than next_owners",
            a.loc["sampled", "known"] > a.loc["next_owners", "known"],
            a[["eligible", "known", "correct", "wrong"]].to_dict("index"))
    other = track(ctx["swapped"][ctx["swapped"].year == EVAL], lookup, 42)[0]
    out.add("chains: estimates ignore evaluation labels",
            other.sampled.equals(rec.sampled) and not other.truth.equals(rec.truth))
    old = ctx["old"]
    before = track(old[old.year == EVAL], ctx["old_lookup"], 42)[0]
    cmp, _ = compare(before, rec)
    c = cmp[cmp.method.eq("sampled") & cmp.depth.eq("all")].set_index("base")
    out.add("chains compare: the kunnari credit adds third-base units and removes none",
            c.loc["3", "after_only"] > 0 and c.loc["all", "before_only"] == 0,
            c[["common", "before_only", "after_only", "before_correct", "after_correct"]]
            .to_dict("index"))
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


def kunnari_halves(compiled, old, seeds=40):
    """Problems in the compiled kunnari halves; empty means every check held.

    With the learned lookup the next batter sees the hitter on third (matchup -50 keeps him
    there), runs equal the kunnari item's runs and no fallback is used. Zero effects give the
    same runs and slot totals with and without tracking. Without the credit (old) the owner
    is unknown.
    """
    from .conditional import identity_key

    out = []
    zero = np.zeros((3, 12, 13))
    for moves, split, hitter, nxt, runs in KCASES:
        base = deterministic(moves, split)
        tilt = zero.copy()
        tilt[2, nxt, hitter] = -50.0
        free = 0
        for seed in range(seeds):
            key = identity_key(seed, 0)
            r, t = half(base, tilt, compiled, key, seed)
            r1, t1 = half(base, zero, compiled, key, seed)
            r0, t0 = half(base, zero, None, 0, seed)
            r2, t2 = half(base, tilt, old, key, seed)
            if r != runs or t[nxt, 120:122].tolist() != [1, 1] or t[:, 132].sum():
                out.append(f"{moves} seed {seed}: runs {r}, owner {t[nxt, 120:122]}, "
                           f"fallback {t[:, 132].sum()}")
            if r1 != r0 or r0 not in (runs, runs + 1) or not np.array_equal(t1[:, :116],
                                                                            t0[:, :116]):
                out.append(f"{moves} seed {seed}: zero effects changed the half")
            if t2[nxt, 120:122].tolist() != [1, 0] or not t2[:, 132].sum():
                out.append(f"{moves} seed {seed}: fallback lookup knew the owner")
            free += r0 - runs
        if not 0 < free < seeds:
            out.append(f"{moves}: the runner on third never or always scored ({free})")
    return out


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
    index, src, _ = compiled
    held = [src[index[k][0]].tolist() for k in KKEYS if index[k][1] == 1]
    out.add("compiled table holds the learned kunnari rows", held == [[0, 0, 4]] * len(KKEYS))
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
    out.add("engine: kunnari keeps the hitter on third", all(
        owners(compiled, s, i, [3, 5, 12]) == (True, [12, 12, 6]) for s, i in KKEYS)
        and fallback(1, 54, [3, 12, 12]) == [12, 12, 12])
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
    base = deterministic({0: 1, 1: 10, 10: 20, 16: 24}, {20: (24, 41)})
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
    problems = kunnari_halves(compiled, compile_lookup(ctx["old_lookup"]))
    out.add("engine kunnari halves: learned owner on third, no duplicate score, zero-effect "
            "identical", not problems, problems[:3])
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
    from .joint_advance import COLUMNS, adapt, common, funnel
    from .joint_advance import reasons as eligibility
    from .runner_outcomes import link, outcomes

    states, plays, labels = ctx["states"], ctx["plays"], ctx["labels"]
    records = outcomes(plays)
    first = plays.sort_values("sequence").drop_duplicates(KEYS)
    starts = int(first[[f"{b}_before" for b in BASES]].notna().to_numpy().sum())
    out.add("#6 one record per starting runner",
            len(records) == starts and not records.duplicated(KEYS + ["origin"]).any())
    new = ["marker", "kunnari", "evidence", "batters", "labels"]
    out.add("#6 round-two columns", set(new) <= set(records), sorted(set(new) - set(records)))
    linked = link(records, states)
    out.add("#6 link joins every record", linked.linked.all())
    z = linked.merge(labels[KEYS + ["script", "reason"]].rename(columns={"reason": "row"}),
                     on=KEYS)
    score = z[z.script.str.startswith("HK") & z.kunnari.eq(1)]
    runs = states.set_index(KEYS).runs
    scored = score.groupby(KEYS).resolution.apply(lambda x: int(x.eq("score").sum()))
    out.add("#6 no duplicate score: runner scores + kunnari = runs on kunnari plays",
            len(scored) == 2 * 2 * GAMES * 3
            and (scored + 1).eq(runs.reindex(scored.index)).all())
    play = z[z.script.eq("HKC") & z.row.eq("kunnari_contradicted")]
    contra = play[play.resolution.ne("out")]
    changed = z[z.script.eq("HB") & z.row.eq("batter_conflict")]
    out.add("#6 contradicted kunnari and batter changes quarantined, own outs stand",
            len(play) == 2 * len(contra) == 2 * 3 and contra.reason.eq("kunnari_contradicted").all()
            and len(changed) == 3 and changed.reason.eq("batter_changed").all()
            and contra.quarantined.all() and changed.quarantined.all()
            and changed.batters.eq(2).all())
    frame, exclusions = adapt(linked)
    kept = exclusions[exclusions.reason == "kept"].n.sum()
    out.add("#7 adapt schema", list(frame.columns[: len(COLUMNS)]) == COLUMNS
            and frame.outcome.isin([0, 1]).all() and kept == len(frame) > 0,
            exclusions.groupby("reason").n.sum().to_dict())
    why = z[KEYS + ["origin", "script", "kunnari", "resolution"]].merge(
        eligibility(linked), on=KEYS + ["origin"])
    alongside = why[why.script.str.startswith("HK3") & why.kunnari.eq(1)]
    moved = why.merge(changed[KEYS + ["origin"]], on=KEYS + ["origin"])
    out.add("#7 keeps the verified kunnari scorer and excludes batter_changed",
            len(alongside) == 2 * GAMES * 3 and alongside.resolution.eq("score").all()
            and alongside.reason.eq("kept").all() and moved.reason.eq("quarantined").all()
            and len(moved) == 3)
    f = funnel(linked)
    steps = f[f.sequential.notna() & ~f.step.isin(["total", "kept"])]
    total = f[f.step.eq("total")].set_index(["year", "origin"]).sequential
    kept_ = f[f.step.eq("kept")].set_index(["year", "origin"]).sequential
    summed = steps.groupby(["year", "origin"]).sequential.sum() + kept_
    contradicted = f[f.step.eq("evidence:contradicted")].overlapping.sum()
    out.add("#7 funnel sums to total and reports contradicted evidence",
            summed.reindex(total.index).eq(total).all() and contradicted == len(play),
            f[f.step.eq("kept")].sequential.sum())
    same, report = common(frame, frame)
    out.add("#7 common rows with itself", same.equals(frame)
            and report.common.sum() == len(frame) and not report.only_other.any())


def stage_skips(ctx, out):
    from .batter_conflicts import batter_conflicts
    from .movement_chains import compare, matched, track
    from .movement_checks import audit, prefilter, validate_assignment
    from .movement_model import diagnostics, fit_lookup, reason
    from .movement_rows import build_rows, recoveries, trailing_skips
    from .runner_tracking import compile_lookup, fold_lookup

    states, plays, labels, twin = skipped(ctx)
    expect = scripted(plays, twin)
    marked = trailing_skips(plays)
    out.add("#1 trailing_skips marks exactly the scripted skip records",
            marked.index.equals(plays.index) and marked.eq(expect).all()
            and reference_skips(plays).eq(expect).all(),
            dict(marked=int(marked.sum()), scripted=int(expect.sum())))
    rows, raw = build_rows(states, plays), build_rows(states, plays, normalize=False)
    clean = build_rows(states, twin)
    problems = check_rows(rows) + check_rows(raw)
    out.add("normalized and raw rows follow the shared contract", not problems, problems)
    z = rows.merge(labels, on=KEYS, suffixes=("", "_expected"), validate="1:1")
    r = raw.merge(labels, on=KEYS, suffixes=("", "_expected"), validate="1:1")
    ok = len(z) == len(r) == len(labels) == len(rows)
    for c in ["s", "item", *SOURCES, "valid", "reason", "kunnari", "evidence"]:
        ok &= z[c].eq(z[c + "_expected"]).all()
    ok &= z.skips.eq(z.trimmed).all() and z.normalized.eq(z.trimmed.gt(0)).all()
    ok &= r.reason.eq(r.raw_reason).all() and r.skips.eq(0).all() and not r.normalized.any()
    out.add("#1 reasons as scripted: normalized rows recovered, raw rows batter_conflict", ok,
            z[z.normalized | z.reason.eq(CONFLICT)].groupby(["script", "reason"]).size()
            .to_dict())
    cols = [c for c in rows.columns if c not in ("skips", "normalized")]
    out.add("#1 normalized rows equal the rows of the same replay without the skip records",
            rows[cols].equals(clean[cols]) and not clean.normalized.any())
    k = z[z.script.eq("SK3") & z.kunnari.eq(1)]
    m = z[z.script.eq("SK1") & z.normalized]
    out.add("#1 active batter's movement and kunnari credit kept, normalized=True",
            len(k) == 3 and k.valid.all() and k.normalized.all() and k.skips.eq(2).all()
            and (k[SOURCES].to_numpy() == [0, 0, 4]).all() and set(k["item"]) == {29}
            and len(m) == 6 and m.valid.all() and set(map(tuple, m[SOURCES].to_numpy()))
            == {(4, 0, 0), (0, 1, 0)} and r[r.script.isin(TRIMMED) & r.trimmed.gt(0)]
            .reason.eq(CONFLICT).all())
    rec = recoveries(raw, rows)
    gained = int(rec[rec.recovered].n.sum())
    want = int((labels.trimmed.gt(0) & labels.reason.eq("ok")).sum())
    moved = raw.reason.ne(rows.reason)
    out.add("#1 recoveries: only normalized rows change, none leaves ok",
            gained == want > 0 and not (raw.valid & ~rows.valid).any()
            and (~moved | rows.normalized).all() and rec.n.sum() == rows.normalized.sum(),
            rec[["before", "after", "recovered", "n"]].to_dict("records"))
    d = batter_conflicts(rows, states, plays).merge(labels[KEYS + ["script"]], on=KEYS)
    left = int((labels.trimmed.gt(0) & labels.reason.ne("ok")).sum())
    res = d.resolution.value_counts().to_dict()
    out.add("#1 batter_conflicts: recovered, normalized_invalid, genuine changes stay conflict",
            res == {"recovered": want, "normalized_invalid": left,
                    "conflict": int(labels.reason.eq(CONFLICT).sum())}
            and d[d.script.isin(GENUINE)].resolution.eq("conflict").all(), res)
    a, pre = audit(rows), prefilter(rows)
    back = rows[rows.normalized & rows.valid]
    bad = [t for t in back.itertuples(index=False)
           if validate_assignment(t.s, t.item, (t.src1, t.src2, t.src3), t.kunnari, t.technical)
           != () or reason(t.s, t.item, (t.src1, t.src2, t.src3), t.kunnari) != ""]
    out.add("#4/#3: recovered rows legal with their own evidence, no impossible valid row",
            not bad and len(back) == want and a["valid_impossible_rows"] == 0
            and a["valid_exception_rows"] == 0 and a["valid_unresolved_rows"] == 0
            and pre["potential_false_exclusions"] == 0 and pre["accepted"] == rows.valid.sum(),
            dict(recovered=len(back), rejected=len(bad)))
    lookup, before = fit_lookup(rows, EVAL), fit_lookup(raw, EVAL)
    out.add("#3 lookup from normalized rows equals the lookup without the skip records",
            not check_lookup(lookup) and same_lookup(lookup, fit_lookup(clean, EVAL)))
    d1, d0 = (diagnostics(x, EVAL).set_index(["s", "item"]) for x in (rows, raw))
    diff = (d1.train - d0.train.reindex(d1.index, fill_value=0))
    kdiff = (d1.train_kunnari - d0.train_kunnari.reindex(d1.index, fill_value=0))
    past = rows.valid & ~raw.valid & (rows.year < EVAL)
    gain = rows[past].groupby(["s", "item"]).size()
    kgain = rows[past & rows.kunnari.eq(1)].groupby(["s", "item"]).size()
    out.add("#3 support grows by exactly the recovered training rows, kunnari included",
            diff[diff != 0].to_dict() == gain.to_dict()
            and kdiff[kdiff != 0].to_dict() == kgain.to_dict() == {(0, 29): 2},
            {str(key): int(n) for key, n in gain.items()})
    late = rows[rows.year == EVAL]
    tracked = track(late, lookup, 42)[0]
    twin_tracked = track(clean[clean.year == EVAL], fit_lookup(clean, EVAL), 42)[0]
    out.add("#5 tracking normalized rows equals tracking without the skip records",
            tracked.equals(twin_tracked))
    cmp, _ = compare(track(raw[raw.year == EVAL], before, 42)[0], tracked)
    c = cmp[cmp.method.eq("sampled") & cmp.depth.eq("all")].set_index("base")
    out.add("#5 compare raw -> normalized: units gained, none lost",
            c.loc["all", "after_only"] > 0 and c.loc["all", "before_only"] == 0,
            c.loc["all", ["common", "before_only", "after_only"]].to_dict())
    flows, units = matched(raw, rows, [42, 43], years=[EVAL], min_support=5,
                           draws=("row", "appearance"), fit=fit_lookup)
    roots = units.root.value_counts().to_dict() if len(units) else {}
    common = flows[flows.seed.eq("pooled") & flows.year.eq("all") & flows["base"].eq("all")]
    out.add("#5 matched seeds raw -> normalized: no sample-only divergence",
            "sample" not in roots and len(common) == 2, dict(roots=roots, common=common.set_index(
                "draws").common.to_dict()))
    compiled = compile_lookup(lookup)
    n, folded = fold_lookup(rows, EVAL)
    old = fit_lookup(build_rows(states, plays, credit=False), EVAL)
    problems = check_compiled(compiled, lookup) + kunnari_halves(
        compiled, compile_lookup(old), seeds=10)
    p = plays.groupby(HALF).runs_added.sum()
    runs = rows.groupby(HALF)["item"].apply(lambda x: (x // 25).sum())
    out.add("#2 compiled normalized lookup: kunnari owner on third, no duplicate score",
            not problems and n == len(lookup) and runs.sort_index().equals(p.sort_index())
            and all(np.array_equal(x, y) for x, y in zip(folded, compiled)), problems[:3])
    ctx["notes"].append(
        f"trailing skips #1 raw -> normalized: rows {len(rows)}, valid {int(raw.valid.sum())}"
        f" -> {int(rows.valid.sum())}, batter_conflict {int(raw.reason.eq(CONFLICT).sum())} -> "
        f"{int(rows.reason.eq(CONFLICT).sum())}, normalized rows {int(rows.normalized.sum())}, "
        f"trimmed plays {int(marked.sum())}, resolutions {res}, #3 keys {len(before)} -> "
        f"{len(lookup)}, #5 sampled units {int(c.loc['all', 'before_eligible'])} -> "
        f"{int(c.loc['all', 'after_eligible'])}"
    )


def stage_skip_events(ctx, out, seeds=20):
    from .joint_advance import KNOWN, adapt, reasons, shifts, summary
    from .movement_rows import trailing_skips as rows_skips
    from .runner_outcomes import link, outcomes, skip_changes
    from .runner_outcomes import trailing_skips as outcome_skips

    states, plays, labels, twin = skipped(ctx)
    expect = scripted(plays, twin)
    a, b = rows_skips(plays), outcome_skips(plays)
    out.add("#1 and #6 trailing_skips mark the same scripted plays",
            a.equals(b) and a.eq(expect).all(), int(a.sum()))
    order = np.random.default_rng(seeds).permutation(len(plays))
    shuffled = plays.iloc[order].set_axis(pd.Index(order * 3 + 11))
    got = [f(shuffled) for f in (rows_skips, outcome_skips)]
    ok = all(g.index.equals(shuffled.index) and np.array_equal(g.to_numpy(),
                                                               expect.to_numpy()[order])
             for g in got)
    marked, differ, edits = 0, 0, 0
    for seed in range(seeds):
        p, n = perturb(plays, np.random.default_rng(seed))
        x, y, ref = rows_skips(p), outcome_skips(p), reference_skips(p)
        differ += int((x != y).sum() + (x != ref).sum())
        differ += not (x.index.equals(p.index) and y.index.equals(p.index))
        marked += int(x.sum())
        edits += n
    out.add("#1 = #6 = plain rule on shuffled and randomly perturbed inputs",
            ok and differ == 0 and 0 < marked < seeds * expect.sum(),
            dict(seeds=seeds, edits=edits, marked=marked, unperturbed=int(expect.sum()) * seeds))
    rec, raw, clean = outcomes(plays), outcomes(plays, normalize=False), outcomes(twin)
    cols = [c for c in rec.columns if c not in ("skips", "normalized")]
    out.add("#6 out, wound, hold, advance and score labels identical without the skip records",
            rec[cols].equals(clean[cols]) and not clean.normalized.any(),
            rec[rec.normalized].resolution.value_counts().to_dict())
    tag = labels[KEYS + ["script", "trimmed", "reason"]].rename(columns={"reason": "row"})
    t, tr, tc = (x.merge(tag, on=KEYS, validate="m:1") for x in (rec, raw, clean))
    norm, before = t[t.trimmed.gt(0)], tr[tr.trimmed.gt(0)]
    genuine = [x[x.row.eq(CONFLICT)] for x in (t, tr, tc)]
    out.add("#6 skips per record; raw run batter_changed; genuine changes stay batter_changed",
            t.skips.eq(t.trimmed).all() and t.normalized.eq(t.trimmed.gt(0)).all()
            and len(norm) > 0 and not norm.quarantined.any()
            and before.reason.eq("batter_changed").all() and before.quarantined.all()
            and all(len(g) == len(genuine[0]) > 0 and g.reason.eq("batter_changed").all()
                    and g.quarantined.all() for g in genuine)
            and set(genuine[0].script) == set(GENUINE) | {"HB"},
            dict(normalized=len(norm), genuine=len(genuine[0])))
    linked, linked_raw, linked_clean = (link(x, states) for x in (rec, raw, clean))
    frame, _ = adapt(linked)
    frame_raw, _ = adapt(linked_raw)
    why = reasons(linked).merge(tag, on=KEYS)
    why_raw = reasons(linked_raw).merge(tag, on=KEYS)
    kept = why[why.trimmed.gt(0) & why.reason.eq("kept")]
    s = shifts(linked, linked_raw)
    status = summary(s, by=["status", "normalized"]).set_index(["status", "normalized"]).n
    gained = s[s.status.eq("gained")]
    out.add("#7 keeps the recovered records (gained, normalized) and loses none",
            frame.equals(adapt(linked_clean)[0]) and len(kept) > 0
            and len(frame) - len(frame_raw) == len(kept) == gained.n.sum()
            and gained.normalized.all() and s[s.status.eq("lost")].n.sum() == 0
            and why_raw.merge(kept[KEYS + ["origin"]], on=KEYS + ["origin"])
            .reason.eq("quarantined").all(), {str(k): int(v) for k, v in status.items()})
    gq = [w[w.row.eq(CONFLICT)].reason for w in (why, why_raw)]
    out.add("#7 genuine batter changes stay quarantined; skips and normalized are known columns",
            all(g.eq("quarantined").all() and len(g) for g in gq)
            and {"skips", "normalized"} <= KNOWN)
    changes = skip_changes(linked_raw, linked)
    out.add("#6 skip_changes counts every normalized record",
            changes[changes.normalized.astype(bool)].n.sum() == len(norm),
            changes.groupby(["resolution_raw", "resolution"]).n.sum().to_dict())
    ctx["notes"].append(
        f"trailing skips #6 raw -> normalized: records {len(rec)}, batter_changed "
        f"{int(raw.reason.eq('batter_changed').sum())} -> "
        f"{int(rec.reason.eq('batter_changed').sum())}, quarantined {int(raw.quarantined.sum())}"
        f" -> {int(rec.quarantined.sum())}, normalized records {len(norm)}; #7 kept "
        f"{len(frame_raw)} -> {len(frame)}, shifts {s.groupby('status').n.sum().to_dict()}; "
        f"parity {seeds} perturbed seeds, {edits} edits, {marked} plays marked by both"
    )


STAGES = [
    ("extract #1", stage_extract),
    ("audit #4/#3", stage_audit),
    ("lookup #3", stage_lookup),
    ("chains #5", stage_chains),
    ("simulator #2", stage_simulator),
    ("skips #1->#2", stage_skips),
]
EVENT_STAGES = [("events #6->#7", stage_events), ("skips #6->#7", stage_skip_events)]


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
    stages = STAGES + (EVENT_STAGES if args.events else [])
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
