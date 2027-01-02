"""Private, opt-in capture of the pinned #43 conditional replay."""
from functools import lru_cache
import hashlib
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from . import conditional, role_kernel_trace as roles

KEY = ["source", "year", "game_id", "draw", "period", "inning", "turn", "appearance"]
FIELDS = ["s", "slot", "j", "owner", "side", "item", "target_hit", "exhausted", "need"]
PIN = "cfc781026a6183a8f60790756adc2ea0997528dc6c138c45b6473966f72606cc"


def _insert(text, mark, replacement):
    if text.count(mark) != 1:
        raise ValueError("Unexpected conditional source layout")
    return text.replace(mark, replacement)


@lru_cache(None)
def _instrument():
    """Compile private copies. Only instrument the regulation call, never patch globals."""
    path = Path(conditional.__file__)
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Expected frozen #43 conditional.py")
    source = raw.decode("utf8")
    frame = dict(vars(conditional))

    def body(name):
        code = inspect.getsource(getattr(conditional, name).py_func)
        if code not in source:
            raise ValueError("Reload the pinned engine")
        return code[code.index("def " + name + "("):]

    turn = _insert(body("turn"), "def turn(", "def recorded_turn(buf, record, side,")
    marker = "        r = slot // 3\n"
    turn = _insert(turn, marker, marker + """        if record:
            buf[appearance, 0] = state
            buf[appearance, 1] = slot + 1
            buf[appearance, 2] = j
            buf[appearance, 3] = owners[0]
            buf[appearance, 4] = side
            buf[appearance, 8] = need
""")
    marker = "        if state == 24 or won or exhausted:"
    turn = _insert(turn, marker, """        if record:
            buf[appearance, 5] = item
            buf[appearance, 6] = int(won)
            buf[appearance, 7] = int(exhausted)
""" + marker)
    games = _insert(body("games"), "def games(", "def recorded_games(buffer,")
    games = _insert(games, "runs, cursor = turn(", """runs, cursor = recorded_turn(
                                buffer[k, rep, period], inning == 3 and half == 1, side,""")
    # Both bodies come exclusively from the hash-checked module, never from input data.
    exec(compile(turn + "\n" + games, "<role_context_capture>", "exec"), frame)
    frame["recorded_turn"] = njit(frame["recorded_turn"])
    return frame["recorded_turn"], njit(nogil=True)(frame["recorded_games"])


def _records(buffer, source, year, game_ids, draw_start, inputs):
    rows = []
    for k, rep, period, pos in np.argwhere(buffer[..., 0] >= 0):
        values = dict(zip(FIELDS, buffer[k, rep, period, pos].tolist()))
        rows.append(dict(values, source=source, year=year, game_id=game_ids[k],
                         draw=draw_start+rep, period=period, inning=3, turn=1, appearance=pos+1,
                         fixture_index=k))
    d = pd.DataFrame(rows, columns=KEY + FIELDS + ["fixture_index"])
    # These arrays are immutable throughout games. Recover inputs at the saved
    # pre-proposal indices, including owner 12 (the explicit unknown category).
    q, delta, skill = [], [], []
    for x in d.itertuples():
        i = (x.fixture_index, x.side)
        slot = x.slot - 1
        first = x.s == 17
        q.append(float(inputs["probs"][i][slot, 2]) if first else np.nan)
        delta.append(float(inputs["matchups"][i][0, slot, x.owner]) if first else np.nan)
        skill.append(inputs["skills"][i][slot, x.s].copy() if x.s in (17, 23) else None)
    d["q"], d["delta"], d["skill"] = q, delta, skill
    d["fallback"] = d.q.lt(0)
    d["unknown_owner"] = d.s.eq(17) & d.owner.eq(12)
    d["terminal"] = (d["item"] % 25).eq(24)
    d["stop"] = d.terminal | d.target_hit.eq(1) | d.exhausted.eq(1)
    return d.drop(columns="fixture_index")


def capture(source, year, game_ids, draw_start, *args, **kwargs):
    """Run one original conditional.games chunk, returning ((scores, slots), private rows)."""
    bound = inspect.signature(conditional.games.py_func).bind(*args, **kwargs)
    bound.apply_defaults()
    a = bound.arguments
    if (source not in roles.RULE or a["rule"] != roles.RULE[source] or a["target"] != 4
            or not a["paired"] or a["attempt"] or a["audit"] != 2 or a["skip_decided"]
            or a["pressure"] is not None or a["late"] is not None or a["tracking"] is None):
        raise ValueError("Expected paired #43 research path")
    ids = list(game_ids)
    n = len(ids)
    if (not n or n != len(set(ids)) or pd.isna(ids).any() or len(a["theta"]) != n
            or not isinstance(draw_start, (int, np.integer)) or draw_start < 0
            or year not in range(2023, 2027) or a["trials"] < 1):
        raise ValueError("Invalid fixture or draw metadata")
    for field, shape in [("skills", (n, 2, 12, 24, 125)), ("probs", (n, 2, 12, 6)),
                         ("matchups", (n, 2, 3, 12, 40)), ("choices", (n, 2, 192, 9, 3))]:
        if np.shape(a[field]) != shape:
            raise ValueError("Missing or invalid " + field)
    if (a["inning_policy"] is not None) != (source == "CleanClock"):
        raise ValueError("Unexpected inning policy")
    if source == "CleanClock" and a["inning_policy"][2].shape[0] != 150:
        raise ValueError("Missing CleanClock policy")
    buf = np.full((n, a["trials"], 2, 150, len(FIELDS)), -1, dtype=np.int64)
    result = _instrument()[1](buf, *bound.args)
    return result, _records(buf, source, year, ids, draw_start, a)


def reconcile(archive, captured=None):
    """Check all fourth reply rows, then return private 17/23 anchors only."""
    required = KEY + ["s", "slot"]
    for frame in [archive] + ([] if captured is None else [captured]):
        if (frame[required].isna().any().any() or frame.duplicated(KEY).any()
                or not frame.inning.eq(3).all() or not frame.turn.eq(1).all()
                or not frame.source.isin(roles.RULE).all()):
            raise ValueError("Invalid or duplicate reply keys")
        ordered = frame.sort_values(KEY)
        if not ordered.appearance.eq(ordered.groupby(KEY[:-1]).cumcount()+1).all():
            raise ValueError("Incomplete appearance sequence")
        if "item" in frame:
            items = pd.to_numeric(frame["item"], errors="raise")
            if not (items.between(0, 124) & items.eq(items.round())).fillna(False).all():
                raise ValueError("Invalid accepted item")
    if captured is None:
        x = archive[required].copy()
        for k in ["j", "q", "delta", "owner", "fallback", "target_hit", "exhausted", "stop"]:
            x[k] = np.nan
        x["skill"] = None
        x["item"] = archive["item"] if "item" in archive else np.nan
    else:
        cols = required + [k for k in ["item", "stop", "runs"] if k in archive]
        m = archive[cols].merge(captured, on=KEY, how="outer", indicator=True,
                                validate="one_to_one", suffixes=("_archive", ""))
        if not m._merge.eq("both").all():
            raise ValueError("Incomplete replay coverage")
        for k in ("s", "slot", "item", "stop"):
            if k + "_archive" in m and not m[k + "_archive"].eq(m[k]).fillna(False).all():
                raise ValueError("Replay mismatch in " + k)
        if "runs" in archive and not m.runs.eq(m["item"] // 25).fillna(False).all():
            raise ValueError("Replay mismatch in runs")
        x = captured.copy()
    x = x[x.s.isin([17, 23])].copy()
    x["item_checked"] = captured is not None and "item" in archive
    for k in ("j", "q", "delta", "owner", "skill", "item", "stop"):
        x[k+"_available"] = x[k].notna()
    return x


def diagnostics(fitted, anchors):
    """Return only grouped support and ratios of summed joint masses."""
    parts = []
    for x in anchors.itertuples():
        if x.source != fitted.model:
            raise ValueError("Wrong model")
        _, z = roles.trace(fitted, year=x.year, s=x.s, slot=x.slot, appearance=x.appearance,
                           j=x.j if x.j_available else None, q=x.q if x.q_available else None,
                           delta=x.delta if x.delta_available else None, skill=x.skill)
        cols = ["model", "year", "s", "slot_group", "role", "phase", "stage", "status"]
        z["fallback_count"] = int(x.q_available and x.q < 0)
        z["owner_unknown"] = int(x.s == 17 and x.owner_available and x.owner == 12)
        z["item_support"] = int(x.item_available)
        z["item_checked"] = int(x.item_checked)
        z["stop_support"] = int(x.stop_available)
        parts.append(z[cols + ["live", "empty_mass", "fallback_count", "owner_unknown",
                               "item_support", "item_checked", "stop_support"]])
    if not parts:
        return pd.DataFrame()
    g = pd.concat(parts, ignore_index=True).groupby(cols)
    out = g.sum(min_count=1)
    out["contexts"] = g.size()
    out["empty_given_live"] = out.empty_mass / out.live.replace(0, np.nan)
    return out.reset_index()
