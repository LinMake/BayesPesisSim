"""Private evidence alignment and partial identification of two-out continuations."""
import numpy as np
import pandas as pd

from .rotation_exposure import KEY, trace
from .reply_destinations import PANEL, ORIGINS, _integers, _manifest

STATUSES = ("win", "nonwin", "unknown", "conflict")
FLAGS = ["stop", "link", "other", "excluded", "possible", "terminal_code",
         "winning_code", "target_proxy", "missing", *STATUSES, "live",
         "ambiguous", "disputed_possible"]
GROUP = ["source", "stream", "draw", "game_id", "year", "s", "from19", "scored"]


def _align(t, evidence):
    if evidence is None:
        t["missing"] = t.stop
        t["certificate"] = "unknown"
        return t
    e = evidence[KEY + ["certificate"]].copy()
    if e.source.isna().any():
        raise ValueError("Missing evidence source")
    e["source"] = e.source.astype(str)
    for k in KEY[1:]:
        e[k] = _integers(e[k])
    e["certificate"] = e.certificate.fillna("unknown")
    if e.duplicated(KEY).any() or not e.certificate.isin(STATUSES).all():
        raise ValueError("Duplicate key or invalid certificate")
    finals = t.loc[t.stop, KEY]
    if not e.merge(finals, how="left", indicator=True)._merge.eq("both").all():
        raise ValueError("Evidence must match a final appearance exactly")
    t = t.merge(e, how="left", on=KEY, validate="one_to_one")
    t["missing"] = t.stop & t.certificate.isna()
    t["certificate"] = t.certificate.fillna("unknown")
    return t


def prepare(rows, fixtures, evidence=None):
    """Return private anchor flags and manifest. Only the separate table certifies."""
    panel = _manifest(fixtures)
    d = rows.reset_index(drop=True)
    if "verified_win" in d and d.verified_win.notna().any():
        raise ValueError("Move verified evidence to the separate certificate table")
    if not (d.inning.eq(3) & d.turn.eq(1)).all():
        raise ValueError("Only fourth-inning replies are supported")
    if d.empty:
        if evidence is not None and len(evidence):
            raise ValueError("Evidence without appearances")
        panel["reply"] = 0
        return pd.DataFrame(columns=GROUP + FLAGS + ["bad", "bad_next"]), panel
    t = trace(d)
    t["margin"] = _integers(d.margin)
    target = d.get("target_reached", pd.Series(np.nan, index=d.index))
    if not (target.isna() | target.isin([0, 1])).all():
        raise ValueError("Invalid target proxy")
    t["target_proxy"] = target.eq(1).fillna(False)
    t = t.merge(panel, how="left", on=PANEL, validate="many_to_one")
    if t.stream.isna().any():
        raise ValueError("Appearance outside manifest")
    panel = panel.merge(t[PANEL].drop_duplicates().assign(reply=1), how="left", on=PANEL)
    panel["reply"] = panel.reply.fillna(0).astype(int)
    t["stop"] = ~t.continued
    t = _align(t, evidence).sort_values(KEY).reset_index(drop=True)
    g = t.groupby(KEY[:-1], sort=False)
    if not (t.margin - t.prior).eq(g.margin.transform("first")).all():
        raise ValueError("Pre-play margin progression")
    t["from19"] = g.s.shift().eq(19)
    t["bad_next"] = g.quarantined.shift(-1).eq(True)
    t["link"] = g.s.shift(-1).eq(np.where(t.s.eq(17), 19, 23))
    a = t[t.s.isin(ORIGINS)].copy()
    a["bad"] = a.quarantined
    a["scored"] = a.runs.gt(0)
    a["live"] = ~a.stop
    a["other"] = a.live & ~a.link
    a["excluded"] = False
    a["possible"] = a.stop & a.margin.le(0) & (a.margin + a.runs).gt(0)
    a["winning_code"] = a.stop & a.end.eq("winning_turn")
    a["terminal_code"] = a.stop & a.end.isin(["three_outs", "too_many_outs"])
    a["conflict"] = (a.certificate.eq("conflict") |
                     (a.certificate.eq("win") & ~a.possible) |
                     (a.winning_code & (~a.possible | a.certificate.eq("nonwin"))))
    for status in ("win", "nonwin", "unknown"):
        a[status] = a.stop & ~a.conflict & a.certificate.eq(status)
    a["ambiguous"] = a.unknown & a.possible
    a["disputed_possible"] = a.conflict & a.possible
    return a[GROUP + FLAGS + ["bad", "bad_next"]], panel


def samples(anchors):
    """Emit raw and eligible views without skipping past a quarantined successor."""
    yield "raw", anchors
    a = anchors[anchors.bad.eq(False)].copy()
    a["excluded"] = a.bad_next.eq(True)
    for k in ("link", "other"):
        a[k] = a[k] & ~a.excluded
    yield "eligible", a


def bounds(hits, fixed, flexible):
    """Sharp lower and upper rates for fixed numerator and optional stop rows."""
    hits, fixed, flexible = np.broadcast_arrays(hits, fixed, flexible)
    if ((hits < 0) | (fixed < hits) | (flexible < 0)).any():
        raise ValueError("Invalid counts")
    high_n = fixed + flexible
    low_n = np.maximum(1, fixed)
    return tuple(np.divide(hits, n, out=np.full(n.shape, np.nan), where=high_n > 0)
                 for n in (high_n, low_n))
