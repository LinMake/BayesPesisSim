"""Read-only comparison of appearance boundaries, event summaries and drawn items."""
import argparse

import numpy as np
import pandas as pd

from .reply_destinations import PANEL, _integers, _manifest
from .rotation_exposure import KEY, trace

EVENT = ["before_mask", "after_mask", "before_outs", "after_outs",
         "event_runs", "event_made", "ambiguous"]
LIMITS = dict(before_mask=7, after_mask=7, before_outs=2, after_outs=5,
              event_runs=4, event_made=3, ambiguous=1, item=124)


def _attach(t, extra, fields):
    if extra is None:
        return t.assign(**{k: np.nan for k in fields})
    x = extra[KEY + fields].copy()
    if x[KEY].isna().any().any():
        raise ValueError("Missing evidence key")
    x["source"] = x.source.astype(str)
    for k in KEY[1:]:
        x[k] = _integers(x[k], 0)
    if x.duplicated(KEY).any() or not x.merge(t[KEY], how="left", indicator=True)._merge.eq("both").all():
        raise ValueError("Duplicate or unmatched evidence")
    for k in fields:
        x[k] = pd.to_numeric(x[k], errors="raise").astype(float)
        v = x[k].dropna()
        if not v.between(0, LIMITS[k]).all() or not v.eq(v.round()).all():
            raise ValueError(k)
    return t.merge(x, on=KEY, how="left", validate="one_to_one")


def prepare(rows, fixtures, events=None, items=None):
    """Return private anchor rows and the validated #40 panel. No file writes."""
    p = _manifest(fixtures)
    d = rows.reset_index(drop=True)
    if not (d.inning.eq(3) & d.turn.eq(1)).all():
        raise ValueError("Expected complete fourth replies only")
    if d.empty:
        if any(x is not None and len(x) for x in (events, items)):
            raise ValueError("Evidence without rows")
        return pd.DataFrame(), p
    t = trace(d)
    t["margin"] = _integers(d.margin)
    t = t.merge(p, on=PANEL, how="left", validate="many_to_one")
    if t.stream.isna().any():
        raise ValueError("Unmatched fixture")
    t = _attach(_attach(t, events, EVENT), items, ["item"]).sort_values(KEY)
    halves = t.groupby(KEY[:-1], sort=False)
    if not (t.margin - t.prior).eq(halves.margin.transform("first")).all():
        raise ValueError("Inconsistent margin")
    # Shift before selecting origins. Never bridge a quarantined appearance.
    t["next_state"] = halves.s.shift(-1)
    t["next_bad"] = halves.quarantined.shift(-1).eq(True)
    a = t[t.s.isin([17, 23])].copy()
    a["stop"] = a.next_state.isna()
    a["terminal_code"] = a.stop & a.end.isin(["three_outs", "too_many_outs"])
    a["winning_code"] = a.stop & a.end.eq("winning_turn")
    a["next_gap"] = halves.gap.shift(-1).loc[a.index].gt(0)
    a["next_unknown"] = halves.offset_unknown.shift(-1).loc[a.index].eq(True)
    a["joker"] = a.slot.gt(9)
    a["scoring"] = a.runs.gt(0)
    a["continuity_error"] = ~a.stop & (a.outs + a.made).ne(a.next_state // 8)
    mismatch = pd.Series(False, index=a.index)
    for k, expected in [("before_mask", a.s % 8), ("before_outs", a.outs),
                        ("event_runs", a.runs), ("event_made", a.made),
                        ("after_outs", a.outs + a.made), ("after_mask", a.next_state % 8)]:
        a[k + "_error"] = a[k].notna() & expected.notna() & a[k].ne(expected)
        mismatch |= a[k + "_error"]
    a["event_status"] = np.select(
        [a.ambiguous.eq(1), mismatch, a[EVENT].isna().any(axis=1)],
        ["ambiguous", "conflict", "unknown"], "aligned")
    dest = a["item"] % 25
    a["item_terminal"] = dest.eq(24)
    a["item_empty"] = dest.eq(16)
    a["item_status"] = np.select(
        [dest.isna(), (a["item"] // 25).ne(a.runs) |
         (~a.stop & dest.ne(a.next_state)), a.stop & dest.ne(24)],
        ["unknown", "conflict", "censored_live"], "aligned")
    # A nonterminal draw can still end a reply on target or exhaustion.
    a["conflict"] = (a.continuity_error | a.event_status.eq("conflict") |
                     a.item_status.eq("conflict"))
    a["aligned"] = ~a.conflict & (a.event_status.eq("aligned") | a.item_status.eq("aligned"))
    return a, p


def summarize(anchors, panel):
    """Aggregate annual and pooled counts. Use state_16 for #40 parity."""
    blocks = []
    for year in [*sorted(panel.year.unique()), "all"]:
        p = panel if year == "all" else panel[panel.year.eq(year)]
        grid = p.groupby("source").agg(games=("game_id", "nunique"), draws=("draw", "nunique"))
        grid = grid.reset_index().merge(pd.DataFrame({"s": [17, 23]}), how="cross")
        for mode in ("raw", "eligible"):
            a = anchors.copy()
            if not a.empty and year != "all":
                a = a[a.year.eq(year)].copy()
            if not a.empty and mode == "eligible":
                a = a[~a.quarantined].copy()
            keys = ["source", "s", "scoring", "joker", "destination", "event_status",
                    "item_status", "check"]
            flags = ["terminal_code", "winning_code", "item_terminal", "item_empty",
                     "quarantined", "continuity_error", "next_gap", "next_unknown"] + [k + "_error" for k in EVENT[:-1]]
            if a.empty:
                z = pd.DataFrame(columns=keys + flags + ["count"])
            else:
                excluded = a.next_bad & (mode == "eligible")
                a["destination"] = np.select(
                    [a.stop, excluded, a.next_state.eq(16)], ["stop", "excluded", "state_16"],
                    "other_live")
                a["check"] = np.select([a.conflict, a.aligned], ["conflict", "aligned"], "unknown")
                a["count"] = 1
                z = a.groupby(keys, as_index=False)[flags + ["count"]].sum()
            z = grid.merge(z, how="left", on=["source", "s"])
            for k in flags + ["count"]:
                z[k] = z[k].astype(float).fillna(0).astype(int)
            z["per_draw"] = z["count"] / z.draws
            blocks.append(z.assign(year=year, mode=mode))
    out = pd.concat(blocks, ignore_index=True)
    by = ["source", "year", "mode", "s", "scoring"]
    out["live"] = out["count"].where(out.destination.isin(["state_16", "other_live"]), 0)
    out["empty_count"] = out["count"].where(out.destination.eq("state_16"), 0)
    for k in ("live", "empty_count"):
        out[k] = out.groupby(by, dropna=False)[k].transform("sum")
    out["empty_given_live"] = out.empty_count / out.live.replace(0, np.nan)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows")
    parser.add_argument("fixtures")
    parser.add_argument("--events")
    parser.add_argument("--items")
    args = parser.parse_args()
    inputs = [pd.read_csv(x) if x else None for x in
              [args.rows, args.fixtures, args.events, args.items]]
    print(summarize(*prepare(*inputs)).to_csv(index=False), end="")
