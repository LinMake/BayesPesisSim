"""Private appearance preparation and aggregate two-out destination reports."""
import numpy as np
import pandas as pd

from .rotation_exposure import KEY, trace

PANEL = ["source", "draw", "game_id", "year"]
CONTEXT = ["year", "run_band", "margin", "left", "joker"]
FLAGS = ["stop", "winning_code", "terminal_code", "out_threshold", "exhausted",
         "conflict", "unknown", "confirmed", "nonwinning", "quarantined"]
ORIGINS = [17, 19, 23]


def _integers(v, low=None):
    x = pd.to_numeric(v, errors="raise")
    if (x.isna().any() or not np.isfinite(x).all() or not x.eq(x.round()).all()
            or (low is not None and x.lt(low).any())):
        raise ValueError(f"Invalid {v.name}")
    return x.astype("int64")


def _manifest(fixtures):
    p = fixtures[PANEL].copy()
    if p.empty or p.source.isna().any() or p.source.astype(str).str.strip().eq("").any():
        raise ValueError("Missing fixture or source")
    p["source"] = p.source.astype(str)
    for k in PANEL[1:]:
        p[k] = _integers(p[k], 0 if k == "draw" else 1)
    p["stream"] = _integers(fixtures.stream, 0) if "stream" in fixtures else 0
    obs = p.source.eq("observed")
    if not obs.any() or obs.all() or p.loc[obs, ["stream", "draw"]].ne(0).any().any():
        raise ValueError("Require observed control once and model draws")
    if (p.duplicated(PANEL).any() or p.groupby("game_id").year.nunique().gt(1).any()
            or p.groupby(["source", "draw"]).stream.nunique().gt(1).any()
            or p.groupby(["source", "draw"]).size().ne(p.game_id.nunique()).any()):
        raise ValueError("Duplicate or unmatched fixture panel")
    return p.sort_values(PANEL).reset_index(drop=True)


def prepare(rows, fixtures, drop_game=None):
    """Return private anchor and fixture frames. Validate before symmetric exclusion."""
    panel = _manifest(fixtures)
    d = rows.copy().reset_index(drop=True)
    for k in ["inning", "turn", "margin"]:
        d[k] = _integers(d[k])
    if not (d.inning.eq(3) & d.turn.eq(1)).all():
        raise ValueError("Supply fourth replies only")
    if d.empty:
        t = pd.DataFrame(columns=KEY + ["year", "s", "runs", "slot", "left", "made",
                                         "outs", "continued", "end", "exhaustion", "quarantined"])
    else:
        t = trace(d)
    t["margin"] = d.margin
    win = pd.to_numeric(d.get("verified_win", pd.Series(np.nan, index=d.index)), errors="raise")
    if not (win.isna() | win.isin([0, 1])).all():
        raise ValueError("Invalid verified_win")
    t["verified"] = win.astype(float)
    t = t.merge(panel, on=PANEL, how="left", validate="many_to_one")
    if t.stream.isna().any():
        raise ValueError("Appearance outside manifest")
    panel = panel.merge(t[PANEL].drop_duplicates().assign(reply=1), how="left", on=PANEL)
    panel["reply"] = panel.reply.fillna(0).astype(int)
    if drop_game is not None:
        if drop_game not in set(panel.game_id) or panel.game_id.nunique() == 1:
            raise ValueError("Invalid fixture exclusion")
        panel = panel[panel.game_id.ne(drop_game)]
        t = t[t.game_id.ne(drop_game)]
    t = t.sort_values(KEY).reset_index(drop=True)
    groups = t.groupby(KEY[:-1], sort=False)
    if not t.empty and not (t.margin - t.prior).eq(groups.margin.transform("first")).all():
        raise ValueError("Inconsistent pre-play margin")
    keep = t.s.isin(ORIGINS)
    a = t.loc[keep, PANEL + ["stream", "s", "margin", "left", "quarantined"]].copy()
    a["next_state"] = groups.s.shift(-1)[keep]
    a["next_bad"] = groups.quarantined.shift(-1)[keep].eq(True)
    u = t[keep]
    a["run_band"] = u.runs.clip(upper=2)
    a["joker"] = u.slot.ge(10)
    a["stop"] = a.next_state.isna()
    a["winning_code"] = a.stop & u.end.eq("winning_turn")
    a["terminal_code"] = a.stop & u.end.isin(["three_outs", "too_many_outs"])
    a["out_threshold"] = (u.outs + u.made).ge(3)
    a["exhausted"] = u.exhaustion.eq(True)
    possible = a.stop & u.margin.le(0) & (u.margin + u.runs).gt(0)
    a["conflict"] = ((u.verified.eq(1) & ~possible) |
                     (a.winning_code & (u.verified.eq(0) | ~possible)))
    a["confirmed"] = possible & u.verified.eq(1)
    a["nonwinning"] = ~a.conflict & (~a.stop | u.verified.eq(0))
    a["unknown"] = ~(a.confirmed | a.nonwinning | a.conflict)
    a["destination"] = np.select(
        [~a.stop, a.confirmed, a.terminal_code, a.exhausted],
        ["live", "winning", "terminal_code_only", "exhaustion"], "unresolved")
    live = ~a.stop
    a.loc[live, "destination"] = "state_" + a.loc[live, "next_state"].astype(int).astype(str)
    return a.reset_index(drop=True), panel.reset_index(drop=True)


def samples(anchors):
    """Keep excluded successors distinct even when the origin remains eligible."""
    for mode in ("raw", "eligible"):
        x = anchors.copy() if mode == "raw" else anchors[anchors.quarantined.eq(False)].copy()
        if mode == "eligible":
            x.loc[x.next_bad, "destination"] = "excluded"
        yield mode, "full", x
        yield mode, "nonwinning", x[x.nonwinning]


def destinations(anchors, panel):
    """Return counts by context, totals including empty origins, and coverage."""
    tables, ledger = [], []
    for year in [*sorted(panel.year.unique()), "all"]:
        p = panel if year == "all" else panel[panel.year.eq(year)]
        coverage = p.groupby("source").agg(draws=("draw", "nunique"), games=("game_id", "nunique"),
                                           game_draws=("draw", "size"), with_reply=("reply", "sum"))
        coverage["no_reply"] = coverage.game_draws - coverage.with_reply
        ledger.append(coverage.reset_index().assign(year=year))
        grid = coverage.reset_index()[["source", "draws"]].merge(
            pd.DataFrame({"s": ORIGINS}), how="cross")
        for mode, sample, x in samples(anchors if year == "all" else anchors[anchors.year.eq(year)]):
            for level in ("total", "context"):
                keys = ["source", "s"] + (CONTEXT[1:] if level == "context" else [])
                grouped = x.groupby(keys + ["destination"], observed=True)
                z = grouped[FLAGS].sum(numeric_only=False).join(grouped.size().rename("count"))
                z = z.reset_index()
                if level == "total":
                    z = grid.merge(z, how="left", on=keys)
                else:
                    z = z.join(coverage.draws, on="source")
                z[FLAGS + ["count"]] = z[FLAGS + ["count"]].astype(float).fillna(0).astype(int)
                z["origins"] = z.groupby(keys)["count"].transform("sum")
                z["rate"] = z["count"] / z.origins.replace(0, np.nan)
                for k in ["origins", "count"]:
                    z[k + "_per_draw"] = z[k] / z.draws
                tables.append(z.assign(year=year, mode=mode, sample=sample, level=level))
    out = pd.concat(tables, ignore_index=True)
    state = pd.to_numeric(out.destination.str.extract(r"^state_(\d+)$")[0])
    out["next_mask"], out["next_outs"] = state % 8, state // 8
    return out, pd.concat(ledger, ignore_index=True)
