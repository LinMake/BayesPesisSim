"""Aggregate consecutive two-out plays in fourth-inning replies."""
import argparse

import numpy as np
import pandas as pd

from .rotation_exposure import HALF, KEY, trace

PANEL = ["source", "draw", "year", "game_id"]
ENTRIES = {19: ["from17", "other", "unknown"], 23: ["from19", "from23", "other_unknown"]}


def _fixtures(rows, fixtures):
    actual = rows[PANEL].drop_duplicates()
    panel = actual.copy() if fixtures is None else fixtures[PANEL].copy()
    if panel.empty or panel.isna().any().any() or panel.duplicated().any():
        raise ValueError("Require one manifest row per source, draw and fixture")
    for col in ["year", "game_id", "draw"]:
        v = pd.to_numeric(panel[col], errors="raise")
        if not np.isfinite(v).all() or not v.eq(v.round()).all() or v.lt(int(col != "draw")).any():
            raise ValueError(col)
        panel[col] = v.astype("int64")
    if panel.duplicated().any() or panel.groupby("game_id").year.nunique().gt(1).any():
        raise ValueError("Duplicate fixture or inconsistent year")
    obs = panel.source.eq("observed")
    if not obs.any() or obs.all() or panel.loc[obs, "draw"].ne(0).any():
        raise ValueError("Require observed draw 0 and simulated draws")
    if not actual.empty and not actual.merge(panel, how="left", indicator=True)._merge.eq("both").all():
        raise ValueError("Rows outside fixture manifest")
    sizes = panel.groupby(["source", "draw"]).size()
    if not sizes.eq(panel.game_id.nunique()).all():
        raise ValueError("Unmatched fixtures across sources or draws")
    return panel


def _anchors(t):
    groups = t.groupby(["source", "draw"] + HALF, sort=False)
    is_anchor = t.s.isin(ENTRIES)
    a = t.loc[is_anchor, PANEL + ["s", "margin", "left", "runs", "quarantined"]].copy()
    prev = groups.s.shift().loc[is_anchor]
    a["entry"] = np.where(
        a.s.eq(19), np.select([prev.eq(17), prev.isna()], ["from17", "unknown"], "other"),
        np.select([prev.eq(19), prev.eq(23)], ["from19", "from23"], "other_unknown"))
    for i in [1, 2]:
        for col in ["s", "runs", "quarantined"]:
            a[col + str(i)] = groups[col].shift(-i).loc[is_anchor]
    return a


def _counts(a, eligible):
    d = pd.DataFrame(index=a.index)
    d["anchors"] = 1
    d["origin_scored"] = a.runs.gt(0)
    d["origin_runs"] = a.runs
    active = pd.Series(True, index=a.index)
    for i, prefix in [(1, "first"), (2, "repeat")]:
        state = a["s" + str(i)]
        runs = a["runs" + str(i)]
        excluded = active & a["quarantined" + str(i)].eq(True) & eligible
        valid = active & state.notna() & ~excluded
        linked = valid & state.eq(23)
        d[prefix + "_stop"] = active & state.isna()
        d[prefix + "_excluded"] = excluded
        d[prefix + "_other"] = valid & state.ne(23)
        d[prefix + "_link"] = linked
        d[prefix + "_scored"] = linked & runs.gt(0)
        d[prefix + "_runs"] = runs.where(linked, 0)
        d[prefix + "_scoring_link"] = linked & a["runs" if i == 1 else "runs1"].gt(0)
        active = linked & a.s.eq(19)
    return d.astype("int64")


def summarize(rows, fixtures=None, *, stratify=False):
    """Return annual and pooled aggregates. Supply fixtures for games with no rows."""
    panel = _fixtures(rows, fixtures)
    reply = rows.loc[pd.to_numeric(rows.inning).eq(3) & pd.to_numeric(rows.turn).eq(1)]
    if reply.empty:
        a = pd.DataFrame(columns=PANEL + ["s", "margin", "left", "runs", "quarantined",
                                         "entry", "s1", "s2", "runs1", "runs2",
                                         "quarantined1", "quarantined2"])
    else:
        t = trace(reply)
        m = pd.to_numeric(reply.margin, errors="raise")
        if m.isna().any() or not np.isfinite(m).all() or not m.eq(m.round()).all():
            raise ValueError("Require integral pre-play margins")
        t["margin"] = m.to_numpy(dtype=int)
        t = t.sort_values(KEY).reset_index(drop=True)
        if (t.margin - t.prior).groupby([t[k] for k in KEY[:-1]]).nunique().gt(1).any():
            raise ValueError("Inconsistent pre-play margins")
        a = _anchors(t)
    keys = ["source", "s", "entry"]
    grid = pd.DataFrame([(s, e) for s, entries in ENTRIES.items() for e in entries],
                        columns=["s", "entry"])
    if stratify and not a.empty:
        keys += ["margin", "left"]
        cells = a[["margin", "left"]].drop_duplicates().sort_values(["margin", "left"])
        grid = grid.merge(cells, how="cross")
    elif stratify:
        grid["margin"] = grid["left"] = np.nan
        keys += ["margin", "left"]
    blocks = []
    for mode in ["raw", "eligible"]:
        x = a if mode == "raw" else a[a.quarantined.eq(False)]
        counts = _counts(x, mode == "eligible")
        data = pd.concat([x[keys + ["draw", "game_id", "year"]], counts], axis=1)
        for year in [*sorted(panel.year.unique()), "all"]:
            p = panel if year == "all" else panel[panel.year.eq(year)]
            z = data if year == "all" else data[data.year.eq(year)]
            support = p.groupby("source").agg(draws=("draw", "nunique"),
                                              fixtures=("game_id", "nunique")).reset_index()
            totals = z.groupby(keys)[list(counts)].sum()
            totals["games_with_anchor"] = z.groupby(keys).game_id.nunique()
            totals["draws_with_anchor"] = z.groupby(keys).draw.nunique()
            out = support.merge(grid, how="cross").join(totals, on=keys)
            out[list(totals)] = out[list(totals)].fillna(0).astype("int64")
            out["year"], out["mode"] = year, mode
            for col in counts:
                out[col + "_per_draw"] = out[col] / out.draws
            for col, denom in [("origin_scored", "anchors"), ("first_link", "anchors"),
                               ("first_scored", "first_link"), ("repeat_scored", "repeat_link"),
                               ("first_scoring_link", "origin_scored"),
                               ("repeat_scoring_link", "first_scored")]:
                out[col + "_rate"] = out[col] / out[denom].replace(0, np.nan)
            out["repeat_link_rate"] = out.repeat_link / out.first_link.replace(0, np.nan)
            out["chain_rate"] = out.repeat_link / out.anchors.replace(0, np.nan)
            out.loc[out.s.eq(23), [c for c in out if c.startswith("repeat_") or
                                   c == "chain_rate"]] = np.nan
            blocks.append(out)
    return pd.concat(blocks, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows")
    parser.add_argument("--fixtures")
    parser.add_argument("--stratify", action="store_true")
    args = parser.parse_args()
    manifest = pd.read_csv(args.fixtures) if args.fixtures else None
    result = summarize(pd.read_csv(args.rows), manifest, stratify=args.stratify)
    print(result.to_csv(index=False), end="")
