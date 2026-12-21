"""Diagnose appearances whose replay plays name several batters. Report only, never repair."""
import numpy as np
import pandas as pd
from .movement_rows import BEFORE, AFTER, KEYS, build_rows, regulation

# Indicators on the plays after the first batter change. NA when the source column is absent.
FLAGS = [
    "skip",
    "technical",
    "announced",
    "unannounced",
    "joker",
    "issues",
    "substitution",
    "later_actor",
    "later_on_base",
    "returns",
    "state_mismatch",
    "missing",
]
# The category names the indicator shared by every changed play. It is not a proven cause.
CATEGORIES = ["state_mismatch", "skip", "technical", "announced", "mixed", "unknown"]
# conflict: still batter_conflict. recovered: valid after trimming verified trailing skips.
# normalized_invalid: trimmed, then rejected by a later check.
RESOLUTIONS = ["conflict", "recovered", "normalized_invalid"]


def names(text):
    return set() if pd.isna(text) else set(str(text).split("|"))


def people(text):
    return set() if pd.isna(text) else {int(x) for x in str(text).split(",") if x.isdigit()}


def any_or_na(g, col, values):
    return pd.NA if col not in g else bool(np.any(values))


def diagnose(g, state, changes):
    """Indicators for one appearance's plays in sequence order."""
    bat = g.batter.astype("float64").to_numpy()
    known = ~np.isnan(bat)
    first = bat[known][0] if known.any() else np.nan
    changed = known & (bat != first)
    at = int(np.argmax(changed)) if changed.any() else len(g)
    later = set(bat[changed].astype(np.int64).tolist())
    c = g[changed]
    acts = [names(x) for x in c.actions]
    skip = np.array(["skip" in x for x in acts], bool)
    tech = np.array(["technical" in x for x in acts], bool)
    if "kind" in c:
        tech |= c.kind.eq("x").to_numpy()
    ann = c.announced.fillna(False).to_numpy(bool) if "announced" in c else None
    tags = []
    for i in range(len(c)):
        tag = "skip" if skip[i] else "technical" if tech[i] else None
        tags.append(tag or ("announced" if ann is not None and ann[i] else None))
    mismatch = not np.isnan(state) and state != first
    if mismatch:
        category = "state_mismatch"
    elif tags and None not in tags:
        category = tags[0] if len(set(tags)) == 1 else "mixed"
    else:
        category = "unknown"
    snaps = g[BEFORE + AFTER].astype("float64").to_numpy()
    seen = set().union(*map(people, g.actors)) if len(g) else set()
    sub = pd.NA
    if changes is not None and changed.any():
        lo, hi = g.sequence.iloc[0], c.sequence.iloc[-1]
        m = changes[(changes.game_id == g.game_id.iloc[0]) & changes.sequence.between(lo + 1, hi)]
        if "team" in m and "offense" in g:
            m = m[m.team == g.offense.iloc[0]]
        sub = len(m) > 0
    return dict(
        state_batter=state,
        first_batter=first,
        first_agrees=bool(first == state),
        replay_batters=len(set(bat[known].tolist())),
        plays=len(g),
        changed_plays=int(changed.sum()),
        first_change=at + 1 if changed.any() else 0,
        change_sequence=c.sequence.iloc[0] if changed.any() else pd.NA,
        missing_ids=int((~known).sum()),
        returns=bool((known & (bat == first))[at:].any()),
        skip=bool(skip.any()),
        technical=bool(tech.any()),
        announced=any_or_na(c, "announced", ann),
        unannounced=any_or_na(c, "announced", (ann is not None) and (~ann & ~skip & ~tech)),
        joker=any_or_na(c, "slot", c.get("slot", pd.Series(dtype=float)).gt(9)),
        issues=any_or_na(c, "issues", c.get("issues", pd.Series(dtype=str)).fillna("").ne("")),
        substitution=sub,
        later_actor=bool(later & seen),
        later_on_base=bool(np.isin(snaps, list(later)).any()) if later else False,
        state_mismatch=mismatch,
        category=category,
    )


def batter_conflicts(rows, states, plays, changes=None, normalize=True):
    """One row per batter_conflict or normalized row of rows = build_rows(states, plays, ...).

    normalize must match the rows. changes is the optional replay changes.csv frame (game_id,
    sequence, team) used for the substitution flag. Indicators describe every replay play,
    trimmed trailing skips included. other_reason is the reason the row would get if
    batter_conflict were not checked, taking the first batter: it reconciles mask, outs, runs,
    chain and actors only. resolution is one of RESOLUTIONS and reason is the row's verdict.
    """
    other = build_rows(states, plays, ignore=("batter_conflict",), normalize=normalize)
    normalized = rows.normalized if "normalized" in rows else pd.Series(False, rows.index)
    sel = rows[rows.reason.eq("batter_conflict") | normalized]
    out = sel[KEYS + ["year", "s", "t", "runs"]].copy()
    out["other_reason"] = other.reason[sel.index].to_numpy()
    st = regulation(states).drop_duplicates(KEYS).set_index(KEYS)
    st = st.batter.astype("float64") if "batter" in st else pd.Series(np.nan, st.index)
    p = regulation(plays).merge(out[KEYS], on=KEYS).sort_values(KEYS + ["sequence"])
    found = {k: diagnose(g, st.get(k, np.nan), changes) for k, g in p.groupby(KEYS, sort=False)}
    # batter_conflict and normalized rows are linked, so every key has plays.
    d = pd.DataFrame([found[tuple(k)] for k in out[KEYS].to_numpy()], index=out.index)
    d[["state_batter", "first_batter"]] = d[["state_batter", "first_batter"]].astype("Int64")
    reason = sel.reason
    res = np.select(
        [reason.eq("batter_conflict"), reason.eq("ok")], RESOLUTIONS[:2], RESOLUTIONS[2]
    )
    tail = pd.DataFrame(
        dict(
            other_reason=out.other_reason,
            skips=sel.skips if "skips" in sel else 0,
            normalized=normalized[sel.index],
            reason=reason,
            resolution=res,
        ),
        index=out.index,
    )
    tail["skips"] = tail.skips.astype(np.int8)
    return pd.concat([out.drop(columns="other_reason"), d, tail], axis=1)


def summary(diag):
    """Rows by year, replay batters, category, resolution and the reason left without the check."""
    keys = ["year", "replay_batters", "category", "resolution", "other_reason"]
    return diag.groupby(keys).size().rename("n").reset_index()


def overlap(diag):
    """Rows per combination of indicators. NA means the indicator's column was not exported."""
    z = diag.assign(missing=diag.missing_ids > 0)
    keys = FLAGS + ["category", "resolution"]
    return z.groupby(keys, dropna=False).size().rename("n").reset_index()
