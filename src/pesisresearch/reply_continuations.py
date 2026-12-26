"""Diagnostic-only fourth-inning reply continuation audit (issue #30).

Uses appearance traces, not aggregate half exposures. No model or simulator changes.
"""
import numpy as np
import pandas as pd

from .rotation_exposure import HALF, KEY, trace

CATEGORIES = (
    "first_second", "empty", "other_scoreless", "scoring_continuation",
    "third_out", "winning_turn", "exhaustion", "unresolved", "quarantined",
)
STRATA = ("appearance", "slot", "regular", "margin")


def entries(rows):
    """Return one row per fourth-inning reply starting at two outs, first alone,
    at appearances 5-8, including quarantined starts.

    Input is the raw rotation_exposure.trace schema plus integer batting-side
    PRE-play score margin. Optional event_reason is caller-provided evidence;
    never inferred from masks or the simulator's ending code.
    """
    if "margin" not in rows:
        raise ValueError("Missing pre-play margin")
    margin = pd.to_numeric(rows.margin, errors="coerce")
    if margin.isna().any() or not np.isfinite(margin).all() or not margin.eq(margin.round()).all():
        raise ValueError("margin must be a finite integer")
    t = trace(rows)
    t["margin"] = margin.to_numpy()
    if "event_reason" in rows:
        t["event_reason"] = rows.event_reason.to_numpy()
    t = t.sort_values(KEY).reset_index(drop=True)
    group = ["source", "draw"] + HALF
    halves = t.groupby(group, sort=False)
    next_state = halves.s.shift(-1)
    # A full clean half must end in a known ending rather than a truncated
    # trace or a quarantine. The final score can otherwise be a lower bound.
    complete = (~halves.quarantined.transform("any") &
                halves.ending.transform("last").isin(["third_out", "winning_turn", "exhaustion"]))
    t["following_runs"] = (halves.runs.transform("sum") - t.prior - t.runs).where(complete)
    t["following_appearances"] = (halves.appearance.transform("max") - t.appearance).where(complete)
    continuation = t.ending.eq("continue") & ~t.quarantined
    t["next_mask"] = (next_state % 8).where(continuation).astype("Int64")
    t["next_outs"] = (next_state // 8).where(continuation).astype("Int64")
    category = t.ending.to_numpy(dtype=object, copy=True)
    category[t.quarantined] = "quarantined"
    category[continuation] = "other_scoreless"
    category[continuation & t.runs.gt(0)] = "scoring_continuation"
    scoreless = continuation & t.runs.eq(0)
    category[(scoreless & t.next_mask.eq(3)).to_numpy(dtype=bool, na_value=False)] = "first_second"
    category[(scoreless & t.next_mask.eq(0)).to_numpy(dtype=bool, na_value=False)] = "empty"
    t["category"] = category
    eligible = t.inning.eq(3) & t.turn.eq(1) & t.s.eq(17) & t.appearance.between(5, 8)
    return t.loc[eligible].reset_index(drop=True)


def standardized(e, reference="observed", strata=STRATA, sources=None):
    """Return (rates, support) standardized to observed state counts.

    All requested sources share one reference support, separately for appearance
    five and six through eight (exact appearance remains a required stratum).
    Observed-only and model-only cells remain in support, not imputed as zeros.
    Quarantine/unresolved are explicit outcome categories in the denominator.
    Counts pool draws within source; use separate sources for separate streams.
    Supply sources explicitly to detect a model with no eligible entries.
    """
    strata = list(strata)
    if not strata or len(set(strata)) != len(strata) or "appearance" not in strata:
        raise ValueError("strata must be distinct and include exact appearance")
    if any(c not in STRATA + ("year", "period", "left") for c in strata):
        raise ValueError("strata must be pre-play fields")
    if e.empty or not e.source.eq(reference).any():
        raise ValueError("No reference entries")
    if e[strata].isna().any().any():
        raise ValueError("Missing stratum values")
    if not e.category.isin(CATEGORIES).all():
        raise ValueError("Unknown category")
    sources = list(dict.fromkeys(e.source)) if sources is None else list(sources)
    if reference not in sources or len(set(sources)) != len(sources) or len(sources) < 2:
        raise ValueError("Specify reference and at least one other distinct source")
    d = e[e.source.isin(sources)]
    counts = d.groupby(strata + ["source"], observed=True).size().unstack("source", fill_value=0)
    counts = counts.reindex(columns=sources, fill_value=0)
    support = counts.add_prefix("n_").reset_index()
    support["shared"] = counts.gt(0).all(axis=1).to_numpy()
    outcomes = d.groupby(strata + ["source", "category"], observed=True).size().unstack("category",
                                                                                     fill_value=0)
    outcomes = outcomes.reindex(columns=CATEGORIES, fill_value=0)
    result = []
    for label, selection in [("5", support.appearance.eq(5)),
                             ("6-8", support.appearance.between(6, 8))]:
        panel = support.loc[selection]
        common = panel[panel.shared].set_index(strata)
        total = int(panel["n_" + reference].sum())
        matched = int(common["n_" + reference].sum())
        for source in sources:
            raw = int(panel["n_" + source].sum())
            used = int(common["n_" + source].sum())
            if matched:
                c = outcomes.xs(source, level="source").reindex(common.index)
                # Same observed mixture for every source, over shared strata.
                # Scale to the number of matched observed starts (not all starts).
                expected = c.div(common["n_" + source], axis=0).mul(
                    common["n_" + reference], axis=0).sum()
            else:
                expected = pd.Series(np.nan, index=CATEGORIES)
            for category in CATEGORIES:
                result.append(dict(window=label, source=source, category=category,
                                   reference_total=total, reference_matched=matched,
                                   source_total=raw, source_matched=used,
                                   expected=expected[category],
                                   rate=expected[category] / matched if matched else np.nan))
    return pd.DataFrame(result), support


def followup(e, reference="observed", strata=STRATA, sources=None):
    """Compare later runs/appearances within first+second and empty transitions.

    Standardize complete follow-up means to common observed state/category
    counts, separately for 5 and 6-8. Incomplete follow-up remains explicit:
    only cells with complete follow-up in EVERY requested source get estimates.
    This is descriptive conditional-on-realized-transition scoring, not causal.
    Returns (summary, support) with raw all/complete counts for each source.
    """
    strata = list(strata)
    # Reuse input validation; this also checks presence of the source reference.
    standardized(e, reference, strata, sources)
    sources = list(dict.fromkeys(e.source)) if sources is None else list(sources)
    d = e[e.source.isin(sources) & e.category.isin(["first_second", "empty"])].copy()
    metrics = ["following_runs", "following_appearances"]
    if not d[metrics].isna().eq(d[metrics[0]].isna(), axis=0).all().all():
        raise ValueError("Both follow-up metrics must be known or both missing")
    keys = strata + ["category"]
    if d.empty:
        return pd.DataFrame(), pd.DataFrame(columns=keys)
    g = d.groupby(keys + ["source"], observed=True)
    total = g.size().unstack("source", fill_value=0).reindex(columns=sources, fill_value=0)
    complete = g[metrics[0]].count().unstack("source", fill_value=0).reindex(
        columns=sources, fill_value=0)
    support = total.add_prefix("n_").join(complete.add_prefix("complete_")).reset_index()
    support["shared"] = complete.gt(0).all(axis=1).to_numpy()
    means = g[metrics].mean()
    result = []
    for window, mask in [("5", support.appearance.eq(5)),
                         ("6-8", support.appearance.between(6, 8))]:
        for category in ("first_second", "empty"):
            panel = support.loc[mask & support.category.eq(category)]
            common = panel[panel.shared].set_index(keys)
            weight = common["n_" + reference]
            denominator = int(weight.sum())
            for source in sources:
                row = dict(window=window, category=category, source=source,
                           reference_total=int(panel["n_" + reference].sum()),
                           reference_matched=denominator,
                           source_total=int(panel["n_" + source].sum()),
                           source_complete=int(panel["complete_" + source].sum()),
                           source_matched=int(common["n_" + source].sum()),
                           source_matched_complete=int(common["complete_" + source].sum()))
                estimates = (means.xs(source, level="source").reindex(common.index)
                             .mul(weight, axis=0).sum() / denominator
                             if denominator else pd.Series(np.nan, index=metrics))
                row.update(estimates.to_dict())
                result.append(row)
    return pd.DataFrame(result), support
