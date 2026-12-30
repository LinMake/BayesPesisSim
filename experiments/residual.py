"""Execution plus a centered, prior-season lineup-role correction."""
import contextlib
import io
from datetime import datetime, timezone
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

STRENGTH = 30
CELL = ["batter", "mask"]
ROLE = CELL + ["role_slot"]
REFS = ("Execution", "Blind", "CountOnly", "RoleAware")
EVENT_KEY = ["game_id", "period", "inning", "turn", "appearance"]


def residual_shift(wins, expected, n, strength=30.0):
    """One regularized score step using the upper bound 1/4 on Bernoulli variance."""
    arrays = [np.asarray(x) for x in (wins, expected, n, strength)]
    if any(x.dtype.kind not in "iuf" or not np.isfinite(x).all() for x in arrays):
        raise ValueError("Expected finite real numbers")
    w, e, count, s = [x.astype(float) for x in arrays]
    if s.ndim or s <= 0 or w.shape != e.shape or e.shape != count.shape:
        raise ValueError("Incompatible shapes or strength")
    if np.any((count != np.floor(count)) | (w != np.floor(w)) |
              (w < 0) | (w > count) | (e < 0) | (e > count)):
        raise ValueError("Inconsistent totals")
    return 4 * (w - e) / (count + s)


def corrected(history, target):
    """Use prior errors only. Target outcomes never enter the correction."""
    if history.empty or history.year.max() >= target.year.min():
        raise ValueError("Role history must precede the target season")
    stats = history.groupby(ROLE).agg(n=("tag", "size"), wins=("tag", "sum"),
                                      expected=("Execution", "sum")).reset_index()
    pooled = stats.groupby(CELL)[["n", "wins", "expected"]].sum().reset_index()
    pooled["blind"] = residual_shift(pooled.wins, pooled.expected, pooled.n, STRENGTH)
    stats["raw"] = residual_shift(stats.wins, stats.expected, stats.n, STRENGTH)
    # Subtract a shared error rate before shrinking. Sparse roles retain less weight.
    stats["weight"] = stats.n / (stats.n + STRENGTH)
    stats["numerator"] = stats.n * stats.raw
    stats["denominator"] = stats.n * stats.weight
    group = stats.groupby(CELL)
    center = group.numerator.transform("sum") / group.denominator.transform("sum")
    stats["change"] = stats.raw - stats.weight * center
    stats.loc[group.n.transform("size") == 1, "change"] = 0.
    balance = (stats.change * stats.n).groupby([stats.batter, stats["mask"]]).sum()
    np.testing.assert_allclose(balance, 0, atol=1e-9)
    f = target.merge(stats[ROLE + ["change"]], how="left", on=ROLE, validate="m:1")
    f = f.merge(pooled[CELL + ["blind"]], how="left", on=CELL, validate="m:1")
    for name, effect in [("Residual", "change"), ("Blind", "blind")]:
        shift = f[effect].fillna(0)
        f[name] = np.where(shift == 0, f.Execution, expit(logit(f.Execution) + shift))
    return f


def slot_input(folds):
    """Private, one row per confirmed appearance, including the 2022 warm-up fold."""
    data = pd.concat(folds, ignore_index=True)
    if not set(EVENT_KEY).issubset(data.columns):
        raise ValueError("Missing appearance key columns")
    for col in EVENT_KEY + ["year", "batter", "mask", "slot", "tag"]:
        values = data[col]
        if values.isna().any() or not np.isfinite(values).all() or (values % 1 != 0).any():
            raise ValueError(f"Missing or non-integer {col}")
        data[col] = values.astype("int64")
    if data.duplicated(EVENT_KEY).any():
        raise ValueError("Duplicate appearance key")
    if (set(data.year) != set(range(2022, 2027)) or not data["mask"].between(0, 7).all()
            or not data.slot.between(1, 12).all() or not data.tag.isin([0, 1]).all()):
        raise ValueError("Invalid slot input")
    for name in ("Execution", "CountOnly", "RoleAware"):
        if data[name].isna().any() or not data[name].between(0, 1, inclusive="neither").all():
            raise ValueError(f"Invalid {name} probability")
    event = data[EVENT_KEY].astype(str).agg(":".join, axis=1)
    return pd.DataFrame(dict(event=event, year=data.year, trained_through=data.year - 1,
                             player=data.batter, mask=data["mask"], slot=data.slot,
                             success=data.tag, game_id=data.game_id, execution=data.Execution,
                             count_only=data.CountOnly, role_aware=data.RoleAware))


def forward_predictions(state, lab, *, return_private=False):
    """2021 warms up the first forecast. Reuse the frozen transfer tables from 2023."""
    t = state["d"].loc[lambda x: x.has_tag].copy()
    extra = EVENT_KEY[1:] if return_private else []
    if return_private and not set(EVENT_KEY).issubset(t.columns):
        raise ValueError("Missing appearance key columns")
    offsets = pd.read_csv(lab/"player_context/split_effects.csv").query("metric=='tag'")
    folds = []
    for year in range(2022, 2027):
        print("Preparing prior-season predictions for", year, flush=True)
        train = t.year.to_numpy() < year
        test = t.year.to_numpy() == year
        if t.loc[train, "date"].max() >= t.loc[test, "date"].min():
            raise ValueError("Overlapping seasons")
        p, q = state["model"](t, t.tag.to_numpy(), train)
        part = t.loc[test, ["year", "game_id", "batter", "mask", "tag", "slot"] + extra].copy()
        part["role_slot"] = part.slot.clip(upper=10).astype(int)
        part["base"] = p[test]
        past = t.loc[train, CELL + ["slot"]].copy()
        past["role_slot"] = past.slot.clip(upper=10).astype(int)
        if year == 2022:
            past["delta"] = logit(q[train]) - logit(p[train])
            table = past.groupby(CELL).delta.agg(["mean", "size"]).reset_index()
        else:
            table = offsets.loc[offsets.year == year, CELL + ["mean", "size"]]
        pd.testing.assert_series_equal(past.groupby(CELL).size(),
                                       table.set_index(CELL)["size"].sort_index(),
                                       check_names=False, check_dtype=False)
        if not np.isfinite(table["mean"]).all():
            raise ValueError("Missing supported execution offset")
        part = part.merge(table, on=CELL, how="left", validate="m:1")
        part = part.merge(past.groupby(ROLE).size().rename("same").reset_index(),
                          on=ROLE, how="left", validate="m:1")
        delta = part["mean"].fillna(0)
        part["Execution"] = expit(logit(part.base) + delta)
        for name, col in [("RoleAware","same"), ("CountOnly","size")]:
            n = part[col].fillna(0)
            part[name] = expit(logit(part.base) + delta*n/(n+30))
        folds.append(part)
    private = slot_input(folds) if return_private else None
    result = pd.concat([corrected(pd.concat(folds[:i]), folds[i]) for i in range(1,5)],
                       ignore_index=True)
    if return_private:
        return result.drop(columns=extra), private
    return result


def summarize(f, evaluate, old):
    groups = [("all",f), *f.groupby("year"),
              ("role_new",f[(f["size"]>0) & f.same.isna()]),
              ("role_few",f[f.same.between(1,29)]), ("role_established",f[f.same>=30])]
    rows = []
    for label, h in groups:
        for ref in REFS:
            r = evaluate("Residual", label, h.game_id.to_numpy(), h.tag.to_numpy(),
                         h[ref].to_numpy(), h.Residual.to_numpy())
            if ref != "Blind":
                prior = old[(old.year==str(label)) & (old.metric==ref) & (old.reference=="base")]
                if len(prior)!=1 or abs(prior.iloc[0].plus-r["base"])>1e-10:
                    raise ValueError(f"Frozen reference mismatch {label} {ref}")
            rows.append(dict(r,reference=ref,strength=STRENGTH,
                             adjusted=int((h.Residual != h.Execution).sum())))
    return pd.DataFrame(rows)


def run():
    from workflow import LAB, source, residual_inputs, validate
    hashes = residual_inputs()
    context = LAB/"player_context/context.py"
    prefix, marker, _ = context.read_text(encoding="utf-8-sig").partition("\nresults=[]")
    if not marker or not __debug__:
        raise ValueError("Use the original context script with Python checks enabled")
    state = {"__file__":str(context)}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(prefix, str(context), "exec"), state)
    f, private = forward_predictions(state, LAB, return_private=True)
    report = summarize(f,state["evaluate"],pd.read_csv(LAB/"player_context/role_events.csv"))
    if hashes != residual_inputs():
        raise ValueError("Inputs changed during study")
    folder = source("residual")/datetime.now(timezone.utc).strftime("Residual_%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    report.to_csv(folder/"comparison.csv",index=False)
    pd.DataFrame(hashes.items(),columns=["file","sha256"]).to_csv(folder/"inputs.csv",index=False)
    validate(folder,"residual")
    private.to_csv(folder/"slot_input_private.csv", index=False, mode="x")
    print(report.head(4)[["reference","n","adjusted","delta","lo","hi"]].to_string(index=False))
    print("Negative differences favor the role residual.",folder)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    elif sys.argv[1:] == ["check"]:
        from workflow import residual_inputs
        residual_inputs()
        import pyarrow
        from scipy.optimize import minimize
        sample = pd.DataFrame(dict(year=[2022,2022],batter=[1,1],mask=[1,1],role_slot=[1,2],
                                   tag=[0,1],Execution=[.5,.5]))
        out = corrected(sample, sample.assign(year=2023))
        np.testing.assert_allclose(out.Residual, expit(np.array([-2.,2.])/31))
        print("Residual inputs, imports and synthetic check passed.")
    else:
        sys.exit("Use run.py from the project root.")
