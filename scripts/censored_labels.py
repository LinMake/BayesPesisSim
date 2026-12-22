"""Standalone issue 30 sensitivity. Never modify simulator transitions or archives."""
import numpy as np
import pandas as pd
from pesisresearch import finish_study as f
from pesisresearch.archive import completed
from pesisresearch.common import Snapshot
from pesisresearch.metrics import binary, paired


def recover(out):
    states = pd.read_parquet(out.source(f.MODEL / "states.parquet"))
    audit = pd.read_csv(out.source(completed(f.ROOT, "TacticalHolds") / "decisions.csv"))
    mask = (
        states.year.between(2021, 2026)
        & states.period.isin([0, 1])
        & states.inning.eq(3)
        & states["mask"].eq(4)
        & ~states.usable
        & states.end.eq("winning_turn")
        & ~states.game_id.isin(f.CONTINUATIONS)
    )
    rows = states[mask].merge(audit, how="left", on=f.KEY, validate="1:1", suffixes=("", "_check"))
    columns = f.KEY + ["sequence", "actions", "actors", "runs_added", "issues"]
    raw = pd.concat(
        [
            pd.read_parquet(out.source(path), columns=columns)
            for path in (f.REPLAY / "plays").glob("202[1-6]_*.parquet")
        ]
    )
    plays = raw[raw.runs_added.gt(0)].merge(rows[f.KEY + ["runner"]], on=f.KEY, validate="m:1")

    def advanced(row):
        if pd.isna(row.runner) or row.runner <= 0 or row.runner != int(row.runner):
            return False
        if len(str(row.actions).split("|")) != len(str(row.actors).split(",")):
            return False
        return any(
            action == "eteni" and str(actor).strip() == str(int(row.runner))
            for action, actor in zip(str(row.actions).split("|"), str(row.actors).split(","))
        )

    plays["verified"] = pd.Series(
        [advanced(row) for row in plays.itertuples()], index=plays.index, dtype=bool
    ) & plays.issues.fillna("").eq("")
    checks = plays.groupby(f.KEY).agg(verified=("verified", "sum"), total=("runs_added", "sum"))
    rows = rows.join(checks, on=f.KEY)
    valid = (
        rows.resolution.eq("score")
        & rows.reason.eq("not_usable")
        & rows.point_tags.eq(1)
        & rows.verified.eq(1)
        & rows.total.eq(rows.runs)
        & rows.year.eq(rows.year_check)
        & rows.batter.eq(rows.batter_check)
        & rows.runner.ne(rows.batter)
        & rows.outs.eq(rows.outs_check)
        & rows.appearance.ge(1)
        & ~rows.quarantined.fillna(True)
    )
    out.write(
        "eligibility",
        rows.assign(eligible=valid)
        .groupby(["year", "eligible", "reason"], dropna=False)
        .size()
        .rename("n")
        .reset_index(),
    )
    return rows[valid].assign(
        origin=3, attempt_y=1.0, success_y=1.0, status="confirmed", recovered=True
    )


def predict(history, test, year):
    past, rates, _ = f.fold(history, year)
    _, bat = f.batter_grid(past, year, np.full((1, 2, 12), np.nan), rates)
    runners = f.runner_models(past, year)
    p = rates[test.slot.to_numpy(int) - 1, test.outs.to_numpy(int)]
    q = f.batter.shift(p, f.batter.increments(bat, test.batter.to_numpy()))
    return dict(
        M1=p,
        M2=q,
        M3a=f.runner.predict(runners[f.RUNNER], test, p, enabled=True),
        M3b=f.runner.predict(runners[f.BOTH], test, q, enabled=True),
    )


def main():
    out = Snapshot("CensoredLabels")
    tags = pd.read_parquet(out.source(completed(f.ROOT, "third") / "opportunities.parquet"))
    actors = pd.read_parquet(out.source(completed(f.ROOT, "RunnerOutcomes") / "outcomes.parquet"))
    d = f.classify(tags, actors)
    fields = f.KEY + [
        "year",
        "runner",
        "batter",
        "outs",
        "slot",
        "mask",
        "origin",
        "status",
        "attempt_y",
        "success_y",
        "recovered",
    ]
    original = d[d.status.eq("confirmed")].assign(recovered=False)[fields]
    expanded = pd.concat([original, recover(out)[fields]], ignore_index=True)
    if expanded.duplicated(f.KEY).any():
        raise ValueError("Duplicate label")
    days = f.matches().day
    results = []
    for year in f.YEARS:
        test = expanded[expanded.year.eq(year)].copy()
        test["day"] = test.game_id.map(days)
        if test.day.isna().any():
            raise ValueError("Missing day")
        for training, history in [("frozen", original), ("extended", expanded)]:
            for model, p in predict(history, test, year).items():
                test[model + "_" + training] = p
        results.append(test)
    forecasts = pd.concat(results)
    out.write("predictions", forecasts)
    scores = []
    for year, block in [("all", forecasts), *forecasts.groupby("year")]:
        for sample, b in [("original", block[~block.recovered]), ("expanded", block)]:
            for model in ["M1", "M2", "M3a", "M3b"]:
                old, new = model + "_frozen", model + "_extended"
                b = b.assign(result=b.success_y)
                row = dict(year=year, sample=sample, model=model, n=len(b))
                for col, suffix in [(old, "frozen"), (new, "extended")]:
                    metrics = binary(b.result, b[col])[0]
                    for stat in ("log_loss", "brier", "auc", "accuracy"):
                        row[stat + "_" + suffix] = metrics[stat]
                row.update(paired(b, new, old, out.config["research"]))
                scores.append(row)
    out.write("scores", scores)
    out.finish(
        "Outcome-only sensitivity. Paired by match day within evaluation set. No match forecasts or stakes changed."
    )


if __name__ == "__main__":
    main()
