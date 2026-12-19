"""Additional preregistered checks for a completed event intervention."""
import pandas as pd
import numpy as np
from bayespesissim.config import OUTPUT
from .common import Snapshot
from .metrics import paired, binary, counts
from .archive import completed


def check(path):
    out = Snapshot("diagnostics")
    out.source(path / "manifest.json")
    cfg = out.config["research"]
    events = pd.read_parquet(out.source(path / "event_predictions.parquet"))
    events["day"] = events.date
    events["result"] = events.label
    names = pd.read_csv(out.source(path / "events.csv")).model.unique().tolist()
    score = []
    diffs = []
    if not events.label.isin([0, 1]).all():
        raise ValueError("Unconfirmed advancement")
    for group, g in [("all", events), *events.groupby("year")]:
        for name in names:
            if name != names[0]:
                diffs.append(dict(year=group, model=name, **paired(g, name, names[0], cfg)))
    for key in ["outs", "slot", "home"]:
        for value, g in events.groupby(key):
            for name in names:
                score.append(
                    dict(group=key, value=value, model=name, **binary(g.label, g[name])[0])
                )
    out.write("subgroups", score)
    out.write("paired_events", diffs)
    # Verify per-slot forecasts separately from shared appearance-level estimates.
    slots = []
    for name in names:
        z = pd.concat(
            [
                pd.read_parquet(out.source(path / f"slots_{year}_{name}.parquet"))
                for year in sorted(events.year.unique())
            ]
        )
        if z.duplicated(["game_id", "home", "slot"]).any():
            raise ValueError("Slot prediction duplicates")
        if z.attempts.sum() != len(events) or z.successes.sum() != events.label.sum():
            raise ValueError("Slot totals disagree with observations")
        slots.append(
            counts(
                pd.concat(
                    [
                        pd.DataFrame(dict(observed=z[k], expected=z[k + "_expected"], stat=k))
                        for k in ["exposure", "attempts", "successes"]
                    ]
                )
            ).assign(model=name)
        )
    out.write("slot_totals", pd.concat(slots))
    out.finish(
        f"Diagnostics for {path.name}. Date-clustered paired differences against {names[0]}. "
        f"{len(events)} confirmed events, starter ID agreement {events.starter.eq(events.batter).mean():.3%}."
    )
