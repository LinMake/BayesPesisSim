"""Aggregate independent timing audit and matched attempt screens."""
import numpy as np
import pandas as pd
from bayespesissim.config import OUTPUT, FEATURES, matches
from .archive import completed
from .common import Snapshot
from .metrics import binary, paired
from .scoring_attempt import leader, NAMES, SLOTS
from .second import second_sources


def main():
    out = Snapshot("AttemptResults")
    root = OUTPUT / "research"
    folder = completed(root, "Attempts")
    audit = completed(root, "AttemptAudit")
    control = completed(root, "JokerDecisions")

    def save(name, t):
        out.write("attempt-" + name, t.round(7))

    def read(name):
        return pd.read_csv(out.source(folder / (name + ".csv")))

    timing = pd.read_csv(out.source(completed(root, "TimingAudit") / "timing.csv"))
    save("early", timing)
    tags, _ = second_sources(out, 3)
    line = pd.read_csv(out.source(FEATURES / "line.csv")).set_index(
        ["game_id", "team"], verify_integrity=True
    )
    games = read("forecasts")
    events = pd.read_parquet(out.source(folder / "event_predictions.parquet")).rename(
        columns={"date": "day", "label": "result"}
    )
    if len(events) != 5659 or events.result.sum() != 1180:
        raise ValueError("Unexpected attempt labels")
    if not events.Player.equals(events.Reserve) or not events.Player.equals(events.HB3):
        raise ValueError("Policy changed the attempt probability at the same slot")
    totals = []
    for year, batch in games.groupby("year"):
        for name in ["HB3", "Player"]:
            f = f"{year}_{name}.csv"
            if out.source(folder / f).read_bytes() != out.source(control / f).read_bytes():
                raise ValueError(f"Unmatched control {f}")
        g = matches().loc[batch.game_id]
        keys = list(zip(np.repeat(g.index, 2), g[["raw_home", "raw_away"]].values.ravel()))
        top = leader(line.loc[keys, SLOTS].to_numpy(), tags[tags.year < year])
        for name in NAMES:
            t = np.load(out.source(audit / f"{year}_{name}.npy")).reshape(-1, 3, 6)[top].sum(0)
            s = pd.read_parquet(out.source(folder / f"slots_{year}_{name}.parquet"))
            if s.attempts.sum() != events[events.year == year].result.sum():
                raise ValueError("Slot totals inconsistent")
            j = s.slot >= 10
            totals.append(
                dict(
                    year=year,
                    model=name,
                    teams=int(top.sum()),
                    starts=t[0],
                    free=t[1],
                    called=t[2],
                    lone=t[3],
                    lone_free=t[4],
                    lone_called=t[5],
                    attempts=s.attempts_expected.sum(),
                    joker_attempts=s[j].attempts_expected.sum(),
                    successes=s.successes_expected.sum(),
                    joker_successes=s[j].successes_expected.sum(),
                )
            )
    save("roles", pd.DataFrame(totals))
    comparisons = []
    for unit, t in [("match", games), ("attempt", events)]:
        for i, name in enumerate(NAMES[2:], 2):
            for ref in dict.fromkeys(["Player", NAMES[i - 1] if i > 3 else "Player", "HB3"]):
                comparisons.append(
                    dict(
                        unit=unit,
                        model=name,
                        reference=ref,
                        **paired(t, name, ref, out.config["research"]),
                    )
                )
    save("paired", pd.DataFrame(comparisons))
    scores = read("metrics").query("segment=='all'").assign(unit="match")
    summary = pd.concat([scores, read("events").assign(unit="attempt")])
    keep = [
        "unit",
        "year",
        "model",
        "n",
        "log_loss",
        "brier",
        "auc",
        "ece",
        "accuracy",
        "predicted",
        "observed",
    ]
    save("scores", summary[keep])
    split = []
    for field in ["outs", "joker"]:
        for value, s in events.assign(joker=events.slot >= 10).groupby(field):
            for name in NAMES:
                split.append(
                    dict(field=field, value=value, model=name, **binary(s.result, s[name])[0])
                )
    save("groups", pd.DataFrame(split))
    save("policy", read("reference_strategy"))
    grid = read("bankroll").pivot(
        index=["year", "fraction", "edge", "cap"], columns="model", values="final"
    )[NAMES]
    if grid.shape != (90, len(NAMES)) or grid.isna().any().any():
        raise ValueError("Missing policy")
    save("balances", grid.round(2).reset_index())
    out.finish(summary.query("year=='all'")[keep].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
