"""Compare successive pre-2023 decisions on the exact same events and games."""
import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot
from .metrics import paired


def compare(out, stage, reference, candidate):
    folder = completed(OUTPUT / "research", stage)
    out.source(folder / "manifest.json")
    events = pd.read_parquet(out.source(folder / "event_predictions.parquet"))
    events = events.rename(columns={"date": "day", "label": "result"})
    matches = pd.read_csv(out.source(folder / "forecasts.csv"))
    bets = pd.read_csv(out.source(folder / "bets.csv"))
    bets = bets.query(
        "year == 'all' and support == 0 and edge == 0.1 and cap == 0.05 and fraction == 0.25"
    )
    if matches.game_id.duplicated().any() or bets.duplicated(["game_id", "model"]).any():
        raise ValueError("Duplicate fixture or stake")
    rows = []
    for unit, data in [("event", events), ("match", matches)]:
        for year, group in [("all", data), *data.groupby("year")]:
            delta = paired(group, candidate, reference, out.config["research"])
            rows.append(
                dict(
                    stage=stage,
                    unit=unit,
                    year=year,
                    n=len(group),
                    candidate=candidate,
                    reference=reference,
                    mean_change=(group[candidate] - group[reference]).abs().mean(),
                    **delta,
                )
            )
    # Keep side in the key so a reversal counts as one removed and one added bet.
    def ledger(model):
        subset = bets[bets.model == model].set_index(["game_id", "home"])
        if subset.empty:
            raise ValueError(f"No reference policy found for {model}")
        return subset.profit.rename(model)

    both = pd.concat([ledger(reference), ledger(candidate)], axis=1)
    group = pd.Series("shared", index=both.index)
    group[both[reference].isna()] = "added"
    group[both[candidate].isna()] = "removed"
    both["difference"] = both[candidate].fillna(0) - both[reference].fillna(0)
    attribution = both.groupby(group).difference.agg(["size", "sum"]).rename_axis("selection")
    return rows, attribution.reset_index().assign(stage=stage)


def main():
    out = Snapshot("increments")

    def choice(stage):
        path = completed(OUTPUT / "research", "dev" + stage)
        return out.source(path / "choice.txt").read_text().strip()

    scores, changes = [], []
    for stage, ref in [("B", "T"), ("BT", "B")]:
        candidate, reference = choice(stage), choice(ref)
        if candidate == reference:
            continue
        rows, attribution = compare(out, stage, reference, candidate)
        scores.extend(rows)
        changes.append(attribution)
    if scores:
        out.write("increments", scores)
        out.write("attribution", pd.concat(changes, ignore_index=True))
    out.finish("Paired changes from each selected predecessor. Shared stakes include compounding.")


if __name__ == "__main__":
    main()
