"""Verify the repeated screen and export only aggregate tables for publication."""
import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot
from .hierarchy import NAMES
from .increments import compare


def main():
    out = Snapshot("HBsummary")
    base = "B4_730_1825_500"
    names = ["H00", base, *NAMES]
    rows, changes, grid, metrics = [], [], [], []
    root = OUTPUT / "research"
    previous = completed(root, "BT")
    controls = pd.read_csv(out.source(previous / "forecasts.csv"))[["game_id", "H00", base]]
    for stage in ["HB", "HBrep"]:
        path = completed(root, stage)
        games = pd.read_csv(out.source(path / "forecasts.csv"))
        events = pd.read_parquet(out.source(path / "event_predictions.parquet"))
        if stage == "HB":
            pd.testing.assert_frame_equal(controls, games[controls.columns], check_exact=True)
            fixed = events[names].copy()
            out.write("development", pd.read_csv(out.source(path / "development.csv")))
        else:
            pd.testing.assert_frame_equal(fixed, events[names], check_exact=True)
        for ref, model in zip(names[1:], NAMES):
            scores, bets = compare(out, stage, ref, model)
            rows.extend(scores)
            changes.append(bets.assign(model=model, reference=ref))
        policies = pd.read_csv(out.source(path / "bankroll.csv"))
        keys = ["model", "year", "support", "edge", "cap", "fraction"]
        if (
            policies.duplicated(keys).any()
            or not (policies.groupby(["model", "year"]).size() == 30).all()
        ):
            raise ValueError("Check policy coverage")
        grid.append(policies.assign(stage=stage))
        for filename, unit in [("metrics", "match"), ("events", "event")]:
            frame = pd.read_csv(out.source(path / (filename + ".csv")))
            if unit == "match":
                frame = frame[frame.segment == "all"]
            metrics.append(
                frame[["model", "year", "log_loss", "brier", "auc", "ece"]].assign(
                    stage=stage, unit=unit
                )
            )
    out.write("scores", pd.concat(metrics))
    out.write("paired_steps", rows)
    out.write("attribution", pd.concat(changes))
    out.write("strategies", pd.concat(grid))
    # Compact public table excludes match identifiers, prices and individual bets.
    balances = pd.concat(grid).pivot(
        index=["stage", "year", "fraction", "edge", "cap"], columns="model", values="final"
    )
    out.write("balances", balances[names].round(2).reset_index())
    out.finish("Two matched simulation seeds. Shared controls and event probabilities verified.")


if __name__ == "__main__":
    main()
