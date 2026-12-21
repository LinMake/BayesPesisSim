"""Build the two runner_memory inputs from the actor-linked outcome export."""
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from . import joint_advance, runner_memory


def seasonal_context(frame):
    """Fit context only within each origin and freeze it for the next season."""
    rows = frame.copy()
    rows["date"] = pd.to_datetime(rows.date).dt.normalize()
    if rows.date.isna().any() or (rows.year != rows.date.dt.year).any():
        raise ValueError("Check opportunity dates")
    if rows.duplicated(runner_memory.KEYS).any():
        raise ValueError("Duplicate runner opportunity")
    batches = []
    for (year, origin), test in rows.groupby(["year", "origin"]):
        if year == rows.year.min():
            continue  # First year initializes the context; the next initializes runner memory.
        train = rows[(rows.year < year) & (rows.origin == origin)]
        model = joint_advance.fit(train, fields=())
        batches.append(
            test.assign(context=joint_advance.predict(model, test), as_of=train.date.max())
        )
    if not batches:
        raise ValueError("Need at least two seasons for preseason context")
    data = pd.concat(batches, ignore_index=True).rename(columns={"outcome": "success"})
    keys = runner_memory.KEYS
    events = data[keys + ["date", "year", "runner", "success"]]
    rates = data[keys + ["context", "as_of"]]
    runner_memory.adapt(events, rates)
    return events, rates


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    records = pd.read_parquet(args.export)
    frame, _ = joint_advance.adapt(records)
    linked = frame.merge(
        records[runner_memory.KEYS + ["date"]], on=runner_memory.KEYS, how="left", validate="1:1"
    )
    events, rates = seasonal_context(linked)
    args.destination.mkdir(parents=True, exist_ok=False)
    events.to_parquet(args.destination / "events.parquet", index=False)
    rates.to_parquet(args.destination / "context.parquet", index=False)


if __name__ == "__main__":
    main()
