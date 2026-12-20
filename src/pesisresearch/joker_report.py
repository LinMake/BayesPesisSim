"""Verify the frozen path and summarize the joker experiment by season."""
import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot


def main():
    out = Snapshot("JokerTables")
    root = OUTPUT / "research"
    folder = completed(root, "JokerCheck")
    old = completed(root, "Matched")
    events = pd.read_parquet(out.source(folder / "event_predictions.parquet"))
    if not events.HB3.equals(events.Available):
        raise ValueError("Conditional probabilities changed")
    rows = []
    for year in range(2023, 2027):
        name = f"{year}_HB3.csv"
        if out.source(folder / name).read_bytes() != out.source(old / name).read_bytes():
            raise ValueError("Unmatched control")
        for model in ["HB3", "Available"]:
            f = pd.read_parquet(out.source(folder / f"slots_{year}_{model}.parquet"))
            for key, suffix in [(model, "_expected"), ("Observed", "")]:
                if model == "Available" and key == "Observed":
                    continue
                joker = f.slot.ge(10)
                row = dict(year=year, model=key)
                for c in ["exposure", "attempts", "successes"]:
                    row[c] = f[c + suffix].sum()
                    row["joker_" + c] = f.loc[joker, c + suffix].sum()
                rows.append(row)
    data = pd.DataFrame(rows)
    out.write("joker-roles", data.round(5))
    print(data.groupby("model").sum().drop(columns="year").round(2).to_string())
    for name in ["metrics", "paired", "reference_strategy", "bankroll"]:
        t = pd.read_csv(out.source(folder / (name + ".csv")))
        if name == "metrics":
            t = t[t.segment == "all"]
        if name == "bankroll":
            t = t.pivot(
                index=["year", "fraction", "edge", "cap"], columns="model", values="final"
            ).reset_index()
        out.write("joker-" + name, t.round(7))
    out.finish("Conditional scoring forecasts identical. Matched HB3 path verified.")


if __name__ == "__main__":
    main()
