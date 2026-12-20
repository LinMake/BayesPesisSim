"""Reconcile lone-runner subsets with the full player-match audit."""
import pandas as pd
from bayespesissim.config import AUDIT, OUTPUT
from .common import Snapshot
from .archive import completed


def main():
    out = Snapshot("baseAudit")
    stats = pd.read_csv(out.source(AUDIT / "stats.csv"))
    differences = pd.read_csv(out.source(AUDIT / "differences.csv"))
    tables = []
    for base, key in [(2, "second"), (3, "third")]:
        folder = completed(OUTPUT / "research", key)
        current = pd.read_parquet(out.source(folder / "opportunities.parquet"))
        old = pd.read_parquet(out.source(folder / "prior.parquet"))
        combined = pd.concat([old, current], ignore_index=True)
        if not combined["mask"].eq(1 << (base - 1)).all():
            raise ValueError("Invalid occupied base")
        if not combined.label.isin([0, 1, 2]).all():
            raise ValueError("Unknown attempt category")
        grouped = combined.assign(
            success=combined.label.eq(1), failure=combined.label.eq(0), other=combined.label.eq(2)
        ).groupby("year")
        coverage = grouped.agg(
            matches=("game_id", "nunique"),
            starts=("label", "size"),
            successes=("success", "sum"),
            failures=("failure", "sum"),
            other=("other", "sum"),
        ).reset_index()
        detail = pd.read_csv(out.source(folder / "recent.csv")).drop(columns="starts")
        tables.append(coverage.merge(detail, on="year", how="left").assign(base=base))
        # Official attempts cover more than this subset. Count affected batter-games separately.
        fields = [f"batpe_{stat}_{base}" for stat in ["tries", "succeeded"]]
        exceptions = differences[differences.stat.isin(fields)][["gid", "pid"]].drop_duplicates()
        links = current.merge(exceptions, left_on=["game_id", "batter"], right_on=["gid", "pid"])
        if len(links):
            raise ValueError("Review unmatched official totals before continuing")
        print(key, coverage[["starts", "successes", "failures", "other"]].sum().to_dict())
        print(current.query("label==1").groupby(["advanced", "runs"]).size())
    out.write("coverage", pd.concat(tables, ignore_index=True))
    out.write(
        "official",
        stats[
            stats.stat.isin(
                [
                    "batpe_tries_2",
                    "batpe_succeeded_2",
                    "batpe_tries_3",
                    "batpe_succeeded_3",
                    "scorings",
                    "scorings_tries",
                ]
            )
        ],
    )
    out.finish("No point-2 or point-3 player-total exception intersects its eligible batter-games.")


if __name__ == "__main__":
    main()
