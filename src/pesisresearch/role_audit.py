"""Separate opportunity frequency, recorded attempts and success by batting role."""
import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot


def main():
    out = Snapshot("roleAudit")
    rows = []
    for base in ["Second", "Third"]:
        folder = completed(OUTPUT / "research", base + "Run")
        for model in ["HB3", "Context", "Defense"]:
            slots = pd.concat(
                [
                    pd.read_parquet(out.source(folder / f"slots_{year}_{model}.parquet")).assign(
                        year=year
                    )
                    for year in range(2023, 2027)
                ],
                ignore_index=True,
            )
            if slots.duplicated(["game_id", "home", "slot"]).any() or len(slots) != 900 * 24:
                raise ValueError("Check fixture coverage")
            slots["role"] = (slots.slot - 1) // 3
            for y, frame in [("all", slots), *slots.groupby("year")]:
                for suffix in ["", "_expected"]:
                    total = frame["attempts" + suffix].sum()
                    for role, g in frame.groupby("role"):
                        n, attempts, hits = (
                            g[col + suffix].sum() for col in ("exposure", "attempts", "successes")
                        )
                        rows.append(
                            dict(
                                base=base,
                                model=model,
                                year=y,
                                role=int(role),
                                source="simulation" if suffix else "observed",
                                starts=n,
                                attempts=attempts,
                                successes=hits,
                                share=attempts / total,
                                attempt_rate=attempts / n,
                                success_rate=hits / attempts,
                            )
                        )
    t = pd.DataFrame(rows)
    out.write("advance-roles", t.round(6))
    print(t.query("year=='all' and model=='HB3'").round(3).to_string(index=False))
    out.finish("Role totals for each full simulated fixture vs the recorded regulation sample.")


if __name__ == "__main__":
    main()
