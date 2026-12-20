"""Post-hoc breakdown by batting role and outs. No model selection."""
import numpy as np
import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot
from .metrics import binary


def main():
    out = Snapshot("AdvanceChecks")
    rows = []
    for label in ["Second", "Third"]:
        folder = completed(OUTPUT / "research", label + "Run")
        e = pd.read_parquet(out.source(folder / "event_predictions.parquet"))
        e["role_group"] = (e.slot.astype(int) - 1) // 3
        for key in ["year", "role_group", "outs"]:
            for group, data in e.groupby(key):
                for name in ["HB3", "Context", "Defense"]:
                    m = binary(data.label, data[name])[0]
                    rows.append(
                        dict(
                            study=label,
                            field=key,
                            group=group,
                            model=name,
                            n=len(data),
                            actual=data.label.mean(),
                            predicted=data[name].mean(),
                            loss=m["log_loss"],
                            spread=data[name].std(),
                        )
                    )
    table = pd.DataFrame(rows)
    out.write("advance-subgroups", table.round(7))
    print(table[table.field == "role_group"].round(4).to_string(index=False))
    repeat = completed(OUTPUT / "research", "SecondRepeatContext")
    main_run = completed(OUTPUT / "research", "SecondRun")

    def predictions(folder):
        return pd.read_parquet(out.source(folder / "event_predictions.parquet"))[
            ["game_id", "slot", "label", "HB3", "Context"]
        ]

    pd.testing.assert_frame_equal(predictions(repeat), predictions(main_run), check_exact=True)
    for name in ["metrics", "paired", "bankroll"]:
        s = pd.read_csv(out.source(repeat / (name + ".csv")))
        if name == "metrics":
            s = s[s.segment == "all"]
        if name == "bankroll":
            s = s.pivot(
                index=["year", "fraction", "edge", "cap"], columns="model", values="final"
            ).reset_index()
        out.write("Second-repeat-" + name, s.round(7))
    out.finish(
        "Role 0 through 3 covers slots 1–3, 4–6, 7–9 and 10–12. Repeat event forecasts agree."
    )


if __name__ == "__main__":
    main()
