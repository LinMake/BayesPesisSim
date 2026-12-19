"""Quantify changes attributable to a single skill with shared match draws."""
import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot
from .increments import compare
from .metrics import paired


def main():
    out = Snapshot("MatchedReport")
    data = []
    for label in ["OSpool", "Matched"]:
        folder = completed(OUTPUT / "research", label)
        games = pd.read_csv(out.source(folder / "forecasts.csv"))
        diff = games.HB3out - games.HB3
        if label == "OSpool":
            ids = games.game_id
        else:
            pd.testing.assert_series_equal(ids, games.game_id)
        data.append(
            dict(
                label=label,
                mean_absolute=diff.abs().mean(),
                p95=diff.abs().quantile(0.95),
                maximum=diff.abs().max(),
                **paired(games, "HB3out", "HB3", out.config["research"])
            )
        )
    out.write("OS-contrast", data)
    rows, changes = compare(out, "Matched", "HB3", "HB3out")
    out.write("OS-attribution", changes)
    out.write("OS-matched-pairs", rows)
    root = completed(OUTPUT / "research", "Matched")
    b = pd.read_csv(out.source(root / "bankroll.csv"))
    out.write(
        "OS-matched-balances",
        b.pivot(index=["year", "fraction", "edge", "cap"], columns="model", values="final")
        .round(2)
        .reset_index(),
    )
    m = pd.read_csv(out.source(root / "metrics.csv"))
    out.write("OS-matched-metrics", m[m.segment == "all"].round(7))
    out.finish(
        "Game probability and loss contrasts for independent-stream and synchronized simulations."
    )


if __name__ == "__main__":
    main()
