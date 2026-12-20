"""Verify the frozen Player control and publish only aggregate diagnostics."""
import numpy as np
import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot
from .metrics import paired
from .hitter import MODELS
from .structure_report import summarize


def main():
    out = Snapshot("HitterResults")
    root = OUTPUT / "research"
    folder = completed(root, "HitterSim")
    audit = completed(root, "HitterAudit")
    control = completed(root, "JokerDecisions")

    def read(key, path=folder):
        return pd.read_csv(out.source(path / (key + ".csv")))

    def save(key, t):
        out.write("hitter-" + key, pd.DataFrame(t).round(7))

    g = read("forecasts")
    reference = read("forecasts", control)
    pd.testing.assert_frame_equal(
        g[["game_id", "Player", "result"]], reference[["game_id", "Player", "result"]]
    )
    if len(g) != 900 or g.game_id.duplicated().any():
        raise ValueError("Unexpected fixtures")
    pairs = []
    for i, name in enumerate(MODELS[1:]):
        if np.array_equal(g[name], g[MODELS[i]]):
            raise ValueError("Inactive contrast")
        for ref in dict.fromkeys(["Player", MODELS[i]]):
            pairs.append(
                dict(model=name, reference=ref, **paired(g, name, ref, out.config["research"]))
            )
    save("pairs", pairs)
    for key in ["direct", "hyper", "labels"]:
        save(key, read(key, audit))
    save("metrics", read("metrics").query("segment=='all'"))
    save("strategy", read("reference_strategy"))
    grid = read("bankroll").pivot(
        index=["year", "fraction", "edge", "cap"], columns="model", values="final"
    )[MODELS]
    if grid.shape != (90, len(MODELS)) or grid.isna().any().any():
        raise ValueError("Missing balance")
    save("bankroll", grid.round(2).reset_index())
    obs = read("structure", completed(root, "StructureReport"))
    rows = []
    for year, batch in g.groupby("year"):
        filename = f"{year}_Player.csv"
        if (
            out.source(folder / filename).read_bytes()
            != out.source(control / filename).read_bytes()
        ):
            raise ValueError("Player mismatch")
        keep = ~batch.game_id.isin([76284, 76412]).to_numpy()
        series = {
            "Observed": obs[obs.year == str(year)].set_index(["metric", "bin"]).Observed.to_dict()
        }
        for name in MODELS:
            with np.load(out.source(audit / f"{year}_{name}.npz")) as data:
                np.testing.assert_array_equal(data["ids"], batch.game_id)
                z = data["counts"][keep].sum(axis=(0, 1))
            np.testing.assert_allclose(z[0, 90:114].sum(), keep.sum())
            np.testing.assert_allclose(z[:, 33:57].sum(), z[:, 73].sum())
            series[name] = summarize(z)
        for key in series["Player"]:
            if key[0] not in ("attempts", "successes"):
                rows.append(
                    dict(
                        year=year,
                        metric=key[0],
                        bin=key[1],
                        **{m: x[key] for m, x in series.items()},
                    )
                )
    df = pd.DataFrame(rows)
    total = df.drop(columns="year").groupby(["metric", "bin"]).sum().reset_index()
    save("structure", pd.concat([df, total.assign(year="all")]))
    out.finish("Player forecasts reproduced. Individual and match scores verified.")


if __name__ == "__main__":
    main()
