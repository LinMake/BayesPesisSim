"""Matched comparisons of regulation batter weighting and the Runner branch."""
import numpy as np
import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot
from .metrics import paired
from .reach_weight import WEIGHTS, RUNNER
from .structure_report import summarize

NAMES = ["Player", "NoBatter", "Replace", "Keep25", "Keep50", "Keep75", "Reach", *RUNNER]
PARENTS = {
    "NoBatter": "Player",
    "Replace": "NoBatter",
    "Keep25": "Replace",
    "Keep50": "Keep25",
    "Keep75": "Keep50",
    "Reach": "Keep75",
    "Runner": "Player",
    "RunnerReach": "Runner",
}


def main():
    out = Snapshot("ReachComparison")
    root = OUTPUT / "research"
    base = completed(root, "ReachWeightSim")
    branch = completed(root, "MatchedRunnerReachSim")
    hitter = completed(root, "HitterSim")
    removal = completed(root, "RemovalSim")
    audit = completed(root, "ReachWeightAudit")
    extra = completed(root, "MatchedRunnerReachAudit")

    def read(key, path):
        return pd.read_csv(out.source(path / (key + ".csv")))

    def save(key, t):
        out.write("reach-" + key, pd.DataFrame(t).round(7))

    g = read("forecasts", base)
    other = read("forecasts", branch)
    pd.testing.assert_frame_equal(g[["game_id", "result"]], other[["game_id", "result"]])
    g = g.join(other[RUNNER])
    if len(g) != 900 or g.game_id.duplicated().any() or g[NAMES].isna().any().any():
        raise ValueError("Unexpected fixtures")
    pairs = []
    for name, parent in PARENTS.items():
        if np.array_equal(g[name], g[parent]):
            raise ValueError("Inactive contrast")
        refs = [parent, "Player"]
        if name in WEIGHTS and name != "Reach":
            refs.append("Reach")
        for ref in dict.fromkeys(refs):
            diff = g[name] - g[ref]
            pairs.append(
                dict(
                    model=name,
                    reference=ref,
                    mean_abs=diff.abs().mean(),
                    max_abs=diff.abs().max(),
                    **paired(g, name, ref, out.config["research"]),
                )
            )
    save("pairs", pairs)
    for key in ["metrics", "reference_strategy", "bankroll"]:
        t = pd.concat([read(key, base), read(key, branch)], ignore_index=True)
        if key == "metrics":
            t = t[t.segment == "all"]
        if key == "bankroll":
            grid = t.pivot(
                index=["year", "fraction", "edge", "cap"], columns="model", values="final"
            )[NAMES]
            if grid.shape != (90, len(NAMES)) or grid.isna().any().any():
                raise ValueError("Incomplete bankroll grid")
            t = grid.round(2).reset_index()
        save(key, t)

    obs = read("structure", completed(root, "StructureReport"))
    rows = []
    for year, batch in g.groupby("year"):
        for name, path, control in [
            ("Player", base, hitter),
            ("Reach", base, hitter),
            ("Runner", branch, removal),
        ]:
            filename = f"{year}_{name}.csv"
            if (
                out.source(path / filename).read_bytes()
                != out.source(control / filename).read_bytes()
            ):
                raise ValueError(f"{year} {name} mismatch")
        keep = ~batch.game_id.isin([76284, 76412]).to_numpy()
        series = {
            "Observed": obs[obs.year == str(year)].set_index(["metric", "bin"]).Observed.to_dict()
        }
        for name in NAMES:
            path = extra if name in RUNNER else audit
            with np.load(out.source(path / f"{year}_{name}.npz")) as data:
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
    out.finish("Player, Reach and Runner annual controls reproduced.")


if __name__ == "__main__":
    main()
