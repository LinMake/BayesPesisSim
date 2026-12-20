"""Publish only aggregate statistics from matched runs."""
import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot
from .metrics import paired
from .reach_decay import MODELS as DECAY
from .matchups import MODELS as ARM


def main():
    out = Snapshot("AbilityComparison")
    root = OUTPUT / "research"
    d, m, h, a, b = [
        completed(root, k)
        for k in ["DecaySim", "MatchupSim", "HitterSim", "MatchupAudit", "DecayAudit"]
    ]

    def read(path, key):
        return pd.read_csv(out.source(path / (key + ".csv")))

    def save(key, t):
        out.write("ability-" + key, t.round(8))

    g = read(d, "forecasts")
    f = read(m, "forecasts")
    pd.testing.assert_frame_equal(
        g[["game_id", "result", "Reach"]], f[["game_id", "result", "Reach"]]
    )
    for y in range(2023, 2027):
        for model in ["Player", "Reach"]:
            file = f"{y}_{model}.csv"
            if out.source(d / file).read_bytes() != out.source(h / file).read_bytes():
                raise ValueError("Archived control changed")
            if (
                model == "Reach"
                and out.source(d / file).read_bytes() != out.source(m / file).read_bytes()
            ):
                raise ValueError("Runner tracking changed Reach")
    names = DECAY + ARM[1:]
    g = g.join(f[ARM[1:]])
    if len(g) != 900 or g.game_id.duplicated().any() or g[names].isna().any().any():
        raise ValueError("Bad fixture coverage")
    pairs = []
    for i, name in enumerate(names[1:], 1):
        parent = "Player" if i <= 5 else ("Reach" if i < 9 else ARM[min(i - 9, 5)])
        if g[name].equals(g[parent]):
            raise ValueError("Inactive " + name)
        for ref in dict.fromkeys([parent, "Player", "Reach"]):
            if name != ref:
                pairs.append(
                    dict(
                        model=name,
                        reference=ref,
                        primary=parent == ref,
                        **paired(g, name, ref, out.config["research"]),
                    )
                )
    save("pairs", pd.DataFrame(pairs))
    for k in ["metrics", "reference_strategy", "bankroll"]:
        second = read(m, k)
        t = pd.concat([read(d, k), second[second.model != "Reach"]], ignore_index=True)
        if k == "metrics":
            t = t[t.segment == "all"]
        if k == "bankroll":
            t = t.pivot(index=["year", "fraction", "edge", "cap"], columns="model", values="final")[
                names
            ]
            if t.shape != (90, len(names)) or t.isna().any().any():
                raise ValueError("Incomplete grid")
            t = t.round(2).reset_index()
        save(k, t)
    save("effects", read(a, "effects"))
    save("coverage", read(a, "coverage"))
    save("decay", read(b, "hyper"))
    out.finish("Both controls reproduced, including the runner-tracking placebo.")


if __name__ == "__main__":
    main()
