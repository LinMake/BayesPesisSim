"""Compare successive intervention steps without publishing individual forecasts."""
import numpy as np
import pandas as pd
from bayespesissim.betting.bankroll import settle
from .archive import completed
from .common import Snapshot
from .joint_matches import ROOT, MODELS, PARENTS
from .metrics import paired


def main():
    out = Snapshot("JointMatchComparison")
    sim = completed(ROOT, "JointMatchSim")
    audit = completed(ROOT, "JointMatchAudit")
    archive = completed(ROOT, "RunnerTrackSim")

    def read(name, folder=sim):
        return pd.read_csv(out.source(folder / (name + ".csv")))

    def save(name, frame):
        out.write(name, frame.round(8))

    for year in range(2023, 2027):
        file = f"{year}_TrackRun2.csv"
        if out.source(sim / file).read_bytes() != out.source(archive / file).read_bytes():
            raise ValueError(f"Control changed in {year}")
    g = read("forecasts")
    if len(g) != 900 or g.game_id.duplicated().any() or not g[MODELS].apply(
        lambda p: p.between(0, 1)
    ).all().all():
        raise ValueError("Invalid fixture coverage")
    pairs = []
    for model, parent in PARENTS.items():
        if g[model].equals(g[parent]):
            raise ValueError("Inactive " + model)
        refs = [parent, MODELS[0]]
        if model.startswith("Defense"):
            refs.append("Players123")
        for ref in dict.fromkeys(refs):
            pairs.append(
                dict(
                    model=model,
                    reference=ref,
                    primary=ref == parent,
                    **paired(g, model, ref, out.config["research"]),
                )
            )
    save("pairs", pd.DataFrame(pairs))
    save("metrics", read("metrics").query("segment == 'all'"))
    save("estimates", read("estimates", audit))
    save("coverage", read("coverage", audit))
    save("runs", read("structure"))

    # Exclude anomalous markets before sizing stakes so subsequent balances change too.
    data = read("prices").sort_values(["day", "game_id"]).set_index("game_id")
    if len(data) != 442 or not data.index.is_unique:
        raise ValueError("Check price coverage")
    data["day"] = pd.to_datetime(data.day)
    ref = read("reference_strategy")
    clean = data[data.payout <= 1]
    sensitivity = []
    for name in MODELS:
        for period, frame in [("all", clean), *clean.groupby("year")]:
            bets, wealth = settle(frame, frame[name], 1 - frame[name], 0.1, 0.05, 0.25, 1000)
            sensitivity.append(dict(model=name, year=str(period), markets=len(frame),
                                    clean_bets=len(bets), clean_final=wealth.iloc[-1]))
    ref.year = ref.year.astype(str)
    save("policy", ref.merge(pd.DataFrame(sensitivity), on=["model", "year"], validate="1:1"))
    grid = read("bankroll").pivot(
        index=["year", "fraction", "edge", "cap"], columns="model", values="final"
    )[MODELS]
    if grid.shape != (90, len(MODELS)) or not np.isfinite(grid.to_numpy()).all():
        raise ValueError("Incomplete betting grid")
    save("bankroll", grid.round(2).reset_index())
    out.finish("Four archived controls matched. Filtered policy excludes payout above one.")


if __name__ == "__main__":
    main()
