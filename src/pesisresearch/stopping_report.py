"""Join the three simulation snapshots and verify the historical stopping audit."""
import numpy as np
import pandas as pd
from bayespesissim.config import MODEL, OUTPUT, matches
from .archive import completed
from .common import Snapshot
from .metrics import paired
from .structure_report import summarize
from .stopping import MODELS


def history(a, games, clinch_phases=(2,)):
    """Turn 0 opens, turn 1 replies. Only recorded paths are used here."""
    keys = ["game_id", "period"]
    a = a.copy()
    a["lead"] = a.runs.where(a.turn == 1, -a.runs)
    a["lead"] = a.groupby(keys).lead.cumsum()
    opening = a[a.turn == 0].groupby(keys).tail(1)
    reply = a[(a.turn == 1) & (a.inning == 3)]
    played = opening.set_index(keys).index.isin(reply.set_index(keys).index)
    g = games.loc[opening.game_id]
    first = (g.rh1 - g.ra1).to_numpy()
    prior = np.where(opening.home, -first, first)
    clinch = (opening.period == 1) & g.phase.isin(clinch_phases).to_numpy() & (prior > 0)
    expected = (opening.lead > 0) | (clinch & (opening.lead == 0))
    endings = a.groupby(keys + ["inning", "turn"]).tail(1)
    rotation = a[a.end == "rotation_candidate"].groupby(keys + ["inning", "turn"])
    return dict(
        periods=len(opening),
        omitted=(~played).sum(),
        already_ahead=((opening.lead > 0) & ~played).sum(),
        playoff_ties=(clinch & (opening.lead == 0) & ~played).sum(),
        unexpected_omissions=(~expected & ~played).sum(),
        unexpected_replies=(expected & played).sum(),
        continued_after_lead=((reply.lead > 0) & (reply.t != 24)).sum(),
        winning_turns=(endings.end == "winning_turn").sum(),
        rotation_candidates=len(rotation),
        three_jokers=rotation.slot.apply(lambda x: x[x > 9].nunique() == 3).sum(),
    )


def main():
    out = Snapshot("StoppingResults")
    root = OUTPUT / "research"
    prefixes = ["Stopping", "Clean", "Playoff"]
    folders = [completed(root, p + "Sim") for p in prefixes]
    audits = [completed(root, p + "Audit") for p in prefixes]
    control = completed(root, "JokerDecisions")

    def read(key):
        return [pd.read_csv(out.source(f / (key + ".csv"))) for f in folders]

    def save(key, table):
        out.write("stopping-" + key, table.round(7))

    g, *other = read("forecasts")
    for name, part in zip(MODELS[4:], other):
        pd.testing.assert_frame_equal(g[["game_id", "result"]], part[["game_id", "result"]])
        g[name] = part[name]
    if len(g) != 900 or g.game_id.duplicated().any():
        raise ValueError("Unmatched fixtures")
    np.testing.assert_array_equal(
        g.loc[g.game_id.map(matches().phase) != 2, "Clean"],
        g.loc[g.game_id.map(matches().phase) != 2, "Playoff"],
    )
    pairs = []
    for i, name in enumerate(MODELS[1:]):
        for ref in dict.fromkeys([MODELS[i], "Player"]):
            pairs.append(
                dict(model=name, reference=ref, **paired(g, name, ref, out.config["research"]))
            )
    save("pairs", pd.DataFrame(pairs))
    for key in ["metrics", "reference_strategy", "events"]:
        t = pd.concat(read(key), ignore_index=True)
        if key == "metrics":
            t = t[t.segment == "all"]
        save(key, t)
    grid = pd.concat(read("bankroll")).pivot(
        index=["year", "fraction", "edge", "cap"], columns="model", values="final"
    )[MODELS]
    if grid.shape != (90, len(MODELS)) or grid.isna().any().any():
        raise ValueError("Missing bankroll scenarios")
    save("balances", grid.round(2).reset_index())

    obs = pd.read_csv(out.source(completed(root, "StructureReport") / "structure.csv"))
    a = pd.read_parquet(out.source(MODEL / "states.parquet"))
    rows = []
    checks = []
    for year, batch in g.groupby("year"):
        filename = f"{year}_Player.csv"
        if (
            out.source(folders[0] / filename).read_bytes()
            != out.source(control / filename).read_bytes()
        ):
            raise ValueError("Player forecasts changed")
        keep = ~batch.game_id.isin([76284, 76412]).to_numpy()
        ids = batch.game_id.to_numpy()[keep]
        checks.append(
            dict(year=year, **history(a[a.game_id.isin(ids) & (a.period < 2)], matches()))
        )
        actual = obs[obs.year == str(year)].set_index(["metric", "bin"]).Observed.to_dict()
        series = {"Observed": actual}
        for i, name in enumerate(MODELS):
            folder = audits[max(0, i - 3)]
            with np.load(out.source(folder / f"{year}_{name}.npz")) as d:
                np.testing.assert_array_equal(d["ids"], batch.game_id)
                z = d["counts"][keep].sum(axis=(0, 1))
            table = summarize(z)
            np.testing.assert_allclose(z[0, 90:114].sum(), len(ids))
            np.testing.assert_allclose(z[:3, 66:73].sum(), 12 * len(ids))
            np.testing.assert_allclose(z[:, 33:57].sum(), z[:, 73].sum())
            table["chase_stops", 0] = z[:, 114].sum()
            table["extra_rotation_stops", 0] = z[:, 115].sum()
            series[name] = table
        for key in series["Player"]:
            rows.append(
                dict(
                    year=year,
                    metric=key[0],
                    bin=key[1],
                    **{m: x.get(key, np.nan) for m, x in series.items()},
                )
            )
    df = pd.DataFrame(rows)
    total = df.groupby(["metric", "bin"])[["Observed", *MODELS]].sum(min_count=1).reset_index()
    save("structure", pd.concat([df, total.assign(year="all")]))
    save("history", pd.DataFrame(checks))
    out.finish(
        "Player control reproduced. Annual structural totals and playoff isolation verified."
    )


if __name__ == "__main__":
    main()
