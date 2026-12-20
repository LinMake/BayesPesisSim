"""Publish comparable model scores, keeping all fixture and player records private."""
import pandas as pd
import numpy as np
from bayespesissim.config import OUTPUT, FEATURES, matches
from .archive import completed
from .metrics import paired
from .common import Snapshot
from .second import second_sources
from .scorer_policy import MODELS, leader, SLOTS


def main():
    out = Snapshot("ScorerResults")
    root = OUTPUT / "research"
    folder = completed(root, "ScorerPolicy")
    direct = completed(root, "ScorerExtra")
    primary = completed(root, "ScorerAudit")
    follow = completed(root, "ScorerFollow")
    control = completed(root, "JokerDecisions")

    def read(key, path=None):
        def one(f):
            return pd.read_csv(out.source(f / (key + ".csv")))

        if path is not None:
            return one(path)
        a, b = one(folder), one(follow)
        if key == "forecasts":
            pd.testing.assert_frame_equal(a[["game_id", "Player"]], b[["game_id", "Player"]])
            return a.join(b[MODELS[-2:]])
        return pd.concat([a, b[b.model != "Player"]], ignore_index=True)

    def save(key, t):
        out.write("scorer-" + key, t.round(7))

    for k in ("direct", "parameters", "changes"):
        save(k, read(k, direct))
    old = read("direct", primary)
    old = old[old.model.isin(MODELS[:-2])]
    new = read("direct", direct)
    pd.testing.assert_frame_equal(
        old.reset_index(drop=True), new[new.model.isin(MODELS[:-2])].reset_index(drop=True)
    )
    g = read("forecasts")
    hb = read("forecasts", control)
    pd.testing.assert_frame_equal(
        g[["game_id", "Player", "result"]], hb[["game_id", "Player", "result"]]
    )
    g["HB3"] = hb.HB3
    e = pd.read_parquet(out.source(folder / "event_predictions.parquet"))
    extra = pd.read_parquet(out.source(follow / "event_predictions.parquet"))
    pd.testing.assert_frame_equal(
        e[["game_id", "slot", "Player"]], extra[["game_id", "slot", "Player"]]
    )
    e = e.join(extra[MODELS[-2:]])
    if not all(e[m].equals(e.Player) for m in MODELS):
        raise ValueError("Conditional success changed")
    scores = read("metrics").query("segment=='all'")
    save("metrics", scores)
    print(
        scores.query("year=='all'")[["model", "log_loss", "brier", "auc", "ece", "accuracy"]]
        .round(6)
        .to_string(index=False)
    )
    comparisons = []
    for i, name in enumerate(MODELS):
        for ref in dict.fromkeys(["HB3", "Player", MODELS[max(0, i - 1)]]):
            if name != ref:
                comparisons.append(
                    dict(model=name, reference=ref, **paired(g, name, ref, out.config["research"]))
                )
    save("pairs", pd.DataFrame(comparisons))
    policy = read("reference_strategy")
    save("policy", policy)
    print(policy.pivot(index="model", columns="year", values="final").round(2))
    grid = read("bankroll").pivot(
        index=["year", "fraction", "edge", "cap"], columns="model", values="final"
    )[MODELS]
    if grid.shape != (90, len(MODELS)) or grid.isna().any().any():
        raise ValueError("Incomplete strategy comparison")
    save("balances", grid.round(2).reset_index())
    tags, _ = second_sources(out, 3)
    line = pd.read_csv(out.source(FEATURES / "line.csv")).set_index(
        ["game_id", "team"], verify_integrity=True
    )
    records = []
    for year, batch in g.groupby("year"):
        f = f"{year}_Player.csv"
        if out.source(folder / f).read_bytes() != out.source(control / f).read_bytes():
            raise ValueError(f"Unmatched Player control {year}")
        games = matches().loc[batch.game_id]
        keys = list(zip(np.repeat(games.index, 2), games[["raw_home", "raw_away"]].values.ravel()))
        top = leader(line.loc[keys, SLOTS].to_numpy(), tags[tags.year < year])
        for name in MODELS:
            audit, path = (direct, follow) if name in MODELS[-2:] else (primary, folder)
            counters = (
                np.load(out.source(audit / f"{year}_{name}.npy")).reshape(-1, 3, 6)[top].sum(0)
            )
            s = pd.read_parquet(out.source(path / f"slots_{year}_{name}.parquet"))
            j = s.slot >= 10
            records.append(
                dict(
                    year=year,
                    model=name,
                    starts=counters[0],
                    free=counters[1],
                    called=counters[2],
                    lone=counters[3],
                    lone_free=counters[4],
                    lone_called=counters[5],
                    appearances=s.exposure_expected.sum(),
                    joker_appearances=s[j].exposure_expected.sum(),
                    attempts=s.attempts_expected.sum(),
                    joker_attempts=s[j].attempts_expected.sum(),
                    successes=s.successes_expected.sum(),
                    joker_successes=s[j].successes_expected.sum(),
                )
            )
    save("roles", pd.DataFrame(records))
    out.finish("Player annual controls reproduced. Frozen conditional scoring rates verified.")


if __name__ == "__main__":
    main()
