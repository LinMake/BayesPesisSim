"""Aggregate exposure, transition, match and settlement checks for ReachOrder."""
import numpy as np
import pandas as pd
from bayespesissim.betting.bankroll import settle
from bayespesissim.config import MODEL, REPLAY
from .common import Snapshot
from .hold_report import repeats
from .joint_matches import ROOT, completed
from .metrics import paired
from .reach_rotation import MODELS, PARENT, COLUMNS
from .turns import HALF


def audit_first(out, ids):
    """Distinguish a recorded batter on first from the destination used in simulation."""
    keys = HALF + ["appearance", "batter"]
    s = pd.read_parquet(out.source(MODEL / "states.parquet"))
    # Match hitter.evidence's exclusion of two special continuation fixtures.
    s = s[s.game_id.isin(ids) & ~s.game_id.isin([76284, 76412])
          & (s.period < 2) & (s["mask"] == 0)].copy()
    a = pd.concat([pd.read_parquet(out.source(f), columns=keys+["first_after"])
                   for f in sorted((REPLAY / "plays").glob("*.parquet"))])
    seen = a[a.batter.eq(a.first_after) & a.batter.notna()][keys].drop_duplicates()
    d = s.merge(seen.assign(touched=True), on=keys, how="left", validate="1:1")
    d["touch"] = d.touched.eq(True)
    d["destination"] = d.t % 8
    return d.groupby(["year", "slot", "touch", "destination"]).size().rename("n").reset_index()


def summarize(f):
    tables = []
    for cols in [[], ["slot"], ["year"], ["band"], ["slot", "band"]]:
        d = f.groupby(["model", *cols])[COLUMNS].sum().reset_index()
        d["empty"] = d[["empty0", "empty1", "empty2"]].sum(axis=1)
        d["created"] = d[["first0", "first1", "first2"]].sum(axis=1)
        d["rate"] = d.created / d["empty"].replace(0, np.nan)
        d["open_later"] = d[["open1", "open2", "open3"]].sum(axis=1)
        d["identified"] = d[[f"shift{i}" for i in range(9)]].sum(axis=1)
        d["next_rate"] = d.shift0 / d.identified.replace(0, np.nan)
        d["same_rate"] = d.shift8 / d.identified.replace(0, np.nan)
        d["slice"] = "_".join(cols) or "all"
        tables.append(d)
    return pd.concat(tables, ignore_index=True)


def main():
    out = Snapshot("ReachOrderComparison")
    sim = completed(ROOT, "ReachOrderSim0")
    audit = completed(ROOT, "ReachOrderAudit0")
    archive = completed(ROOT, "JointMatchSim")

    def read(name, folder=sim):
        return pd.read_csv(out.source(folder / (name + ".csv")))

    def save(name, table):
        out.write(name, pd.DataFrame(table).round(8))

    for year in range(2023, 2027):
        file = f"{year}_TrackRun2.csv"
        if out.source(sim / file).read_bytes() != out.source(archive / file).read_bytes():
            raise ValueError(f"{file} changed")
    g = read("forecasts")
    if len(g) != 900 or g.game_id.duplicated().any() or g[MODELS].isna().any().any():
        raise ValueError("Check match coverage")
    pairs = []
    for name, prev in PARENT.items():
        refs = [prev, MODELS[0]] + (["ReachSlot"] if name == "Combined" else [])
        for ref in dict.fromkeys(refs):
            if g[name].equals(g[ref]):
                raise ValueError("Inactive " + name)
            pairs.append(dict(model=name, reference=ref, primary=ref == prev,
                              **paired(g, name, ref, out.config["research"])))
    save("pairs", pairs)
    save("metrics", read("metrics").query("segment == 'all'"))
    save("offsets", read("offsets", audit))
    counts = read("counts", audit)
    freq = summarize(counts)
    obs = freq[freq.model == "observed"]
    exposure = audit_first(out, g.game_id)
    save("evidence", exposure)
    expected = obs[obs["slice"] == "year"].set_index("year")
    np.testing.assert_allclose(exposure.groupby("year").n.sum(), expected["empty"])
    np.testing.assert_allclose(exposure.query("destination == 1").groupby("year").n.sum(),
                               expected.created)
    save("frequencies", freq)
    errors = []
    for level in ["band", "slot", "slot_band"]:
        actual = obs[obs["slice"] == level].set_index(level.split("_"))
        for model in MODELS:
            pred = freq[(freq.model == model) & (freq["slice"] == level)].set_index(
                level.split("_")).reindex(actual.index)
            active = actual["empty"].gt(0)
            if pred.loc[active, "rate"].isna().any():
                raise ValueError("Missing predicted exposure")
            errors.append(dict(
                model=model, stratify=level,
                weighted_rate_mae=np.average(abs(pred.rate[active]-actual.rate[active]),
                                             weights=actual["empty"][active]),
                empty_abs=(pred["empty"]-actual["empty"]).abs().sum(),
                created_abs=(pred.created-actual.created).abs().sum(),
                lone_abs=(pred.lone-actual.lone).abs().sum(),
                opener_abs=(pred.open_later-actual.open_later).abs().sum()))
    save("errors", errors)
    data = read("prices")
    cols = ["game_id", "day", "result", "odds_home", "odds_away"]
    pd.testing.assert_frame_equal(data[cols], read("prices", archive)[cols])
    data.day = pd.to_datetime(data.day)
    clean = data[data.payout <= 1].sort_values(["day", "game_id"]).set_index("game_id")
    filtered = []
    for year, part in [("all", clean), *clean.groupby("year")]:
        for model in MODELS:
            _, path = settle(part, part[model], 1-part[model], .1, .05, .25, 1000)
            filtered.append(dict(model=model, year=str(year), filtered=path.iloc[-1]))
    policy = read("reference_strategy")
    save("policy", policy.merge(pd.DataFrame(filtered), on=["year", "model"], validate="1:1"))
    grid = read("bankroll").pivot(index=["year", "fraction", "edge", "cap"],
                                  columns="model", values="final")[MODELS]
    if grid.shape != (90, len(MODELS)) or not np.isfinite(grid.to_numpy()).all():
        raise ValueError("Incomplete betting grid")
    save("grid", grid.round(2).reset_index())
    repeats(out, read, save, data, grid, study="ReachOrder", challenger="OpenOrder")
    out.finish("Control reproduced. Empty-start destinations reconcile with replay.")


if __name__ == "__main__":
    main()
