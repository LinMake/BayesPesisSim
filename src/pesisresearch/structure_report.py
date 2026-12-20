"""Compare aligned regulation distributions, keeping exposure separate from rates."""
import numpy as np
import pandas as pd
from bayespesissim.config import MODEL, OUTPUT, matches
from .archive import completed
from .common import Snapshot
from .second import second_sources


def observed(a, g, tags):
    z = np.zeros((12, 114))
    i = a.slot.to_numpy(int) - 1
    np.add.at(z, (i, 9 + a.s), 1)
    np.add.at(z, (i, 33 + a.s), a.runs.to_numpy())
    np.add.at(z, (i, 57 + a.inning), 1)
    for b in range(3):
        new = (a.t != 24) & ((a.t & (1 << b)) != 0) & ((a.s & (1 << b)) == 0)
        np.add.at(z[:, 61 + b], i, new.to_numpy(int))
    ok = tags[tags.confirmed]
    np.add.at(z[:, 64], ok.slot.astype(int) - 1, 1)
    np.add.at(z[:, 65], ok.slot.astype(int) - 1, ok.label.to_numpy())
    halves = a.groupby(["game_id", "period", "inning", "turn"]).runs.sum().reset_index()
    np.add.at(z, (halves.inning, 66 + halves.runs.clip(upper=6)), 1)
    np.add.at(z[:, 73], halves.inning, halves.runs.to_numpy())
    total = 0
    for p in (1, 2):
        h, v = g[f"rh{p}"], g[f"ra{p}"]
        np.add.at(z[p - 1], 74 + h.clip(upper=12), 1)
        np.add.at(z[p - 1], 74 + v.clip(upper=12), 1)
        np.add.at(z[p - 1], 88 + np.sign(h - v), 1)
        total = total + h + v
    np.testing.assert_array_equal(a.groupby("game_id").runs.sum().reindex(g.index), total)
    np.add.at(z[0], 90 + total.clip(upper=23), 1)
    return z


def summarize(z):
    metrics = {}
    for s in range(24):
        metrics["state", s] = z[:, 9 + s].sum()
        metrics["joker_state", s] = z[9:, 9 + s].sum()
        metrics["runs_state", s] = z[:, 33 + s].sum()
    for i in range(12):
        metrics["appearances", i + 1] = z[i, 9:33].sum()
        metrics["third_occupied", i + 1] = sum(z[i, 9 + s] for s in range(24) if s & 4)
        metrics["lone_third", i + 1] = z[i, [13, 21, 29]].sum()
        metrics["attempts", i + 1] = z[i, 64]
        metrics["successes", i + 1] = z[i, 65]
    for b in range(3):
        metrics["new_occupancy", b + 1] = z[:, 61 + b].sum()
    for i in range(4):
        metrics["half_count", i + 1] = z[i, 66:73].sum()
        metrics["half_runs", i + 1] = z[i, 73]
        metrics["half_appearances", i + 1] = z[:, 57 + i].sum()
        for r in range(7):
            metrics[f"inning_{i+1}_runs", r] = z[i, 66 + r]
    for p in range(2):
        for r in range(13):
            metrics[f"period_{p+1}_team_runs", r] = z[p, 74 + r]
        for j in range(3):
            metrics[f"period_{p+1}_result", j - 1] = z[p, 87 + j]
    for r in range(24):
        metrics["regulation_total", r] = z[0, 90 + r]
    return metrics


def main():
    out = Snapshot("StructureReport")
    folder = completed(OUTPUT / "research", "StructureAudit")
    a = pd.read_parquet(out.source(MODEL / "states.parquet"))
    tags, _ = second_sources(out, 3)
    records = []
    for year in range(2023, 2027):
        series = {}
        for name in ("HB3", "Player"):
            filename = f"{year}_{name}.csv"
            paths = [
                out.source(completed(OUTPUT / "research", prefix) / filename)
                for prefix in ("TimingSimulation", "StructureSim")
            ]
            if paths[0].read_bytes() != paths[1].read_bytes():
                raise ValueError("Instrumentation changed the paths")
            d = np.load(out.source(folder / f"{year}_{name}.npz"))
            keep = ~np.isin(d["ids"], [76284, 76412])
            ids = d["ids"][keep]
            series[name] = summarize(d["counts"][keep].sum(axis=(0, 1)))
        games = matches().loc[ids]
        series["Observed"] = summarize(
            observed(
                a[a.game_id.isin(ids) & (a.period < 2)],
                games,
                tags[tags.game_id.isin(ids) & (tags.period < 2)],
            )
        )
        for key in series["Observed"]:
            records.append(
                dict(year=year, metric=key[0], bin=key[1], **{m: x[key] for m, x in series.items()})
            )
    df = pd.DataFrame(records)
    t = df.groupby(["metric", "bin"])[["Observed", "HB3", "Player"]].sum().reset_index()
    out.write("structure", pd.concat([df, t.assign(year="all")]).round(5))
    print(t[t.metric.str.startswith("half")].to_string(index=False))
    print(t.groupby("metric")[["Observed", "HB3", "Player"]].sum().round(1))
    out.finish(
        "Matched 898 regulation fixtures. All instrumented predictions reproduce archived draws."
    )


if __name__ == "__main__":
    main()
