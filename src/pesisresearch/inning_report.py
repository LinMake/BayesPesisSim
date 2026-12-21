"""Check FourthOpen parity and summarize regulation decisions and forecasts."""
import numpy as np
import pandas as pd
from .common import Snapshot
from .joint_matches import ROOT, completed
from .inning_policy import MODELS, PARENT, SEEDS, METRICS
from .fourth_order_report import validate_structure, evaluation


def summarize(data, dims):
    """Pool opportunity counts before calculating rates. Keep recorded outs separate."""
    a = data.copy()
    for slot in (10, 11, 12):
        a[f"j{slot}"] = a.n.where(a.slot == slot, 0)
    a["joker"] = a.n.where(a.slot > 9, 0)
    values = METRICS + ["joker", "j10", "j11", "j12", "made", "recorded_first"]
    z = a.groupby(["model", "inning", *dims])[values].sum(min_count=1).reset_index()
    z.inning += 1
    z["first_rate"] = z.first_out / z.zero_out
    z["out_rate"] = z.added / z.n
    z["jump_rate"] = z.skipped / z.skip_seen
    z["joker_rate"] = z.joker / z.n
    for slot in (10, 11, 12):
        z[f"share{slot}"] = z[f"j{slot}"] / z.joker
    return z


def main():
    out = Snapshot("InningComparison")

    def read(key, folder):
        return pd.read_csv(out.source(folder / (key + ".csv")))

    def save(name, table):
        out.write(name, pd.DataFrame(table).round(8))

    sim = completed(ROOT, "InningPolicySim0")
    archive = completed(ROOT, "FourthOrderSim0")
    audit = completed(ROOT, "InningPolicyAudit0")
    g = read("forecasts", sim)
    if len(g) != 900 or not g.game_id.is_unique:
        raise ValueError("Unexpected coverage")
    for year in range(2023, 2027):
        f = f"{year}_FourthOpen.csv"
        if out.source(sim / f).read_bytes() != out.source(archive / f).read_bytes():
            raise ValueError("Control changed")
    validate_structure(out, read, save, g, audit, MODELS)
    data = read("sequences", audit)
    yearly = summarize(data, ["year"])
    for year, batch in g.groupby("year"):
        for name in MODELS:
            with np.load(out.source(audit / f"{year}_{name}.npz")) as f:
                z = f["counts"][~batch.game_id.isin([76284, 76412]).to_numpy()].sum((0,1))
            rows = yearly[(yearly.year == year) & (yearly.model == name)]
            np.testing.assert_allclose(rows.n, z[:, 57:61].sum(0))
            np.testing.assert_allclose(rows.runs, z[:4, 73])
    save("yearly", yearly)
    save("innings", summarize(data, []))
    save("sequence", summarize(data, ["band"]))
    first = data[data.inning == 0]
    save("first_slots", first.groupby(["model", "band", "slot"])[
        ["n", "zero_out", "first_out", "added", "runs"]].sum().reset_index())

    pairs = list(PARENT.items()) + [("FirstAll", "FourthOpen")]
    keys, join, evaluate, finish = evaluation(out, read, save, g, sim, MODELS, lambda _: pairs)
    evaluate(0, g, MODELS)
    frames, checks = [], []
    for i in SEEDS:
        frame = g[keys].copy()
        join(frame, completed(ROOT, f"FourthOrderSim{i}"), ["FourthOpen"], i)
        join(frame, completed(ROOT, f"InningPolicySim{i}"), MODELS[1:], i)
        a = read("sequences", completed(ROOT, f"InningPolicyAudit{i}"))
        pd.testing.assert_frame_equal(data[data.model == "observed"].reset_index(drop=True),
                                      a[a.model == "observed"].reset_index(drop=True))
        checks.append(summarize(a[a.model != "observed"], []).assign(seed=i))
        evaluate(i, frame, MODELS)
        frames.append(frame[MODELS].to_numpy())
    avg = g[keys].copy()
    avg[MODELS] = np.mean(frames, axis=0)
    evaluate("mean", avg, MODELS)
    finish()
    save("repeat_innings", pd.concat(checks))
    out.finish("Control, innings, odds, seeds and ledgers checked.")


if __name__ == "__main__":
    main()
