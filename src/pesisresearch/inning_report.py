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
    pairs = list(PARENT.items()) + [("FirstAll", "FourthOpen")]
    compare("InningPolicy", "InningComparison", MODELS, pairs)


def compare(label, report, models, pairs, diagnostics=None, clocks=(),
            archive_label="FourthOrder", extra_control=False):
    out = Snapshot(report)

    def read(key, folder):
        return pd.read_csv(out.source(folder / (key + ".csv")))

    def save(name, table):
        out.write(name, pd.DataFrame(table).round(8))

    sim = completed(ROOT, label + "Sim0")
    archive = completed(ROOT, archive_label + "Sim0")
    audit = completed(ROOT, label + "Audit0")
    g = read("forecasts", sim)
    if len(g) != 900 or not g.game_id.is_unique:
        raise ValueError("Unexpected coverage")
    for year in range(2023, 2027):
        f = f"{year}_{models[0]}.csv"
        if out.source(sim / f).read_bytes() != out.source(archive / f).read_bytes():
            raise ValueError("Control changed")
    validate_structure(out, read, save, g, audit, models, clocks)
    if diagnostics:
        diagnostics(read, save, audit)
    data = read("sequences", audit)
    yearly = summarize(data, ["year"])
    for year, batch in g.groupby("year"):
        for name in models:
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

    keys, join, evaluate, finish = evaluation(out, read, save, g, sim, models, lambda _: pairs)
    names = models + (["FourthOpen"] if extra_control else [])
    if extra_control:
        join(g, completed(ROOT, "FourthOrderSim0"), ["FourthOpen"], 0)
    evaluate(0, g, names)
    frames, checks = [], []
    for i in SEEDS:
        frame = g[keys].copy()
        join(frame, completed(ROOT, f"{archive_label}Sim{i}"), models[:1], i)
        if extra_control:
            join(frame, completed(ROOT, f"FourthOrderSim{i}"), ["FourthOpen"], i)
        join(frame, completed(ROOT, f"{label}Sim{i}"), models[1:], i)
        a = read("sequences", completed(ROOT, f"{label}Audit{i}"))
        pd.testing.assert_frame_equal(data[data.model == "observed"].reset_index(drop=True),
                                      a[a.model == "observed"].reset_index(drop=True))
        checks.append(summarize(a[a.model != "observed"], []).assign(seed=i))
        evaluate(i, frame, names)
        frames.append(frame[names].to_numpy())
    avg = g[keys].copy()
    avg[names] = np.mean(frames, axis=0)
    evaluate("mean", avg, names)
    finish()
    save("repeat_innings", pd.concat(checks))
    out.finish("Control, innings, odds, seeds and ledgers checked.")


if __name__ == "__main__":
    main()
