"""Check recorded returns, exact skip sequences and matched simulation streams."""
import numpy as np
import pandas as pd
from bayespesissim.config import MODEL
from .common import Snapshot
from .late_order import MODELS, COLS, history, SEEDS
from .inning_policy import annotate
from .inning_report import compare
from .joint_matches import ROOT, completed
from .order_clock import CLOCK


def audit_history():
    out = Snapshot("LateReplay")
    raw = pd.read_parquet(out.source(MODEL/"states.parquet"))
    a = annotate(raw[(raw.period < 2) & ~raw.game_id.isin([76284,76412])])
    d = history(out, a)
    d = d[d.year.between(2023,2026)].copy()
    if len(d) != 122296:
        raise ValueError("Check replay coverage")
    d["same_slot"] = d.open_slot.eq(d.slot)
    d["substitution"] = d.same_slot & ~d.returns
    out.write("interruptions", d[d.links].groupby(["year","interrupted"])[
        ["n","same_slot","returns","substitution"]].sum().reset_index())
    a = d[d.anchored & (d.slot <= 9)].copy()
    a["positive"] = a.gap.gt(0)
    a["confirmed"] = a.gap*a.marked
    out.write("gaps", a.groupby(["year","eligible_gap","clean"])[
        ["n","positive","marked","gap","confirmed"]].sum().reset_index())
    d = d[d.clean & d.left.between(1,12)]
    out.write("replay", d.groupby(["year","left"])[COLS].sum().reset_index())
    out.finish("Reconstructed regulation returns and within-half gaps.")


def diagnostics(read, save, audit):
    replay = completed(ROOT, "LateReplay")
    for name in ("gaps","interruptions"):
        save(name,read(name,replay))
    expected = read("replay", replay).set_index(["year","left"])[COLS].sort_index()
    totals, repeats = [], []
    for i in [0,*SEEDS]:
        folder = completed(ROOT, f"LateOrderAudit{i}")
        z = read("depth", folder)
        observed = z[z.model == "observed"].set_index(["year","left"])[COLS].sort_index()
        pd.testing.assert_frame_equal(expected, observed, check_dtype=False)
        clock = read("clock", folder)
        if i:
            baseline = read("clock", completed(ROOT,f"CleanClockAudit{i}"))
            clock = pd.concat([clock,baseline])
        totals.append(clock.groupby(["model","year"])[CLOCK].sum().reset_index().assign(seed=i))
        if not i:
            save("yearly_depth",z)
            save("depth",z.groupby(["model","left"])[COLS].sum().reset_index())
        z = z[z.model != "observed"]
        if (z.terminal > z.out+1e-8).any() or (z.returns > z.links+1e-8).any():
            raise ValueError("Invalid nested counts")
        repeats.append(z[z.left <= 3].groupby(["model","left"])[COLS].sum().reset_index().assign(seed=i))
    save("repeat_depth",pd.concat(repeats))
    save("clock",pd.concat(totals))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit_history()
    else:
        pairs = list(zip(MODELS[1:],MODELS[:-1]))
        pairs += [(m,MODELS[0]) for m in MODELS[2:]] + [(m,"FourthOpen") for m in MODELS]
        compare("LateOrder","LateComparison",MODELS,pairs,diagnostics,MODELS,
                archive_label="CleanClock",extra_control=True)
