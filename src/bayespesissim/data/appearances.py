"""Data utilities for appearances."""
from pathlib import Path
import pandas as pd, numpy as np
from bayespesissim.config import REPLAY as REPLAY_DIR

FEATURE_DIR = REPLAY_DIR.parent / "match_sim"

HALF_KEYS = ["game_id", "period", "inning", "turn"]


def run():
    """Run this stage against the configured archive and write its diagnostics."""
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    fixtures_by_id = (
        pd.read_csv(REPLAY_DIR / "matches.csv").query("year>=2021").set_index("game_id")
    )
    q = pd.read_csv(REPLAY_DIR / "quality.csv").query("year>=2021 and period<3")
    q["home"] = q.team.eq(q.game_id.map(fixtures_by_id.raw_home))
    q["won"] = q.home.eq(q.game_id.map(fixtures_by_id.result))
    q["big"] = q.runs.ge(3)
    audit = []
    for name in ["all", "movement_screen", "strict_screen"]:
        a = q if name == "all" else q[q[name]]
        audit.append(
            dict(
                screen=name,
                halves=len(a),
                games=a.game_id.nunique(),
                **a[["runs", "pa", "big", "won", "home"]].mean(),
            )
        )
    pd.DataFrame(audit).to_csv(FEATURE_DIR / "bias.csv", index=False)
    print(pd.DataFrame(audit).to_string())
    p = pd.concat(
        [
            pd.read_parquet(f)
            for f in sorted((REPLAY_DIR / "plays").glob("*.parquet"))
            if int(f.name[:4]) >= 2021
        ],
        ignore_index=True,
    )
    p = p[p.period < 3].copy()
    reg = p[(p.announced | p.actions.str.startswith("skip")) & p.slot.between(1, 9)].copy()
    group = reg.groupby(["game_id", "period", "offense"])
    reg["prev"] = group.slot.shift()
    reg["within"] = group.inning.shift().eq(reg.inning)
    reg["gap"] = (reg.slot - reg.prev - 1) % 9
    reg["prior_skip"] = group.actions.shift().eq("skip")
    reg["prev_seq"] = group.sequence.shift()
    reg["repeated"] = reg.slot.eq(reg.prev)
    bad = reg[reg.gap.gt(0)].copy()
    bad.to_csv(FEATURE_DIR / "slot_changes.csv", index=False)
    print(bad.groupby(["within", "repeated", "prior_skip"]).size())
    print(bad[bad.within].groupby("gap").size())
    e = pd.read_csv(REPLAY_DIR / "exceptions.csv")
    e = e[e.reason.isin(["carry", "order"]) & e.game_id.isin(fixtures_by_id.index)].merge(
        reg, on=["game_id", "sequence"], how="left"
    )
    print(e.groupby(["reason", "gap"], dropna=False).size())
    e.to_csv(FEATURE_DIR / "warning_sample.csv", index=False)
    p["occ"] = sum(p[b + "_before"].notna().astype(int) for b in ["first", "second", "third"])
    pa = (
        p.groupby(HALF_KEYS + ["appearance"], sort=False)
        .agg(
            batter=("batter", "first"),
            pitcher=("pitcher", "first"),
            occ=("occ", "first"),
            outs=("outs_before", "first"),
            runs=("runs_added", "sum"),
            made=("outs_added", "sum"),
            slot=("slot", "first"),
            offense=("offense", "first"),
            ann=("announced", "max"),
        )
        .reset_index()
    )
    pa.to_csv(FEATURE_DIR / "pa.csv", index=False)
    line = []
    for (season, phase), g in fixtures_by_id.groupby(["season", "phase"]):
        for gid, h, a, sq, _ in pd.read_pickle(
            REPLAY_DIR / f"cache/game_info_{season}_{phase}.pickle"
        ):
            for tm, (order, arm) in zip([h, a], sq):
                line.append(
                    [gid, tm, arm[0] if len(arm) == 1 else None]
                    + [order.get(i) for i in range(1, 13)]
                )
    df = pd.DataFrame(line, columns=["game_id", "team", "arm"] + list(range(1, 13)))
    print(df.isna().sum())
    df.to_csv(FEATURE_DIR / "line.csv", index=False)


if __name__ == "__main__":
    run()
