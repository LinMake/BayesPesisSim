"""Rebuild player credits from event groups independently of player_info."""
from pathlib import Path
import pandas as pd
from collections import Counter, defaultdict
from bayespesissim.config import REPLAY as REPLAY_DIR

AUDIT_DIR = REPLAY_DIR.parent / "integrity"
from bayespesissim.config import matches


def build():
    """Derive the next analysis table while retaining source identifiers."""
    AUDIT_DIR.mkdir(exist_ok=True)
    m = matches()
    events = []
    roster = []
    counts = Counter()
    subs = []
    extra = []
    for (season, phase), g in m.groupby(["season", "phase"]):
        for gid, h, a, line, stream in pd.read_pickle(
            REPLAY_DIR / f"cache/game_info_{season}_{phase}.pickle"
        ):
            if gid not in g.index:
                continue
            for tm, (order, arm) in zip([h, a], line):
                for pos, pid in order.items():
                    roster.append([gid, tm, pid, pos, pid in arm])
            last = None
            pairs = set()
            for seq, (k, p, i, t, tm, b, hn, pair, src, cx, cy, ev) in enumerate(stream):
                for e in ev:
                    if e[5]:
                        subs.append(
                            [gid, seq, e[5]["team"], str(e[5]["newLineUp"]), e[5].get("pitcher")]
                        )
                if k not in ("o", "he", "osc", "x"):
                    for snap, s, names, people, words, change, announce in ev:
                        if announce or set(s) & {
                            "score",
                            "out",
                            "pointhitf",
                            "pointhits",
                            "tailhits",
                            "homerun",
                        }:
                            extra.append(
                                [
                                    gid,
                                    seq,
                                    k,
                                    p,
                                    tm,
                                    b,
                                    people[0] if people else None,
                                    announce,
                                    str(s),
                                ]
                            )
                    if k not in ("is", "w"):
                        continue
                if last != (p, i, t):
                    bases = [None] * 3
                    last = (p, i, t)
                for sub, (snap, s, names, people, words, change, announce) in enumerate(ev):
                    who = people[0] if people else None
                    if k == "osc":
                        runner = snap[3] if snap else None
                        start = (i, t, pair) not in pairs
                        pairs.add((i, t, pair))
                        if start or "oscscore" in s:
                            events.append(
                                [
                                    gid,
                                    seq,
                                    src,
                                    p,
                                    i,
                                    t,
                                    tm,
                                    b,
                                    runner,
                                    "osc",
                                    int(start),
                                    s.get("oscscore", 0),
                                    s.get("osctype", -1),
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                ]
                            )
                        if "oscscore" in s:
                            counts["osc", str(names), s.get("osctype")] += 1
                        continue
                    target = next(
                        (
                            j
                            for j, z in enumerate(
                                ["ykköspesälle", "kakkospesälle", "kolmospesälle", "kotipesään"]
                            )
                            if z in words
                        ),
                        -1,
                    )
                    if "homerun" in s:
                        target = 2
                    primary = s.get("pointhits", s.get("pointhitf", -1))
                    tail = s.get("tailhits", -1)
                    out = "out" in s
                    caught = "haavoittui" in names
                    scored = any(f in s for f in ("score", "walkscore", "wtscore"))
                    if (
                        announce
                        or primary >= 0
                        or tail >= 0
                        or out
                        or caught
                        or scored
                        or "homerun" in s
                        or target >= 0
                    ):
                        action = "|".join(names)
                        counts[action, primary >= 0, tail >= 0, out, caught] += 1
                        events.append(
                            [
                                gid,
                                seq,
                                src,
                                p,
                                i,
                                t,
                                tm,
                                b,
                                who,
                                action,
                                int(announce),
                                primary,
                                tail,
                                target,
                                int(out),
                                int(caught),
                                int("score" in s),
                                int(scored),
                                int("homerun" in s),
                                int("pointhits" in s),
                                int("pointhitf" in s),
                            ]
                        )
                    if snap:
                        bases = snap[1:4]
    df = pd.DataFrame(
        events,
        columns="gid seq source period inning turn tm b actor action start point tail target out caught rbi run hr success fail".split(),
    )
    df.to_parquet(AUDIT_DIR / "events.parquet")
    pd.DataFrame(extra, columns="gid seq kind period tm b actor start stats".split()).to_csv(
        AUDIT_DIR / "extra.csv", index=False
    )
    pd.DataFrame(roster, columns="gid tm pid pos pitcher".split()).to_csv(
        AUDIT_DIR / "roster.csv", index=False
    )
    pd.DataFrame(subs, columns="gid seq tm order arm".split()).to_csv(
        AUDIT_DIR / "subs.csv", index=False
    )
    print(len(df), counts.most_common(24))


if __name__ == "__main__":
    build()
