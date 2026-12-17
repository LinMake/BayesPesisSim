"""Replay selected historical games with nested actions enabled. Outputs are isolated."""
import pandas as pd
from bayespesissim.config import matches, AUDIT as AUDIT_DIR, REPLAY as REPLAY_DIR
from bayespesissim.reconstruction.replay import replay
from collections import Counter
import ast, numpy as np


def run():
    """Run this stage against the configured archive and write its diagnostics."""
    fixtures_by_id = matches()
    extra = pd.read_csv(AUDIT_DIR / "extra.csv")
    # Test announcements alone. Nested movement credits can be stored in
    # nonchronological groups and cannot safely be inserted at group time.
    keys = set(zip(extra[extra.start].gid, extra[extra.start].seq))
    rows = []
    transitions = []
    for (season, phase), g in fixtures_by_id.groupby(["season", "phase"]):
        if not set(g.index).intersection(extra.gid):
            continue
        for game in pd.read_pickle(REPLAY_DIR / f"cache/game_info_{season}_{phase}.pickle"):
            gid = game[0]
            if gid not in set(extra.gid):
                continue
            for i, x in enumerate(game[-1]):
                if (gid, i) in keys:
                    game[-1][i] = ("o", *x[1:])
            scores, result, seen, hh, ev, cc, flags, ee = replay(
                game, g.at[gid, "year"], phase, True
            )
            assert scores == g.loc[gid, "rh1 ra1 rh2 ra2 rhs ras rhc rac".split()].tolist()
            assert result == g.at[gid, "result"]
            for k in [
                "order",
                "carry",
                "unannounced",
                "snapshot",
                "absent_actor",
                "occupied",
                "unresolved_end",
                "joker_repeat",
                "after_third",
                "skip_with_runners",
            ]:
                rows.append([gid, k, g.at[gid, k], flags[k]])
            from bayespesissim.reconstruction.replay import FIELDS

            transitions.append(pd.DataFrame(ev, columns=FIELDS))
    assert set(extra.gid) == set(x[0] for x in rows)
    d = pd.DataFrame(rows, columns=["gid", "flag", "before", "after"])
    d.to_csv(AUDIT_DIR / "replay_checks.csv", index=False)
    pd.concat(transitions).to_parquet(AUDIT_DIR / "replayed_games.parquet", index=False)
    print(d.groupby("flag")[["before", "after"]].sum())
    subs = pd.read_csv(AUDIT_DIR / "subs.csv")
    r = pd.read_csv(AUDIT_DIR / "roster.csv")
    teams = r.groupby(["gid", "tm"]).pid.apply(set).to_dict()
    failures = []
    for x in subs.itertuples():
        order = [int(i) for i in ast.literal_eval(x.order) if i and str(i).isdigit()]
        roster = teams.get((x.gid, x.tm), set())
        if set(order) != roster or len(order) != len(set(order)) or x.arm not in order:
            failures.append(
                [
                    x.gid,
                    x.seq,
                    x.tm,
                    len(order),
                    len(set(order)),
                    str(set(order) - roster),
                    str(roster - set(order)),
                    x.arm in order,
                ]
            )
    pd.DataFrame(
        failures, columns="gid seq tm length distinct outside omitted arm_in_order".split()
    ).to_csv(AUDIT_DIR / "sub_issues.csv", index=False)
    print("substitutions", len(subs), "warnings", len(failures))


if __name__ == "__main__":
    run()
