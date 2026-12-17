"""Compare event-derived credits to archived player-match rows. Never impute absent official rows."""
import numpy as np, pandas as pd, sys
from bayespesissim.config import matches, REPLAY as REPLAY_DIR, AUDIT as AUDIT_DIR
from pathlib import Path
import pandas as pd


def run(data_root):
    """Run this stage against the configured archive and write its diagnostics."""
    fixtures_by_id = matches()

    ids = pd.read_pickle(data_root / "ml/player_id_dict.pickle")
    official = pd.read_pickle(data_root / "player_stats/player_info.pickle")
    official = (
        official.loc[official.match_id.isin(fixtures_by_id.index)]
        .rename(columns={"match_id": "gid", "player_id": "raw_id", "team_id": "official_team"})
        .copy()
    )
    roster = pd.read_csv(AUDIT_DIR / "roster.csv")
    key = ["gid", "pid"]
    roster["native"] = roster.pid
    roster.pid = roster.pid.map(ids)
    official["pid"] = official.raw_id.map(ids)
    for x in [roster, official]:
        assert not x.pid.isna().any() and not x.duplicated(key).any()
    r = roster.merge(official, on=key, how="outer", indicator=True, validate="1:1")
    r["year"] = r.gid.map(fixtures_by_id.year)
    r["day"] = r.gid.map(fixtures_by_id.day)
    print(r._merge.value_counts())
    print(
        "team mismatch",
        sum(r.tm.ne(r.official_team) & r._merge.eq("both")),
        "aliases",
        sum(r.native.ne(r.raw_id) & r._merge.eq("both")),
    )
    r = r.set_index(key)
    e = pd.read_parquet(AUDIT_DIR / "events.parquet")
    for col in ["b", "actor"]:
        e[col] = e[col].map(ids).fillna(e[col])
        ix = pd.MultiIndex.from_arrays([e.gid, e[col]])
        invalid = e[e[col].notna() & ~ix.isin(r[r.native.notna()].index)]
        print(col, "unknown", len(invalid))
        invalid.to_csv(AUDIT_DIR / f"unknown_{col}.csv", index=False)
        team = r.tm.reindex(ix).values
        print("wrong team", ((team != e.tm) & e.tm.notna() & e[col].notna()).sum())
    c = e[e.action == "osc"].copy()
    # Only resolved pairs earn tries. Use the actual pair at resolution
    # because the participants sometimes exchange roles after an announcement.
    contest = []
    for path in sorted((REPLAY_DIR / "plays").glob("*.parquet")):
        if int(path.name[:4]) < 2021:
            continue
        z = pd.read_parquet(
            path,
            columns=[
                "game_id",
                "sequence",
                "kind",
                "actions",
                "batter",
                "third_before",
                "inning",
                "turn",
                "pair_index",
            ],
        )
        z = z[(z.kind == "osc") & ~z.actions.str.contains("ei tapahtumaa")].copy()
        # Official credits count each recorded result. Preserve repeated pair
        # indices as an audit finding, not independent trials for simulation.
        contest.append(z)
    z = pd.concat(contest).rename(
        columns={"game_id": "gid", "third_before": "actor", "batter": "b"}
    )
    z[z.duplicated(["gid", "inning", "turn", "pair_index"], keep=False)].to_csv(
        AUDIT_DIR / "repeat_pairs.csv", index=False
    )
    for col in ["b", "actor"]:
        z[col] = z[col].map(ids)
    v = e[e.action != "osc"].copy()

    def grouped(x, col):
        """Sum event credits by fixture and canonical player."""
        return x.groupby(["gid", col]).sum(numeric_only=True).rename_axis(index=["gid", "pid"])

    def totals(x, col, fields):
        """Attach event credits to the designated batter or runner before aggregation."""
        z = pd.DataFrame(fields, index=x.index).astype(int)
        z["gid"] = x.gid
        z[col] = x[col]
        return grouped(z, col).drop(columns=["gid", col], errors="ignore")

    def combine(*dfs):
        out = pd.DataFrame(index=r.index)
        for x in dfs:
            out = out.add(x.reindex(r.index).fillna(0), fill_value=0)
        return out.fillna(0).astype(int)

    base = {}
    # The pre-2023 point-attempt totals exclude pickoffs. Keep actual
    # game outs in the ledger regardless of the statistical attribution.
    regular = v.action.eq("paloi")
    pick = v.action.eq("paloi kärpäsenä")
    point_out = (regular | (pick & v.gid.map(fixtures_by_id.year).ge(2023))) & v.out.eq(1)
    for i in range(4):
        p = v.point.eq(i)
        for name, value in [
            ("succeeded", p & v.success.eq(1)),
            ("caughts", p & v.caught.eq(1)),
            ("outs", p & point_out),
        ]:
            base[f"batpe_{name}_{i}"] = value.astype(int)
        if i == 3:
            base["batpe_succeeded_3"] += v.hr * v.point.ne(3)
        base[f"batpe_tries_{i}"] = sum(
            base[f"batpe_{s}_{i}"] for s in ["succeeded", "caughts", "outs"]
        )
    for s in ["succeeded", "caughts", "outs", "tries"]:
        base["batpe_total_" + s] = sum(base[f"batpe_{s}_{i}"] for i in range(4))
    tail = v["tail"].ge(0)
    primary = v.point.ge(0)

    def advance(prefix, success, out, caught):
        """Split attempts into successful advances, outs and catches."""
        return {
            prefix + "_succeeded": success,
            prefix + ("_out" if prefix == "runtadv" else "_outs"): out,
            prefix + "_caughts": caught,
            prefix + "_tries": success.astype(int) + out + caught,
        }

    adv = advance("batadv", base["batpe_total_succeeded"] + tail, point_out.astype(int), v.caught)
    failed_home = v.point.eq(3) & (regular | v.caught.eq(1))
    runner_out = v.out.eq(1) & ~(pick & v.gid.map(fixtures_by_id.year).lt(2023))
    p = combine(
        totals(
            v,
            "b",
            dict(
                **base,
                **adv,
                turns_at_bat=v.start,
                homeruns=v.hr,
                homeruns_tries=v.hr
                + ((regular | v.caught.eq(1)) & v.b.eq(v.actor) & v.target.eq(2)),
                scorings=v.rbi,
                scorings_tries=v.rbi + failed_home,
            ),
        ),
        totals(
            v,
            "actor",
            dict(
                runs=v.run + v.hr,
                runs_tries=v.run + v.hr + failed_home,
                **advance(
                    "runpadv",
                    v.success + v.hr * v.point.ne(3),
                    primary * point_out.astype(int),
                    primary * v.caught,
                ),
                **advance(
                    "runtadv", v.hr * 0, (~primary) * runner_out.astype(int), (~primary) * v.caught
                ),
            ),
        ),
        totals(v, "b", dict(runtadv_succeeded=tail, runtadv_tries=tail)),
        totals(
            c,
            "b",
            dict(
                scoring_contest_home_runs=c.point.eq(2),
                scoring_contest_scorings=c["tail"].isin([3, 4]),
            ),
        ),
        totals(z, "b", dict(scoring_contest_scorings_tries=~z.actions.str.contains("vapaa"))),
        totals(z, "actor", dict(scoring_contest_runs_tries=z.gid.notna())),
        totals(c, "actor", dict(scoring_contest_runs=c.point.gt(0))),
        totals(
            c,
            "b",
            dict(scoring_contest_runs=c.point.eq(2), scoring_contest_runs_tries=c.point.eq(2)),
        ),
    )
    p.to_csv(AUDIT_DIR / "rebuilt.csv")
    meta = [
        "year",
        "day",
        "tm",
        "native",
        "raw_id",
        "official_team",
        "pos",
        "original_number",
        "pitcher",
        "defensive_position",
        "_merge",
    ]
    r[meta].join(p[["turns_at_bat", "runs", "homeruns", "scorings"]]).to_csv(
        AUDIT_DIR / "identity.csv"
    )
    present = r._merge.eq("both") & r.tm.eq(r.official_team)
    ref = r.loc[present, p.columns].astype(int)
    calc = p.loc[present]
    diff = calc - ref
    print(
        "position mismatch",
        r[present].pos.ne(r[present].original_number).sum(),
        "pitcher",
        r[present].pitcher.ne(r[present].defensive_position.eq("L")).sum(),
    )
    dates = r.loc[present, "year"]
    summary = []
    for y in [0, *sorted(dates.unique())]:
        ix = dates.index if not y else dates.index[dates == y]
        delta = diff.loc[ix]
        summary.append(
            pd.DataFrame(
                dict(
                    year=y,
                    rows=len(ix),
                    different=delta.ne(0).sum(),
                    exact_fraction=delta.eq(0).mean(),
                    official=ref.loc[ix].sum(),
                    rebuilt=calc.loc[ix].sum(),
                    absolute_error=delta.abs().sum(),
                )
            )
        )
    pd.concat(summary).rename_axis("stat").to_csv(AUDIT_DIR / "stats.csv")
    print(summary[0][["different", "official", "rebuilt"]].to_string())
    long = diff.where(diff != 0).stack().rename("delta").to_frame()
    long.index.names = ["gid", "pid", "stat"]
    long["official"] = ref.stack().reindex(long.index)
    long["rebuilt"] = long.official + long.delta
    long.to_csv(AUDIT_DIR / "differences.csv")
    other = long.loc[
        ~long.index.get_level_values("stat").isin(["batpe_total_outs", "batpe_total_caughts"])
    ]
    other.to_csv(AUDIT_DIR / "review.csv")
    safe = ref.copy()
    for k in ["outs", "caughts"]:
        safe["batpe_total_" + k] = sum(ref[f"batpe_{k}_{i}"] for i in range(4))
    assert (
        safe.batpe_total_succeeded + safe.batpe_total_outs + safe.batpe_total_caughts
        == safe.batpe_total_tries
    ).all()
    safe.join(r[["year", "day", "tm", "native", "raw_id", "pos"]]).to_parquet(
        AUDIT_DIR / "checked_player_stats.parquet"
    )
    checks = pd.DataFrame(index=ref.index)
    for field in ["outs", "caughts", "succeeded", "tries"]:
        checks[field] = ref["batpe_total_" + field] - sum(
            ref[f"batpe_{field}_{i}"] for i in range(4)
        )
    checks["duplicated_failures"] = ref.batpe_total_outs.eq(
        ref.batpe_total_caughts
    ) & ref.batpe_total_outs.eq(ref.batpe_total_tries - ref.batpe_total_succeeded)
    checks["inconsistent"] = checks[["outs", "caughts"]].ne(0).any(axis=1)
    checks.join(r[["year", "day"]]).to_csv(AUDIT_DIR / "internal.csv")
    print(checks.groupby(dates).inconsistent.agg(["sum", "size"]))
    print("dates", r.loc[checks.index[checks.inconsistent], "day"].agg(["min", "max"]))
    print("missing", p.loc[~present].groupby(r.year)[["turns_at_bat", "runs", "scorings"]].sum())
