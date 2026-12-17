"""Final reconciliation and regression checks against archived match labels."""
import numpy as np
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path
from bayespesissim.config import matches, REPLAY as REPLAY_DIR, AUDIT as AUDIT_DIR
from pathlib import Path
import pandas as pd


def run():
    """Run this stage against the configured archive and write its diagnostics."""
    fixtures_by_id = matches()
    official = pd.read_parquet(AUDIT_DIR / "checked_player_stats.parquet")
    rebuilt = pd.read_csv(AUDIT_DIR / "rebuilt.csv").set_index(["gid", "pid"]).astype(int)
    r = pd.read_csv(AUDIT_DIR / "identity.csv").set_index(["gid", "pid"])
    assert (
        len(r) == 24 * len(fixtures_by_id)
        and r.index.is_unique
        and r.groupby(level=0).size().eq(24).all()
    )
    assert r.loc[official.index].tm.eq(official.tm).all()
    delta = rebuilt.loc[official.index] - official[rebuilt.columns]
    assert len(delta.columns) == 44 and not delta.isna().any().any()
    bad = delta.ne(0).any(axis=1)
    assert set(delta.index.get_level_values(0)[bad]) == {39571, 128962, 128913}
    assert delta.ne(0).sum().sum() == 20
    assert delta.turns_at_bat.eq(0).all()
    missing = r[r._merge.eq("left_only")]
    missing.to_csv(AUDIT_DIR / "missing.csv")
    r["absent"] = r._merge.eq("left_only")
    r["diff"] = bad.reindex(r.index, fill_value=False)
    r["alias"] = r.native.ne(r.raw_id) & ~r.absent
    r["exact"] = ~(r.absent | r["diff"])
    r["aggregate_issue"] = (
        pd.read_csv(AUDIT_DIR / "internal.csv")
        .set_index(["gid", "pid"])
        .inconsistent.reindex(r.index, fill_value=False)
    )
    r["missing_position"] = r.pitcher & r.defensive_position.isna()
    s = r.groupby("year")[
        ["absent", "diff", "exact", "alias", "aggregate_issue", "missing_position"]
    ].sum()
    s["complete_games"] = r.groupby(level=0).exact.all().groupby(fixtures_by_id.year).sum()
    s["games"] = fixtures_by_id.groupby("year").size()
    s.to_csv(AUDIT_DIR / "by_year.csv")
    r.groupby(level=0)[
        ["absent", "diff", "exact", "alias", "aggregate_issue", "missing_position"]
    ].sum().join(
        fixtures_by_id[
            [
                "year",
                "day",
                "phase",
                "order",
                "carry",
                "unresolved_end",
                "snapshot",
                "joker_repeat",
                "extra_out",
                "skip_with_runners",
                "placeholder",
            ]
        ]
    ).to_csv(
        AUDIT_DIR / "by_game.csv"
    )
    print(s.to_string())
    print("missing with appearances", missing.turns_at_bat.gt(0).sum())
    print("games clean", s.complete_games.sum())
    print(
        "unfiltered contradictions",
        len(pd.read_csv(AUDIT_DIR / "differences.csv")[["gid", "pid"]].drop_duplicates()),
    )
    print(
        "excluded from strict movement screen",
        pd.read_csv(REPLAY_DIR / "quality.csv").query("period<3 and year>=2021").end.value_counts(),
    )
    p = pd.read_parquet(AUDIT_DIR / "events.parquet")
    special = (
        (p.period == 2)
        & p.gid.map(fixtures_by_id.phase).eq(1)
        & p.gid.map(fixtures_by_id.year).ge(2024)
    )
    print("extra", p[special].groupby("gid").start.sum().gt(0).sum(), p[special].gid.nunique())
    print("missing pitcher official field", r.missing_position.sum())
    print(
        "matches without any official position",
        r.groupby(level=0).defensive_position.count().eq(0).sum(),
    )
    print("malformed totals", r.aggregate_issue.sum())
    print("unmapped IDs", r.native.nunique(), r.index.get_level_values(1).nunique())
    for c in [
        "runs",
        "scorings",
        "homeruns",
        "turns_at_bat",
        "scoring_contest_runs",
        "batpe_total_succeeded",
    ]:
        print(c, official[c].sum(), rebuilt[c].sum())
    assert pd.read_csv(AUDIT_DIR / "sub_issues.csv").empty
    assert (
        pd.read_csv(AUDIT_DIR / "unknown_actor.csv").empty
        and pd.read_csv(AUDIT_DIR / "unknown_b.csv").empty
    )
    print("PASS")
