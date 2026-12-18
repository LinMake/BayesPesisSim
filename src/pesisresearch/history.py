"""Inventory catalogue phases and replay trusted local men's summer archives in isolation."""
from collections import Counter
import pandas as pd
from tqdm import tqdm
from bayespesissim.config import data_root, AUDIT
from bayespesissim.data.loading import ArchiveReader, compact
from bayespesissim.reconstruction.replay import replay
from .common import Snapshot


SCORES = (
    "runs_home_first_period runs_away_first_period runs_home_second_period "
    "runs_away_second_period runs_home_super_inning runs_away_super_inning "
    "runs_home_scoring_contest runs_away_scoring_contes"
).split()


def inspect_game(g, row, players, aliases, problems, tags):
    """Check observable credits separately from movement order. Never infer intent."""
    year, phase = row["year"], row["phase"]
    gid, home, away, lineups, groups = compact(g)
    row.update(
        groups=len(groups),
        stadium=int(bool(getattr(g, "stadium", None))),
        weather=int(getattr(g, "weather_obs", None) is not None),
        lineups_ok=all(set(order) == set(range(1, 13)) for order, _ in lineups),
        pitchers_ok=all(len(arm) == 1 for _, arm in lineups),
    )
    roster = {}
    starts = Counter()
    seen = set()
    for team, (order, _) in zip((home, away), lineups):
        for slot, raw in order.items():
            pid = aliases.get(raw)
            if pd.isna(pid) or pid in roster:
                problems.append(
                    dict(**row_key(row), raw=raw, reason="unmapped_or_duplicate_player")
                )
                row["lineups_ok"] = False
                continue
            roster[pid] = (team, slot, raw)
    counts = Counter()
    # compact() collapses repeated stat keys. Count the original tags before doing so.
    for group in g.meta_stats or []:
        for event in group.get("events") or []:
            keys = [
                key
                for t in (event.get("texts") or [])
                if isinstance(t, dict) and t.get("type") == "stat"
                for key in t
                if key not in ("type", "hide")
            ]
            tags.update(keys)
            counts["repeated_tags"] += len(keys) - len(set(keys))
    for kind, period, inning, turn, team, batter, hit, pair, src, x, y, events in groups:
        if src is not None:
            counts["duplicate_group_ids"] += int(src in seen)
            seen.add(src)
        counts["coordinates"] += int(pd.notna(x) and pd.notna(y))
        counts["joker_groups"] += int(
            any(
                order.get(i) == batter and batter is not None
                for order, _ in lineups
                for i in (10, 11, 12)
            )
        )
        for bases, stats, names, people, words, sub, announce in events:
            counts["events"] += 1
            counts["snapshots"] += int(bases is not None)
            counts["substitutions"] += int(sub is not None)
            if announce and kind != "osc":
                starts[aliases.get(batter, batter)] += 1
            if bases:
                runners = [p for p in bases[1:4] if p is not None]
                counts["occupied_base_observations"] += len(runners)
                counts["unresolved_runner_ids"] += sum(
                    aliases.get(p) not in roster for p in runners
                )
    row.update(counts)
    row["announcements"] = sum(starts.values())
    row["unknown_batters"] = sum(n for p, n in starts.items() if p not in roster)
    row["matched_players"] = row["turn_differences"] = row["missing_players"] = 0
    for pid, (team, slot, raw) in roster.items():
        rec = players.get((gid, pid))
        issue = []
        if rec is None:
            row["missing_players"] += 1
            issue.append("missing_or_ambiguous_official")
        else:
            row["matched_players"] += 1
            if (
                pd.isna(rec.team_id)
                or pd.isna(rec.original_number)
                or rec.team_id != team
                or rec.original_number != slot
            ):
                issue.append("team_or_slot")
            if pd.isna(rec.turns_at_bat) or starts[pid] != rec.turns_at_bat:
                issue.append("announcement_count")
                row["turn_differences"] += 1
        if issue:
            problems.append(
                dict(
                    **row_key(row),
                    raw=raw,
                    pid=pid,
                    reason=",".join(issue),
                    announcements=starts[pid],
                    official=rec.turns_at_bat if rec else None,
                )
            )
    totals = [getattr(g, k, None) for k in SCORES]
    row["periods_present"] = all(pd.notna(v) for v in totals[:4])
    row["regulation_runs"] = sum(totals[:4]) if row["periods_present"] else None
    if not groups:
        row["error"] = "no event groups"
        return
    # The modern rule implementation is a diagnostic probe for earlier years.
    scores, winner, seen, halves, _, _, flags, errors = replay(
        (gid, home, away, lineups, groups), year, phase, False
    )
    official = [0 if pd.isna(v) else v for v in totals]
    for i, label in enumerate(("first", "second", "super", "contest")):
        row[label + "_difference"] = sum(abs(scores[j] - official[j]) for j in (2 * i, 2 * i + 1))
    row.update(
        score_ok=row["periods_present"]
        and list(scores) == [0 if pd.isna(v) else v for v in totals],
        winner_ok=winner is not None and winner == g.result,
        halves=len(halves),
        periods=",".join(map(str, sorted(seen))),
        warnings=len(errors),
        **{"flag_" + k: v for k, v in flags.items()},
    )


def row_key(row):
    return {k: row[k] for k in ("year", "season", "phase", "game_id")}


def official_index(data, out, ids, aliases):
    raw = pd.read_pickle(out.source(data / "player_stats/player_info.pickle"))
    fields = ["match_id", "player_id", "team_id", "original_number", "turns_at_bat"]
    cols = [f"batpe_{stat}_{i}" for stat in ("outs", "caughts") for i in range(4)]
    cols += ["batpe_total_outs", "batpe_total_caughts"]
    p = raw.loc[raw.match_id.isin(ids), fields + [k for k in cols if k in raw]].copy()
    del raw
    p["pid"] = p.player_id.map(aliases)
    bad = p.pid.isna() | p.duplicated(["match_id", "pid"], keep=False)
    out.write("official_id_issues", p[bad])
    if set(cols) <= set(p):
        for stat in ("outs", "caughts"):
            parts = p[[f"batpe_{stat}_{i}" for i in range(4)]].sum(axis=1, min_count=4)
            p[stat + "_conflict"] = parts.notna() & parts.ne(p["batpe_total_" + stat])
        out.write(
            "component_checks",
            p.groupby("match_id")[["outs_conflict", "caughts_conflict"]].sum().reset_index(),
        )
    return {(r.match_id, r.pid): r for r in p.loc[~bad, fields + ["pid"]].itertuples()}


def read_results(path):
    frame = pd.DataFrame(pd.read_pickle(path))
    if frame.empty:
        return {}
    frame = frame.iloc[:, :5]
    frame.columns = ["game_id", "date", "home_team", "away_team", "game_result"]
    return {k: v for k, v in frame.groupby("game_id")}


def distinguish_copies(df):
    """Keep legacy duplicates visible without vetoing independently verified phase rows."""
    df = df.copy()
    normal = df.phase.ne(-1)
    keys = ["season", "game_id"]
    others = pd.MultiIndex.from_frame(df.loc[normal & df.archive, keys])
    df["legacy_overlap"] = ~normal & pd.MultiIndex.from_frame(df[keys]).isin(others)
    df["source_duplicate"] = df.duplicate
    df["duplicate"] = df.game_id.isna() | df["legacy_overlap"]
    primary = ~df.legacy_overlap
    df.loc[primary, "duplicate"] |= df.loc[primary].game_id.duplicated(keep=False)
    return df


def main():
    out = Snapshot("history")
    cfg = out.config["research"]
    data = data_root()
    games = data / "games"
    cat = pd.read_pickle(out.source(games / "season_catalogue.pickle"))
    cat = cat[cat.year.between(cfg["first_year"], cfg["last_year"])].copy()
    cat = cat[
        cat.name.isin(
            [
                "Miesten Superpesis",
                "Naisten Superpesis",
                "Miesten Ykköspesis",
                "Naisten Ykköspesis",
                "Miesten Talvisuper",
                "Miesten Halli-SM",
            ]
        )
    ]
    cat = cat[
        ["year", "name", "seasonseries", "phase", "phase_name", "is_playoff"]
    ].drop_duplicates()
    ml = pd.read_pickle(out.source(data / "ml/game_results.pickle"))
    ml["local_year"] = (
        pd.to_datetime(ml.date, utc=True, errors="coerce").dt.tz_convert("Europe/Helsinki").dt.year
    )
    ml["duplicate"] = ml.game_id.duplicated(keep=False)
    counts = ml.groupby(["season", "phase"]).size()
    inventory = []
    for r in cat.itertuples():
        if pd.isna(r.phase):
            continue
        key = f"{int(r.seasonseries)}_{int(r.phase)}"
        inventory.append(
            dict(
                year=r.year,
                league=r.name,
                season=r.seasonseries,
                phase=r.phase,
                phase_name=r.phase_name,
                is_playoff=r.is_playoff,
                ml_games=counts.get((r.seasonseries, r.phase), 0),
                legacy_file=(games / f"game_info_{int(r.seasonseries)}.pickle").exists(),
                **{
                    name: (games / f"{name}_{key}.pickle").exists()
                    for name in (
                        "game_info",
                        "game_results",
                        "starting_squads",
                        "game_positions",
                        "prizes",
                        "referees",
                        "spectators",
                    )
                },
            )
        )
    out.write("inventory", inventory)
    top = cat[cat.name.eq("Miesten Superpesis")]
    aliases = pd.read_pickle(out.source(data / "ml/player_id_dict.pickle"))
    teams = pd.read_pickle(out.source(data / "ml/team_id_info.pickle"))
    work = []
    ids = set(ml.loc[ml.season.isin(top.seasonseries), "game_id"])
    failures = []
    for year, sid in top[["year", "seasonseries"]].drop_duplicates().itertuples(index=False):
        sid = int(sid)
        phases = set(top.loc[top.seasonseries == sid, "phase"].dropna().astype(int))
        phases.update(ml.loc[ml.season == sid, "phase"].dropna().astype(int))
        for path in games.glob(f"game_info_{sid}_*.pickle"):
            if path.stem.split("_")[-1].isdigit():
                phases.add(int(path.stem.split("_")[-1]))
        for phase in sorted(phases) + [-1]:
            key = str(sid) if phase == -1 else f"{sid}_{phase}"
            path = games / f"game_info_{key}.pickle"
            results = games / f"game_results_{key}.pickle"
            if not (path.exists() or results.exists() or counts.get((sid, phase), 0)):
                continue
            try:
                raw = read_results(out.source(results)) if results.exists() else {}
            except Exception as exc:
                failures.append(dict(file=results.name, error=repr(exc)))
                raw = {}
            ids.update(raw)
            work.append((year, sid, phase, path, raw))
    players = official_index(data, out, ids, aliases)
    rows, problems, fields = [], [], []
    for year, sid, phase, path, raw in tqdm(work, desc="Archive phases"):
        batch = ml[(ml.season == sid) & (ml.phase == phase)]
        lookup = {k: v for k, v in batch.groupby("game_id")}
        tags = Counter()
        records = []
        try:
            with out.source(path).open("rb") as stream:
                records = ArchiveReader(stream).load()
        except Exception as exc:
            failures.append(dict(file=path.name, error=repr(exc)))
        present = set()
        for g in records:
            gid = getattr(g, "id", None)
            row = dict(
                year=year,
                season=sid,
                phase=phase,
                game_id=gid,
                archive=True,
                in_ml=gid in lookup,
                in_raw=gid in raw,
                legacy=phase == -1,
            )
            rows.append(row)
            present.add(gid)
            try:
                row["team_ids_ok"] = all(k in teams for k in (g.home, g.away)) and g.home != g.away
                row["result"] = g.result
                for name, table in (("ml", lookup), ("raw", raw)):
                    if gid in table:
                        f = table[gid]
                        local = (
                            pd.to_datetime(f.date, utc=True)
                            .dt.tz_convert("Europe/Helsinki")
                            .dt.date
                        )
                        day = pd.to_datetime(g.date, utc=True).tz_convert("Europe/Helsinki").date()
                        row[name + "_ok"] = bool(
                            len(f) == 1
                            and (local == day).all()
                            and day.year == year
                            and f.home_team.eq(g.home).all()
                            and f.away_team.eq(g.away).all()
                            and f.game_result.eq(g.result).all()
                            and g.result in (0, 1)
                        )
                inspect_game(g, row, players, aliases, problems, tags)
            except Exception as exc:
                row["error"] = repr(exc)
        for gid in (set(lookup) | set(raw)) - present:
            rows.append(
                dict(
                    year=year,
                    season=sid,
                    phase=phase,
                    game_id=gid,
                    archive=False,
                    in_ml=gid in lookup,
                    in_raw=gid in raw,
                    error="no game object",
                )
            )
        fields.extend(
            dict(year=year, season=sid, phase=phase, field=k, count=v) for k, v in tags.items()
        )
        del records
    if not rows:
        raise ValueError("No matching archive or fixture rows. Check the catalogue and data_root.")
    df = pd.DataFrame(rows)
    df["duplicate"] = df.game_id.duplicated(keep=False)
    df = distinguish_copies(df)
    df["duplicate"] |= df.game_id.isin(ml.loc[ml.duplicate, "game_id"])
    checks = (
        "ml_ok raw_ok score_ok winner_ok lineups_ok pitchers_ok team_ids_ok periods_present".split()
    )
    for col in checks:
        df[col] = df.get(col, False)
    df["screen"] = df[checks].eq(True).all(axis=1) & ~df.duplicate & df.phase.isin([1, 2, 3])
    df["warning_free"] = df.screen & df.get("warnings", pd.Series(index=df.index, dtype=float)).eq(
        0
    )
    # Separate evidence availability from eligibility. A missing ML row need not
    # invalidate a raw historical observation for future population estimates.
    df["raw_consistent"] = (
        df.raw_ok.eq(True) & df.score_ok.eq(True) & df.winner_ok.eq(True) & ~df.duplicate
    )
    df["players_complete"] = df.get("matched_players", pd.Series(index=df.index, dtype=float)).eq(
        24
    )
    df["runner_data"] = df.get(
        "occupied_base_observations", pd.Series(index=df.index, dtype=float)
    ).gt(0)
    df["spatial_data"] = df.get("coordinates", pd.Series(index=df.index, dtype=float)).gt(0)
    out.write(
        "availability",
        df.groupby(["year", "season", "phase"])[
            ["raw_consistent", "players_complete", "runner_data", "spatial_data"]
        ]
        .sum()
        .reset_index(),
    )
    out.write("games", df)
    out.write("legacy_overlap", df[df.legacy_overlap])
    df = df[~df.legacy_overlap].copy()
    out.write("review", df[~df.warning_free | ~df.players_complete])
    out.write(
        "player_issues",
        pd.DataFrame(
            problems,
            columns="year season phase game_id raw pid reason announcements official".split(),
        ),
    )
    out.write("fields", fields)
    out.write("file_errors", pd.DataFrame(failures, columns=["file", "error"]))
    prior = AUDIT / "by_game.csv"
    if prior.exists():
        detail = pd.read_csv(out.source(prior))
        out.write(
            "previous_player_audit",
            detail.groupby("year")[["absent", "diff", "exact"]].sum().reset_index(),
        )
    cols = (
        "archive in_ml in_raw duplicate screen warning_free events announcements snapshots coordinates "
        "matched_players missing_players turn_differences occupied_base_observations "
        "unresolved_runner_ids repeated_tags unknown_batters joker_groups substitutions "
        "stadium weather"
    ).split() + checks
    for col in cols:
        df[col] = df.get(col, 0)
    # Optional booleans mixed with missing values otherwise disappear in pandas 1.x sums.
    totals = df[["year", "season", "phase"] + cols].fillna(0).astype("int64")
    out.write("coverage_phase", totals.groupby(["year", "season", "phase"]).sum().reset_index())
    annual = (
        totals.groupby("year")
        .sum()
        .reindex(range(cfg["first_year"], cfg["last_year"] + 1), fill_value=0)
    )
    out.write("coverage", annual[cols].reset_index())
    if {"result", "regulation_runs"} <= set(df):
        out.write(
            "selection",
            df.groupby(["year", "screen", "warning_free"])
            .agg(
                games=("game_id", "size"),
                scored=("regulation_runs", "count"),
                mean_runs=("regulation_runs", "mean"),
                home_win=("result", "mean"),
            )
            .reset_index(),
        )
    out.finish(
        f"""# Historical audit

{len(df)} source rows, including missing objects and duplicates. {len(failures)} file errors.
{df.screen.sum()} passed the structural screen. {df.warning_free.sum()} also had no sampled replay warnings.
Years with no ML fixtures: {annual.index[annual.in_ml==0].tolist()}.
Review inventory, coverage_phase, review, player_issues, selection and file_errors before training.
Phase -1 means unknown legacy phase. Older rule logic is provisional. No rows were added to training.
"""
    )
