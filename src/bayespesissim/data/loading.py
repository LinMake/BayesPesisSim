"""Normalize local trusted source archives without modifying them."""
import sys, pickle
from pathlib import Path
from collections import Counter
import pandas as pd
from bayespesissim.config import REPLAY as REPLAY_DIR, settings


class ArchiveRecord:
    """Attribute container for historical game objects in trusted local pickles."""


class ArchiveReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("game", "Game"):
            return ArchiveRecord
        return super().find_class(module, name)


def fixtures(data):
    """Select top-level men’s summer fixtures and resolve historical team aliases."""
    catalogue = pd.read_pickle(data / "games/season_catalogue.pickle")
    ids = catalogue[catalogue.series.eq(1) & catalogue.level.eq(1)].seasonseries
    frame = pd.read_pickle(data / "ml/game_results.pickle").rename(
        columns={"game_result": "result"}
    )
    frame = frame.loc[frame.season.isin(ids)].copy()
    frame["day"] = pd.to_datetime(frame.date, utc=True).dt.tz_convert("Europe/Helsinki").dt.date
    frame["year"] = pd.to_datetime(frame.day).dt.year
    mapping = pd.read_pickle(data / "ml/team_id_info.pickle")
    for role in ["home", "away"]:
        raw = frame[role + "_team"]
        frame[role] = raw.map(mapping).fillna(raw).astype(int)
    return frame.loc[frame.year >= settings("model")["first_year"]].assign(
        league="top", level=1, series=1
    )


def compact(g):
    """Retain event order, participants and runner snapshots for one fixture."""
    lineups = []
    for sq in [g.home_squad, g.away_squad]:
        lineups.append(
            (
                {
                    int(a): int(b)
                    for a, b in zip(sq.att_pos, sq.player_id)
                    if pd.notna(a) and pd.notna(b)
                },
                list(sq.loc[sq.def_pos == "L", "player_id"]),
            )
        )
    groups = []
    for i, grp in enumerate(g.meta_stats or []):
        events = []
        for e in grp.get("events") or []:
            stats = {}
            names = []
            people = []
            words = []
            sub = None
            start = False
            for t in e.get("texts") or []:
                if isinstance(t, str):
                    words.append(t)
                    continue
                if not isinstance(t, dict):
                    continue
                k = t.get("type")
                if k == "stat":
                    stats.update({key: v for key, v in t.items() if key not in ("hide", "type")})
                if k in ("event", "hit-out"):
                    names.append(t.get("text", ""))
                if k == "player":
                    people.append(t.get("id"))
                    start |= bool(t.get("settling-at-bat"))
                if k == "substitution":
                    sub = t
            events.append(
                (
                    e.get("runnersAtBases"),
                    stats,
                    tuple(names),
                    tuple(people),
                    tuple(words),
                    sub,
                    start,
                )
            )
        hit = grp.get("hit") or {}
        groups.append(
            (
                grp.get("groupType"),
                grp.get("period"),
                grp.get("inning"),
                grp.get("batTurn"),
                grp.get("team"),
                grp.get("batter"),
                grp.get("hitNumber"),
                grp.get("pairIndex"),
                grp.get("id"),
                hit.get("x"),
                hit.get("y"),
                events,
            )
        )
    return (g.id, g.home, g.away, lineups, groups)


def main(data):
    a = fixtures(data)
    (REPLAY_DIR / "cache").mkdir(parents=True, exist_ok=True)
    stats = Counter()
    kinds = Counter()
    names = Counter()
    subs = Counter()
    records = []
    for (season, phase), batch in a.groupby(["season", "phase"]):
        path = data / "games" / f"game_info_{season}_{phase}.pickle"
        with path.open("rb") as stream:
            games = ArchiveReader(stream).load()
        keys = set(batch.game_id)
        dst = REPLAY_DIR / "cache" / path.name
        chunk = []
        for g in games:
            if g.id not in keys:
                continue
            c = compact(g)
            chunk.append(c)
            for x in c[-1]:
                kinds[x[0]] += 1
                for _, d, n, _, _, s, _ in x[-1]:
                    stats.update(d.keys())
                    names.update(n)
                    if s:
                        subs[tuple(sorted(s))] += 1
            r = [
                g.runs_home_first_period,
                g.runs_away_first_period,
                g.runs_home_second_period,
                g.runs_away_second_period,
                g.runs_home_super_inning,
                g.runs_away_super_inning,
                g.runs_home_scoring_contest,
                g.runs_away_scoring_contes,
            ]
            records.append([g.id, g.home, g.away, g.result, *r])
        assert len(chunk) == len(keys) == len(set(c[0] for c in chunk)), path
        with dst.open("wb") as stream:
            pickle.dump(chunk, stream, protocol=4)
        print(season, phase, len(chunk), flush=True)
        del games, chunk
    ref = pd.DataFrame(
        records,
        columns=[
            "game_id",
            "raw_home",
            "raw_away",
            "raw_result",
            "h1",
            "a1",
            "h2",
            "a2",
            "hs",
            "asup",
            "hc",
            "ac",
        ],
    )
    a.merge(ref, on="game_id", validate="1:1").to_csv(REPLAY_DIR / "official.csv", index=False)
    for name, c in [("stats", stats), ("events", names), ("types", kinds), ("subs", subs)]:
        pd.DataFrame(c.most_common(), columns=["field", "count"]).to_csv(
            REPLAY_DIR / (name + ".csv"), index=False
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
