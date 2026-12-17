"""Deterministic replay of the archived event stream. No fitting and no label repair."""
from pathlib import Path
from collections import Counter, defaultdict
import pickle, sys
import pandas as pd
import pyarrow as pa, pyarrow.parquet as pq
from bayespesissim.config import REPLAY as REPLAY_DIR
from bayespesissim.rules.periods import CONTINUATIONS, sign, direct, capacity, decision

DEST = {"ykköspesälle": 0, "kakkospesälle": 1, "kolmospesälle": 2, "kotipesään": 3}
SCORING = {"score", "walkscore", "wtscore", "homerun"}


def play(bases, actor, batter, words, names, stats):
    """Apply one named movement and return any base-occupancy conflict."""
    # Derive the new state from the named movement, independent of the snapshot.
    dest = 2 if "homerun" in stats else next((DEST[w] for w in words if w in DEST), None)
    removed = "out" in stats or "haavoittui" in names or any(n.startswith("paloi") for n in names)
    bad = None
    if actor is not None and (removed or dest is not None):
        old = bases.index(actor) if actor in bases else -1
        if old < 0 and actor != batter:
            bad = "absent_actor"
        if old >= 0:
            bases[old] = None
        if not removed and dest is not None and dest < 3:
            if bases[dest] is not None:
                bad = "occupied"
            elif dest <= old:
                bad = "reverse"
            bases[dest] = actor
    return bad


def replay(game, year, phase, keep=True):
    """Advance one archived stream without consulting official results. Keep warnings for reconciliation."""
    game_id, home_id, away_id, squads, stream = game
    short = game_id in CONTINUATIONS
    skip = direct(year, phase)
    teams = (home_id, away_id)
    order = {team_id: dict(squad[0]) for team_id, squad in zip(teams, squads)}
    arms = {
        team_id: (pitchers[0] if len(pitchers) == 1 else None)
        for team_id, (_, pitchers) in zip(teams, squads)
    }
    slot_by_player = {
        team_id: {pid: slot for slot, pid in line.items()} for team_id, line in order.items()
    }
    mapping = {}
    for kind, period, inning, turn, team, *_ in stream:
        if kind in ("o", "he", "osc") and team in teams:
            mapping.setdefault((period, inning, turn), team)
    state = {}
    scores = [0] * 8
    seen = set()
    halves = []
    events = []
    flags = Counter()
    errors = []
    changes = []
    rotation = {}
    last_key = None
    num = -1
    prev_bat = None
    pos = None
    empty = (None, None, None)

    def flag(reason):
        """Count all warnings but retain only a small sample per reason."""
        flags[reason] += 1
        if flags[reason] <= 3:
            errors.append((game_id, num, reason))

    for num, x in enumerate(stream):
        (
            kind,
            period,
            inning,
            turn,
            team,
            batter,
            hit_number,
            pair,
            src,
            hit_x,
            hit_y,
            events_in_group,
        ) = x
        for e in events_in_group:
            sub = e[5]
            if sub:
                changed_team = sub["team"]
                line = {
                    j + 1: int(z) for j, z in enumerate(sub["newLineUp"]) if z and str(z).isdigit()
                }
                order[changed_team] = line
                slot_by_player[changed_team] = {v: u for u, v in line.items()}
                arms[changed_team] = int(sub["pitcher"]) if sub.get("pitcher") else None
                changes.append(
                    (
                        game_id,
                        num,
                        changed_team,
                        arms[changed_team],
                        ",".join(map(str, sub["newLineUp"])),
                    )
                )
        if kind not in ("o", "he", "x", "osc"):
            continue
        if period == 2 and skip:
            flags["placeholder"] += 1
            if any(SCORING.intersection(e[1]) for e in events_in_group):
                flag("placeholder_score")
            continue
        key = period, inning, turn
        if team not in teams:
            team = mapping.get(key)
            if team is None and (period, inning, 1 - turn) in mapping:
                team = teams[1 - teams.index(mapping[period, inning, 1 - turn])]
            if team is None:
                flag("unassigned")
                continue
            if kind != "x":
                flags["inferred_team"] += 1
        if team != mapping.get(key, team):
            flag("team_conflict")
        side = int(team == away_id)
        if key != last_key:
            if key in state:
                flag("reopened")
            last_key = key
            prev_bat = None
            pos = None
            s = dict(
                game_id=game_id,
                period=period,
                inning=inning,
                turn=turn,
                team=team,
                outs=0,
                runs=0,
                pa=0,
                jokers=0,
                regular=0,
                first=num,
                last=num,
            )
            state[key] = s
            halves.append(s)
            used = set()
            bases = empty
            pairset = set()
            tracker = rotation.setdefault((period, team), 1)
            regular_limit = 9
            s["skips"] = 0
        if period < 3 and s["outs"] >= 3:
            flag("after_third")
        seen.add(period)
        s["last"] = num
        old_out = s["outs"]
        old_runs = s["runs"]
        before = bases
        previous = scores[2 * period : 2 * period + 2]
        runs = outs = 0
        start = any(e[6] for e in events_in_group)
        skipped = any("jätettiin välistä" in e[4] for e in events_in_group)
        if kind == "osc":
            # Contest snapshots identify the assigned runner even after a score.
            runner = next((e[0][3] for e in events_in_group if e[0] and len(e[0]) >= 4), None)
            before = (None, None, runner)
            bases = empty
            if runner is None:
                flag("missing_pair_runner")
            pairset.add(pair)
            s["pairs"] = len(pairset)
            if pair is None or pair >= capacity(year, inning):
                flag("pair_limit")
        elif start or skipped:
            if skipped:
                s["skips"] += 1
                flags["skips"] += 1
                if any(before):
                    flag("skip_with_runners")
            else:
                s["pa"] += 1
            prev_bat = batter
            pos = slot_by_player[team].get(batter)
            if pos is None:
                flag("lineup_unknown")
            elif pos > 9:
                if batter in used:
                    flag("joker_repeat")
                used.add(batter)
                s["jokers"] += 1
                if len(used) > 3:
                    flag("joker_limit")
            else:
                if pos != tracker:
                    flag("order" if s["regular"] else ("period_start" if inning == 0 else "carry"))
                tracker = pos % 9 + 1
                rotation[period, team] = tracker
                s["regular"] += 1
                if s["regular"] > regular_limit:
                    flag("past_rotation")
        elif kind in ("o", "he") and batter and batter != prev_bat:
            flag("unannounced")
        if hit_number is not None:
            flags["numbered"] += 1
        if hit_x is not None and hit_y is not None:
            flags["spatial"] += 1
        if kind == "x":
            flags["technical"] += 1
        issues = []
        actions = []
        actors = []
        text_runs = text_outs = 0
        if skipped:
            actions.append("skip")
        if kind == "x":
            actions.append("technical")
        for snap, stats, names, people, words, sub, announce in events_in_group:
            if kind == "osc":
                runs += int(stats.get("oscscore", 0))
                text_runs += sum(
                    2 if n == "kunnari ja juoksu" else 1
                    for n in names
                    if n in ("juoksu", "kunnari ja juoksu", "vapaa", "harhaheitto")
                )
                actions.extend(names)
                if "ei tapahtumaa" in names:
                    bases = before
                continue
            add = len(SCORING.intersection(stats))
            text_outs += int(
                kind == "x"
                and "Tekninen palo" in words
                or any(n.startswith("paloi") for n in names)
            )
            text_runs += int(
                "löi kunnarin!" in names
                or (
                    "kotipesään" in words
                    and any(n.startswith(("eteni", "sai vapaataipaleen", "karkasi")) for n in names)
                )
            )
            runs += add
            outs += int("out" in stats)
            if "homerun" in stats:
                flags["homeruns"] += 1
            if kind == "x":
                continue
            if not snap or len(snap) < 4:
                flag("missing_snapshot")
                continue
            observed = tuple(snap[1:4])
            if people and not announce:
                actor = people[0]
                actors.append(str(actor))
                tab = list(bases)
                bad = play(tab, actor, batter, words, names, stats)
                if bad:
                    issues.append(bad)
                projected = tuple(tab)
            else:
                projected = bases
            if projected != observed:
                issues.append("snapshot")
            if len(set(observed) - {None}) != sum(v is not None for v in observed):
                issues.append("duplicate")
            bases = observed  # resynchronize after disagreement; retain diagnostics
            actions.extend(names)
        if text_runs != runs:
            issues.append("run_text")
        if text_outs != outs:
            issues.append("out_text")
        for q in sorted(set(issues)):
            flag(q)
        s["runs"] += runs
        s["outs"] += outs
        if period < 3 and s["outs"] > 3 and old_out <= 3:
            flag("extra_out")
        if period < 3 and s["runs"] // 2 > old_runs // 2:
            regular_limit = s["regular"] + 9
        s["rotation_limit"] = regular_limit
        if (
            period < 3
            and pos
            and pos <= 9
            and batter
            and events_in_group
            and events_in_group[-1][0]
            and batter == prev_bat
            and not skipped
        ):
            # A third hit can end the batter's turn while the feed still
            # lists him at home when another runner makes the third out.
            interrupted = events_in_group[-1][0][0] == batter and hit_number != 3
            rotation[period, team] = pos if interrupted else pos % 9 + 1
        scores[2 * period + side] += runs
        if keep:
            events.append(
                (
                    game_id,
                    num,
                    str(src),
                    kind,
                    period,
                    inning,
                    turn,
                    team,
                    batter,
                    arms[teams[1 - side]],
                    hit_number,
                    pair,
                    pos if period < 3 and batter == prev_bat else None,
                    start,
                    s["pa"],
                    s["jokers"],
                    *before,
                    *bases,
                    old_out,
                    outs,
                    s["outs"],
                    old_runs,
                    runs,
                    s["runs"],
                    *previous,
                    *scores[2 * period : 2 * period + 2],
                    float(hit_x) if hit_x != None else None,
                    float(hit_y) if hit_y != None else None,
                    "|".join(actions),
                    ",".join(actors),
                    "|".join(sorted(set(issues))),
                )
            )
    for period in (0, 1, 2):
        section = [s for s in halves if s["period"] == period]
        if not section:
            continue
        expected = 1 if short or period == 2 else 4
        seq = [(s["inning"], s["turn"]) for s in section]
        target = [(j, kind) for j in range(expected) for kind in (0, 1)]
        if seq not in (target, target[:-1]):
            flag("length")
        first = section[0]["team"]
        if any(
            s["team"] != (first if s["turn"] == 0 else teams[1 - teams.index(first)])
            for s in section
        ):
            flag("side_order")
        if period == 1 and first == halves[0]["team"]:
            flag("opening_side")
        for s in section:
            if s["outs"] == 3:
                s["end"] = "three_outs"
            elif s["outs"] > 3:
                s["end"] = "too_many_outs"
            elif (
                s is section[-1]
                and s["turn"] == 1
                and scores[2 * period + int(s["team"] == away_id)]
                > scores[2 * period + int(s["team"] == home_id)]
            ):
                s["end"] = "winning_turn"
            elif s["regular"] >= s["rotation_limit"]:
                s["end"] = "rotation_candidate"
            else:
                s["end"] = "unresolved"
                errors.append((game_id, s["last"], "unresolved_end"))
                flags["unresolved_end"] += 1
    contest = [s for s in halves if s["period"] == 3]
    for z in range(0, len(contest), 2):
        x = contest[z]
        if z + 1 == len(contest):
            flag("round_missing")
            break
        y = contest[z + 1]
        if (
            x["turn"] != 0
            or y["turn"] != 1
            or x["inning"] != z // 2
            or y["inning"] != z // 2
            or x["team"] == y["team"]
        ):
            flag("round_sequence")
        if z and year >= 2025 and x["team"] != contest[z - 1]["team"]:
            flag("round_order")
        if x["pairs"] != capacity(year, z // 2) or (
            y["pairs"] < capacity(year, z // 2) and y["runs"] <= x["runs"]
        ):
            flag("round_short")
        if (x["runs"] == y["runs"]) != (z + 2 < len(contest)):
            flag("round_score")
    for s in halves:
        if s["period"] == 3:
            s["end"] = "contest"
    lead = sign(scores[0] - scores[1]) + sign(scores[2] - scores[3])
    if not short and (0 not in seen or 1 not in seen):
        flag("missing_period")
    if (2 in seen) != (not short and not skip and lead == 0):
        flag("super_format")
    if (3 in seen) != (not short and lead == 0 and (skip or scores[4] == scores[5])):
        flag("contest_format")
    if 3 in seen and scores[6] == scores[7]:
        flag("tied_contest")
    result = decision(scores, seen, short, skip)
    return scores, result, seen, halves, events, changes, flags, errors


FIELDS = "game_id sequence source_id kind period inning turn offense batter pitcher hit_no pair_index slot announced appearance joker_count first_before second_before third_before first_after second_after third_after outs_before outs_added outs_after half_before runs_added half_after home_before away_before home_after away_after x y actions actors issues".split()
SCHEMA = pa.schema(
    [
        (
            n,
            pa.string()
            if n in ("source_id", "kind", "actions", "actors", "issues")
            else pa.float64()
            if n in ("x", "y")
            else pa.bool_()
            if n == "announced"
            else pa.int64(),
        )
        for n in FIELDS
    ]
)


def batch(file, year, phase, keep):
    """Export one season and phase without mixing native team identities."""
    out = []
    states = []
    issues = []
    changes = []
    rows = []
    for game in pd.read_pickle(file):
        score, res, seen, hh, events_in_group, cc, flags, ee = replay(game, year, phase, keep)
        states.extend(hh)
        issues.extend(ee)
        changes.extend(cc)
        rows.extend(events_in_group)
        out.append(
            dict(
                game_id=game[0],
                winner=res,
                superplayed=2 in seen,
                contest=3 in seen,
                groups=len(game[-1]),
                **dict(zip("rh1 ra1 rh2 ra2 rhs ras rhc rac".split(), score)),
                **dict(flags),
            )
        )
    if keep:
        table = pa.Table.from_arrays(
            [pa.array(x, type=f.type) for x, f in zip(zip(*rows), SCHEMA)], schema=SCHEMA
        )
        path = REPLAY_DIR / "plays" / f"{year}_{phase}.parquet"
        pq.write_table(table, path, compression="zstd")
    return out, states, issues, changes


def main():
    (REPLAY_DIR / "plays").mkdir(exist_ok=True)
    ref = pd.read_csv(REPLAY_DIR / "official.csv")
    allout = []
    states = []
    issues = []
    changes = []
    for (year, season, phase), df in ref.groupby(["year", "season", "phase"]):
        o, s, e, c = batch(
            REPLAY_DIR / "cache" / f"game_info_{season}_{phase}.pickle", year, phase, True
        )
        allout += o
        states += s
        issues += e
        changes += c
        print(year, phase, len(o), flush=True)
    tab = pd.DataFrame(allout)
    tab.loc[:, tab.columns != "winner"] = tab.loc[:, tab.columns != "winner"].fillna(0)
    m = ref.merge(tab, on="game_id", validate="1:1")
    assert len(m) == len(ref)
    m["score_ok"] = (
        m["h1 a1 h2 a2 hs asup hc ac".split()].fillna(0).values
        == m["rh1 ra1 rh2 ra2 rhs ras rhc rac".split()].values
    ).all(1)
    m["winner_ok"] = m.result.eq(m.winner) & m.raw_result.eq(m.winner)
    m["teams_ok"] = m.home_team.eq(m.raw_home) & m.away_team.eq(m.raw_away)
    for name, obj in [
        ("matches", m),
        ("halves", pd.DataFrame(states)),
        ("exceptions", pd.DataFrame(issues, columns=["game_id", "sequence", "reason"])),
        (
            "changes",
            pd.DataFrame(changes, columns=["game_id", "sequence", "team", "pitcher", "order"]),
        ),
    ]:
        obj.to_csv(REPLAY_DIR / (name + ".csv"), index=False)
    print(m[["score_ok", "winner_ok", "teams_ok"]].sum())


if __name__ == "__main__":
    main()
