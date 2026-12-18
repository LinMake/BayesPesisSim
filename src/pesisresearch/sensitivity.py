"""Check selection and the 2015 legacy archive separately, for population tables only."""
import pandas as pd
from tqdm import tqdm
from bayespesissim.config import data_root, OUTPUT
from bayespesissim.data.loading import ArchiveReader
from .archive import completed, select, appearances
from .common import Snapshot


def main():
    out = Snapshot("supplement")
    root = OUTPUT / "research"
    audit = completed(root, "history")
    source = data_root()
    teams = pd.read_pickle(out.source(source / "ml/team_id_info.pickle"))
    b = select(pd.read_csv(out.source(audit / "games.csv")))
    b = b[
        (b.year < 2021)
        & ~b.eligible
        & b.lineups_ok.eq(True)
        & b.raw_ok.eq(True)
        & b.pitchers_ok.eq(True)
        & (b.team_ids_ok.eq(True) | b.year.eq(2015))
        & ~b.duplicate
    ]
    legacy = b[(b.year == 2015) & (b.phase == -1) & b.score_ok.eq(True) & b.winner_ok.eq(True)]
    evidence = []
    for field in ("prizes", "referees", "spectators"):
        table = pd.read_pickle(out.source(source / "games" / f"{field}_156_1.pickle"))
        evidence.append(set(table.game_id))
    # Restrict the sensitivity to independently linked game IDs. No ML updates.
    if not set(legacy.game_id) <= set.intersection(*evidence):
        raise ValueError("Phase evidence is insufficient")
    mismatch = b[
        b.phase.isin([1, 2]) & b.ml_ok.eq(True) & b.periods_present.eq(True) & b.score_ok.eq(False)
    ]
    report = []
    for label, group in [("legacy", legacy), ("partial", mismatch)]:
        frames = []
        for (year, sid, phase), batch in tqdm(
            group.groupby(["year", "season", "phase"]), desc=label
        ):
            key = str(sid) if phase == -1 else f"{sid}_{phase}"
            with out.source(source / "games" / f"game_info_{key}.pickle").open("rb") as stream:
                games = ArchiveReader(stream).load()
            by_id = batch.set_index("game_id", verify_integrity=True)
            for game in games:
                if game.id not in by_id.index:
                    continue
                row = by_id.loc[game.id]
                valid = [
                    j
                    for j, k in enumerate(["first", "second", "super"])
                    if row[k + "_difference"] == 0
                ]
                try:
                    # The 2015 season-specific IDs have no canonical mapping.
                    # For a team-independent table use native IDs and discard them below.
                    lookup = (
                        {game.home: game.home, game.away: game.away} if label == "legacy" else teams
                    )
                    a = appearances(game, year, max(phase, 1), lookup)
                except (KeyError, ValueError, TypeError, IndexError) as exc:
                    report.append(dict(label=label, game_id=game.id, n=0, error=repr(exc)))
                    continue
                a = a[a.period.isin(valid) & a.usable]
                frames.append(a[["year", "game_id", "s", "t", "runs", "usable", "slot", "date"]])
                report.append(dict(label=label, game_id=game.id, n=len(a), error=None))
            del games
        pd.concat(frames, ignore_index=True).to_parquet(
            out.folder / f"{label}.parquet", index=False
        )
    out.write("included", report)
    out.finish(
        "Supplement only. Use the 2015 legacy files or score-matched periods from rejected games individually. Never count either in the primary cohort."
    )


def compare(trials=1000, seed=42):
    """Keep the population horizon at 2005 and change only record inclusion."""
    from .horizon import (
        extended,
        load_baseline,
        tables,
        simulate,
        structure,
        event_score,
        finish_study,
    )
    from bayespesissim.config import matches

    out = Snapshot("inclusion")
    root = OUTPUT / "research"
    out.config["research"].update(
        experiment="inclusion",
        reference="primary",
        trials=trials,
        simulation_seed=seed,
        change="Add one held-aside population cohort at a time.",
    )
    g, _ = load_baseline(out)
    m = matches().loc[g.index]
    original = extended(out, completed(root, "appearances"))
    extra = completed(root, "supplement")
    events = []
    structures = []
    models = ["primary", "legacy", "partial"]
    for model in models:
        rows = original
        if model != "primary":
            new = pd.read_parquet(out.source(extra / f"{model}.parquet"))
            if set(new.game_id) & set(original.game_id):
                raise ValueError("Duplicate historical matches")
            rows = pd.concat([original, new], ignore_index=True)
        for year, f in m.groupby("year"):
            inputs, dist = tables(rows, year, 2005, "population")
            pred = simulate(year, f, trials, seed + int(year), inputs, None, None)
            g.loc[f.index, model] = pred.prob
            events.append(
                dict(
                    year=year,
                    model=model,
                    **event_score(rows[(rows.year == year) & rows.usable], dist),
                )
            )
            structures.append(structure(pred).assign(year=year, model=model))
            print(year, model, flush=True)
    finish_study(out, g, models, events, structures)


if __name__ == "__main__":
    main()
