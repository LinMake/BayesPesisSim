"""Build a separate historical appearance table for research. Never mutate the replay."""
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from bayespesissim.config import data_root, MODEL
from bayespesissim.data.loading import ArchiveReader, compact
from bayespesissim.reconstruction.replay import replay, FIELDS
from bayespesissim.data.appearances import HALF_KEYS
from .common import Snapshot
from .history import distinguish_copies


def completed(parent, prefix):
    found = sorted(p for p in Path(parent).glob(prefix + "_*") if (p / "manifest.json").is_file())
    if not found:
        raise ValueError(f"No completed {prefix} run under {parent}")
    return found[-1]


def select(df):
    """Accept verified phase rows independently of unphased duplicate exports."""
    df = distinguish_copies(df)
    df = df[~df.legacy_overlap].copy()
    required = [
        "archive",
        "ml_ok",
        "raw_ok",
        "score_ok",
        "winner_ok",
        "periods_present",
        "lineups_ok",
        "pitchers_ok",
        "team_ids_ok",
    ]
    df["eligible"] = df[required].eq(True).all(axis=1) & ~df.duplicate & df.phase.isin([1, 2])
    return df


def appearances(g, year, phase, teams):
    """Mirror the baseline appearance boundaries, including censored final turns."""
    group = compact(g)
    _, _, _, halves, events, _, _, _ = replay(group, year, phase, True)
    p = pd.DataFrame(events, columns=FIELDS)
    p = p[p.period < 3].copy()
    bases = ["first_before", "second_before", "third_before"]
    p["mask"] = sum((1 << j) * p[b].notna().astype(int) for j, b in enumerate(bases))
    keys = HALF_KEYS + ["appearance"]
    a = (
        p.groupby(keys, sort=False)
        .agg(
            batter=("batter", "first"),
            pitcher=("pitcher", "first"),
            outs=("outs_before", "first"),
            runs=("runs_added", "sum"),
            made=("outs_added", "sum"),
            slot=("slot", "first"),
            offense=("offense", "first"),
            ann=("announced", "max"),
            mask=("mask", "first"),
        )
        .reset_index()
    )
    a = a[a.ann & (a.outs < 3)].copy()
    ends = pd.DataFrame(halves)[HALF_KEYS + ["end"]]
    a = a.merge(ends, on=HALF_KEYS, validate="m:1")
    a["s"] = 8 * a.outs + a["mask"]
    a["t"] = a.groupby(HALF_KEYS).s.shift(-1).fillna(24).astype(int)
    a["usable"] = ~((a.t == 24) & a.end.eq("winning_turn"))
    a["home"] = a.offense.eq(g.home)
    a["team"] = np.where(a.home, teams[g.home], teams[g.away])
    a["opp"] = np.where(a.home, teams[g.away], teams[g.home])
    a["date"] = (
        pd.to_datetime(g.date, utc=True).tz_convert("Europe/Helsinki").tz_localize(None).normalize()
    )
    a["year"] = year
    if a.empty or not (a.s.between(0, 23) & a.runs.between(0, 4) & a.slot.between(1, 12)).all():
        raise ValueError("Missing or unsupported appearance")
    return a


def build(audit):
    out = Snapshot("appearances")
    source = data_root()
    teams = pd.read_pickle(out.source(source / "ml/team_id_info.pickle"))
    old = select(pd.read_csv(out.source(audit / "games.csv")))
    out.write(
        "eligibility",
        old.groupby(["year", "phase"])
        .agg(games=("game_id", "size"), eligible=("eligible", "sum"))
        .reset_index(),
    )
    old = old[old.eligible & (old.year <= 2021)].sort_values("year", ascending=False)
    reference = pd.read_parquet(out.source(MODEL / "states.parquet"))
    rejected = []
    counts = []
    for (year, sid, phase), batch in tqdm(
        old.groupby(["year", "season", "phase"], sort=False), desc="Rebuild history"
    ):
        path = source / "games" / f"game_info_{sid}_{phase}.pickle"
        with out.source(path).open("rb") as stream:
            games = ArchiveReader(stream).load()
        expected = set(batch.game_id)
        frames = []
        for game in games:
            if game.id not in expected:
                continue
            try:
                frames.append(appearances(game, year, phase, teams))
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                rejected.append(dict(year=year, game_id=game.id, error=repr(exc)))
        del games
        if not frames:
            raise ValueError(f"No appearances in {path.name}")
        frame = pd.concat(frames, ignore_index=True)
        if year == 2021:
            # Positive control. Refuse experiments if overlapping archives disagree.
            cols = HALF_KEYS + [
                "appearance",
                "s",
                "t",
                "runs",
                "slot",
                "batter",
                "usable",
                "team",
                "opp",
            ]
            ref = reference[reference.game_id.isin(expected)]

            def ordered(df):
                return df[cols].sort_values(HALF_KEYS + ["appearance"]).reset_index(drop=True)

            pd.testing.assert_frame_equal(ordered(frame), ordered(ref), check_dtype=False)
        else:
            frame.to_parquet(out.folder / f"{year}_{phase}.parquet", index=False)
        counts.append(
            dict(
                year=year,
                phase=phase,
                games=frame.game_id.nunique(),
                rows=len(frame),
                usable=frame.usable.sum(),
            )
        )
        print(counts[-1], flush=True)
    stats = pd.DataFrame(counts)
    if not (stats.year == 2021).any():
        raise ValueError("Missing overlap control")
    out.write("rejected", pd.DataFrame(rejected, columns=["year", "game_id", "error"]))
    out.write("counts", stats)
    out.finish(
        f"""# Historical appearance table

Historical games before 2021: {stats.loc[stats.year<2021,'games'].sum()}.
Additional extraction failures: {len(rejected)}. Phase-unknown games are held aside.
2021 overlap matches the selected baseline fields. See eligibility.csv for denominators.
"""
    )


if __name__ == "__main__":
    from bayespesissim.config import OUTPUT

    build(completed(OUTPUT / "research", "history"))
