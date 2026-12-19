"""Historical advancement evidence with an independent check against step 02b."""
from collections import defaultdict
import pandas as pd
from tqdm import tqdm
from bayespesissim.config import data_root, OUTPUT
from bayespesissim.data.loading import ArchiveReader, compact
from bayespesissim.data.appearances import HALF_KEYS
from bayespesissim.reconstruction.replay import replay, FIELDS
from .common import Snapshot
from .archive import completed


KEYS = HALF_KEYS + ["appearance"]


def identities(g, year, phase):
    game = compact(g)
    plays = replay(game, year, phase, True)[4]
    idx = {k: FIELDS.index(k) for k in KEYS + ["sequence", "first_before"]}
    runners = {}
    credits = defaultdict(list)
    for row in plays:
        key = tuple(row[idx[k]] for k in KEYS)
        if key[1] >= 3:
            continue
        runners.setdefault(key, row[idx["first_before"]])
        for _, stats, names, people, _, _, _ in game[-1][row[idx["sequence"]]][-1]:
            if stats.get("pointhits", stats.get("pointhitf", -1)) == 1:
                credits[key].append(
                    (
                        people[0] if people else None,
                        int("pointhits" in stats),
                        "paloi kärpäsenä" in names,
                    )
                )
    for key, runner in runners.items():
        observations = credits[key]
        label = 2
        if len(observations) == 1:
            actor, success, pickoff = observations[0]
            if actor == runner and not pickoff:
                label = success
        yield (*key, runner, label)


def main():
    out = Snapshot("tags")
    root = OUTPUT / "research"
    new = pd.read_parquet(out.source(completed(root, "opportunity") / "opportunities.parquet"))
    audit = pd.read_csv(out.source(completed(root, "history") / "games.csv"))
    old = completed(root, "appearances")
    frames = []
    counts = []
    for path in tqdm([None] + sorted(old.glob("*.parquet")), desc="Verify opportunities"):
        if path is None:
            rows = new[new.year.eq(2021)].copy()
        else:
            rows = pd.read_parquet(out.source(path))
            rows = rows[rows.usable & rows["mask"].eq(1)].copy()
        # A phase is identified by the game archive, never inferred from game order.
        ids = set(rows.game_id)
        meta = audit[audit.game_id.isin(ids) & audit.phase.isin([1, 2])]
        records = []
        for (y, sid, phase), batch in meta.groupby(["year", "season", "phase"]):
            raw = data_root() / "games" / f"game_info_{sid}_{phase}.pickle"
            with out.source(raw).open("rb") as stream:
                games = ArchiveReader(stream).load()
            for game in games:
                if game.id in ids:
                    records.extend(identities(game, y, phase))
            del games
        frame = pd.DataFrame(records, columns=KEYS + ["runner_id", "outcome_tag"])
        t = rows.merge(frame, on=KEYS, how="left", validate="1:1")
        if t.runner_id.isna().any() or t.outcome_tag.isna().any():
            raise ValueError("Missing linked appearance")
        if path is None:
            assert t.runner.eq(t.runner_id).all() and t.label.eq(t.outcome_tag).all()
        else:
            frames.append(t.rename(columns={"runner_id": "runner", "outcome_tag": "label"}))
        counts.append(
            dict(
                year=y,
                phase=phase if path else "both",
                n=len(t),
                tagged=t.outcome_tag.ne(2).sum(),
                successes=t.outcome_tag.eq(1).sum(),
                failed=t.outcome_tag.eq(0).sum(),
            )
        )
    pd.concat(frames, ignore_index=True).to_parquet(out.folder / "prior.parquet", index=False)
    out.write("coverage", counts)
    out.finish(
        "2021 historical coder agrees with the independent 02b labels on all eligible first-only starts. Historical tag presence does not establish common scoring rules."
    )


if __name__ == "__main__":
    main()
