"""Availability at the first opportunity with third occupied and all lone-third starts."""
import numpy as np
import pandas as pd
from .joker_decisions import Decisions, SLOTS, KEY
from .second import synchronized, second_sources
from .event_study import run


class Timing(Decisions):
    def __init__(self):
        super().__init__("TimingAudit")
        self.tags, _ = second_sources(self.out, 3)
        self.rows = []

    def selector(self, name):
        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.build(year)
            table = self.tables[name]
            choices = None if name == "HB3" else table.cumsum(-1).reshape(-1, 2, 192, 9, 3)
            scores, slots = synchronized(n, seed, *args, target=4, choices=choices, audit=True)
            a = pd.read_parquet(self.out.folder / "history.parquet")
            a = a[a.game_id.isin(self.order[year])].copy()
            # Prior completed seasons only. No ranking by the current game's usage.
            counts = self.tags[(self.tags.year < year) & self.tags.confirmed].batter.value_counts()
            line = a.drop_duplicates(["game_id", "home"]).set_index(["game_id", "home"])
            index = pd.MultiIndex.from_product([self.order[year], [True, False]])
            rank = line.loc[index, SLOTS].apply(lambda col: col.map(counts).fillna(0)).values
            top = rank.argmax(1)
            valid = (rank.max(1) > 0) & ((rank == rank.max(1)[:, None]).sum(1) == 1)
            a["side"] = index.get_indexer(pd.MultiIndex.from_frame(a[["game_id", "home"]]))
            a["conflict"] = a.groupby(KEY).repeat.cummax()
            third = a[(a["mask"] & 4) > 0]
            for k, frame in enumerate([third.drop_duplicates(KEY), third[third["mask"] == 4]]):
                frame = frame[~frame.conflict]
                for group in ["top", "others"]:
                    mask = (np.arange(3) == top[:, None]) == (group == "top")
                    mask &= valid[:, None]
                    ix = frame.side.values
                    included = mask[ix]
                    free = (frame.used.values[:, None] & (1 << np.arange(3))) == 0
                    selected = frame.slot.values[:, None] == np.arange(10, 13)
                    obs = [included.sum(), (included & free).sum(), (included & selected).sum()]
                    sim = slots.reshape(-1, 12, 9)[:, 9:, 3 + 3 * k : 6 + 3 * k][mask].sum(0)
                    for model, v in [(name, sim), ("Observed", obs)]:
                        if model == "Observed" and name != "HB3":
                            continue
                        self.rows.append(
                            dict(
                                year=year,
                                model=model,
                                group=group,
                                teams=int(valid.sum()),
                                state=["first_third", "lone_third"][k],
                                starts=v[0],
                                free=v[1],
                                called=v[2],
                            )
                        )
            return scores, np.ascontiguousarray(slots[:, :, :, :3])

        return simulate


if __name__ == "__main__":
    d = Timing()
    run(
        ["HB3", "Player"],
        1000,
        42,
        "TimingSimulation",
        d.rates,
        2005,
        target_base=3,
        policy=d.selector,
    )
    t = pd.DataFrame(d.rows)
    d.out.write("timing", t)
    d.out.finish(
        t.groupby(["state", "group", "model"])[["starts", "free", "called"]]
        .sum()
        .round(1)
        .to_string()
    )
