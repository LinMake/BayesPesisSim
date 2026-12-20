"""Isolate joker conservation and observed scoring attempts from third alone."""
import numpy as np
import pandas as pd
from .event_study import run
from .joker_decisions import Decisions, SLOTS
from .second import second_sources, synchronized

NAMES = ["HB3", "Player", "Reserve", "Outs", "Role", "Slot", "Batter"]


def leader(ids, history):
    counts = history[history.confirmed].batter.value_counts()
    n = counts.reindex(ids.ravel(), fill_value=0).values.reshape(ids.shape)
    top = n.max(1, keepdims=True)
    return (n == top) & (top > 0) & ((n == top).sum(1, keepdims=True) == 1)


def conserve(joint, leaders):
    """Transfer half of the leader's selection mass to regular batting before third is occupied."""
    result = joint.copy()
    result[:, (np.arange(192) & 4) == 0] *= np.where(leaders[:, None, None, :], 0.5, 1.0)
    return result


def pooled(train, q, keys, prior, strength):
    stats = train.groupby(keys).confirmed.agg(["sum", "size"])
    merged = q[keys].merge(stats, on=keys, how="left", validate="m:1", sort=False)
    return (merged["sum"].fillna(0).to_numpy() + strength * prior) / (
        merged["size"].fillna(0).to_numpy() + strength
    )


def estimates(train, q):
    """Fixed prior counts. No current-season labels or observed test player IDs."""
    train = train.assign(group=(train.slot.astype(int) - 1) // 3)
    q = q.assign(group=(q.slot.astype(int) - 1) // 3)
    outs = pooled(train, q, ["outs"], train.confirmed.mean(), 20)
    role = pooled(train, q, ["outs", "group"], outs, 40)
    slot = pooled(train, q, ["outs", "slot"], role, 40)
    # Residual individual propensity after accounting for the historical mix of slots and outs.
    ref = pooled(
        train,
        train,
        ["outs", "slot"],
        pooled(
            train,
            train,
            ["outs", "group"],
            pooled(train, train, ["outs"], train.confirmed.mean(), 20),
            40,
        ),
        40,
    )
    stats = (
        train.assign(delta=train.confirmed.astype(float) - ref, info=ref * (1 - ref))
        .groupby("batter")[["delta", "info"]]
        .sum()
    )
    player = stats.reindex(q.batter, fill_value=0)
    shift = (player.delta / (player["info"] + 4)).to_numpy()
    batter = 1 / (1 + np.exp(-shift) * (1 - slot) / slot)
    return dict(Outs=outs, Role=role, Slot=slot, Batter=batter)


class Study(Decisions):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        out.config["research"].update(
            reference="Player", change="Isolated reserve policy or lone-third attempt rate"
        )
        self.tags, _ = second_sources(out, 3)
        for year, batch in q.groupby("year"):
            train = self.tags[self.tags.year < year]
            for name, p in estimates(train, batch).items():
                result[name][q.year.eq(year).to_numpy()] = p
        return result

    def selector(self, name):
        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.build(year)
            table = self.tables["Player"]
            if name == "Reserve":
                from bayespesissim.config import matches

                g = matches().loc[self.order[year]]
                keys = list(zip(np.repeat(g.index, 2), g[["raw_home", "raw_away"]].values.ravel()))
                ids = self.line.loc[keys, SLOTS].to_numpy()
                table = conserve(table, leader(ids, self.tags[self.tags.year < year]))
            choices = None if name == "HB3" else table.cumsum(-1).reshape(-1, 2, 192, 9, 3)
            scores, slots = synchronized(
                n, seed, *args, target=4, choices=choices, audit=True, attempt=True
            )
            np.save(self.out.folder / f"{year}_{name}.npy", slots[:, :, 9:, 3:])
            return scores, np.ascontiguousarray(slots[:, :, :, :3])

        return simulate


if __name__ == "__main__":
    d = Study("AttemptAudit")
    run(NAMES, 10000, 42, "Attempts", d.rates, 2005, target_base=3, policy=d.selector, attempt=True)
    d.out.finish("Prior-season joker policies for scoring attempt models.")
