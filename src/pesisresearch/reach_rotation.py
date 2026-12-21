"""Empty-base transitions and regulation inning openers on TrackRun2."""
import numpy as np
import pandas as pd
from scipy.special import logit
from .joint_matches import JointMatches
from .runner_seeds import replicate, SEEDS

MODELS = ["TrackRun2", "ReachSlot", "ReachHalf", "OpenOrder", "OpenInning", "Combined"]
PARENT = dict(zip(MODELS[1:], ["TrackRun2", "ReachSlot", "TrackRun2", "OpenOrder", "OpenOrder"]))
KEY = ["game_id", "period", "home"]
COLUMNS = (["appearances", "lone"] + [f"empty{i}" for i in range(3)]
           + [f"first{i}" for i in range(3)] + ["occupied"]
           + [f"open{i}" for i in range(4)] + [f"shift{i}" for i in range(9)])


def annotate(data):
    """Infer a relative opening position, without claiming an intentional skip."""
    d = data.sort_values(KEY + ["inning", "appearance"]).copy()
    d["slot"] = d.slot.astype(int)
    d["opener"] = ~d.duplicated(KEY + ["inning"])
    regular = d[d.slot <= 9]
    prev = regular.groupby(KEY).slot.shift()
    previous_inning = regular.groupby(KEY).inning.shift()
    d["shift"] = ((regular.slot - 1 - prev) % 9).where(
        regular.opener & (regular.inning == previous_inning + 1))
    d["cursor"] = prev % 9
    return d


def opening_cdf(train, skip, split):
    """Shrink the learned opening order toward the frozen empty-base policy."""
    rows = train[train["shift"].notna()]
    counts = np.zeros((3, 9, 9))
    np.add.at(counts, (rows.inning.astype(int)-1, rows.cursor.astype(int),
                       rows["shift"].astype(int)), 1)
    prior = np.diff(skip[0], axis=1, prepend=0)
    pooled = counts.sum(0) + 20 * prior
    pooled /= pooled.sum(1, keepdims=True)
    by_inning = counts + 60 * pooled if split else np.broadcast_to(pooled, counts.shape)
    cdf = (by_inning / by_inning.sum(2, keepdims=True)).cumsum(-1)
    cdf[..., -1] = 1
    return np.concatenate([skip, cdf])


def slot_offsets(train):
    """Estimate empty-to-lone-first odds by slot relative to its three-slot role."""
    a = train[train.usable & train["mask"].eq(0)]
    counts = np.zeros((12, 3, 2))
    np.add.at(counts, (a.slot-1, a.outs, (a.t % 8 == 1).astype(int)), 1)
    role = counts.reshape(4, 3, 3, 2).sum(1).repeat(3, axis=0)
    prior = (role[..., 1] + .5) / (role.sum(-1) + 1)
    p = (counts[..., 1] + 120 * prior) / (counts.sum(-1) + 120)
    return logit(p) - logit(prior)


def adjusted(original, offsets, half):
    """Only alter acceptance weights for starts with all bases empty."""
    result = original.copy()
    lone = np.arange(125) % 25 % 8 == 1
    for outs in range(3):
        part = result[..., 8*outs, :]
        if half:
            np.sqrt(part, out=part)
        part[..., lone] *= np.exp(offsets[:, outs, None])
        part /= part.max(axis=-1, keepdims=True)
    return result


def historical(d, index):
    obs = pd.DataFrame(index=d.index)
    obs["appearances"] = 1
    obs["lone"] = d["mask"].eq(1)
    empty = d["mask"].eq(0)
    for i in range(3):
        obs[f"empty{i}"] = empty & d.outs.eq(i)
        obs[f"first{i}"] = obs[f"empty{i}"] & d.t.mod(8).eq(1)
    obs["occupied"] = empty & d.t.mod(2).eq(1)
    for i in range(4):
        obs[f"open{i}"] = d.opener & d.inning.eq(i)
    for i in range(9):
        obs[f"shift{i}"] = d["shift"].eq(i)
    obs = pd.concat([d[index.names], obs], axis=1)
    result = obs.groupby(index.names)[COLUMNS].sum().reindex(index, fill_value=0)
    if result.appearances.sum() != len(d):
        raise ValueError("Unmatched batting slots")
    return result


class ReachOrder(JointMatches):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        out.config["research"].update(reference=methods[0], change="First base and rotation")
        self.sequence = annotate(self.data)
        self.counts = []
        self.calibration = []
        return result

    def prepare(self, year):
        super().prepare(year)
        self.original = self.skills
        self.past = self.sequence[self.sequence.year < year]
        self.offsets = slot_offsets(self.past)
        self.index = pd.MultiIndex.from_product([self.order[year], [True, False], range(1,13)],
                                                names=["game_id", "home", "slot"])
        test = self.sequence[self.sequence.game_id.isin(self.order[year])]
        if set(self.past.game_id).intersection(test.game_id) or not test.year.eq(year).all():
            raise ValueError("History overlap")
        self.observed = historical(test, self.index)
        # Compare players relative to the background of their own batting slot.
        slot = np.tile(np.arange(12), len(self.index)//12)
        i = self.players.get_indexer(self.ids.ravel())
        effect = logit(self.rates_by_player[i, slot, 0]) - logit(self.bg[slot, 0])
        self.band = np.select([effect < -.1, effect > .1], ["low", "high"], "middle")
        for s in range(12):
            self.calibration.append(dict(year=year, slot=s+1,
                                         **{f"shift{o}": self.offsets[s, o] for o in range(3)}))
        self.out.write("offsets", self.calibration)

    def matchup_table(self, name):
        self.arm = name
        return np.pad(super().matchup_table("TrackRun2"), ((0,0), (0,0), (0,0), (0,0), (0,27)))

    def simulation_inputs(self, year, args):
        self.skills = self.original
        if self.arm in ("ReachSlot", "ReachHalf", "Combined"):
            self.skills = adjusted(self.original, self.offsets, self.arm == "ReachHalf")
        if self.arm in ("OpenOrder", "OpenInning", "Combined"):
            skip = opening_cdf(self.past, args[2], self.arm == "OpenInning")
            args = (*args[:2], skip, *args[3:])
        return args

    def record_slots(self, year, name, slots):
        super().record_slots(year, name, slots)
        sim = pd.DataFrame(slots[..., 133:].reshape(-1, 22), columns=COLUMNS, index=self.index)
        np.testing.assert_allclose(sim.lone.sum(), slots[..., 116].sum(), atol=1e-8)
        np.testing.assert_allclose(sim.appearances.sum(), slots[..., 9:33].sum(), atol=1e-8)
        for src, frame in [("observed", self.observed), (name, sim)]:
            if src == "observed" and any(x.model.iloc[0] == src and x.year.iloc[0] == year
                                         for x in self.counts):
                continue
            table = frame.assign(band=self.band).groupby(["slot", "band"])[COLUMNS].sum()
            self.counts.append(table.reset_index().assign(year=year, model=src))
        self.out.write("counts", pd.concat(self.counts))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--replicate", action="store_true", help="Repeat the pooled opener test")
    if parser.parse_args().replicate:
        for index in SEEDS:
            replicate(ReachOrder, ["OpenOrder"], "ReachOrder", index)
    else:
        replicate(ReachOrder, MODELS, "ReachOrder", 0)
