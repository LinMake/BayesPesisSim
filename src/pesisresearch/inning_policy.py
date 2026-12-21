"""Single-factor sequence experiments on the phase-aware FourthOpen branch."""
import argparse
import numpy as np
import pandas as pd
from .fourth_order import FourthOrder
from .joker_decisions import reconstruct, KEY
from .runner_seeds import replicate, SEEDS

MODELS = ["FourthOpen", "FirstThree", "FirstAll", "Skip", "Call", "Choice"]
PARENT = {m: "FourthOpen" for m in MODELS[1:]}
PARENT["FirstAll"] = "FirstThree"
METRICS = ["n", "zero_out", "first_out", "any_out", "added", "terminal",
           "runs", "empty", "skip_seen", "skipped"]
DIMS = ["slot", "inning", "band"]


def annotate(data):
    d = reconstruct(data)
    d["slot"] = d.slot.astype(int)
    d["band"] = np.searchsorted([1, 2, 3, 6], d.appearance)
    regular = d.slot.le(9).astype(int)
    anchored = regular.groupby([d[c] for c in KEY]).cumsum() > regular
    d["empty"] = d.s.mod(8).eq(0)
    d["skip_seen"] = anchored & regular.eq(1) & d["empty"]
    d["skipped"] = d.skip_seen & d.slot.ne(d.cursor + 1)
    d["n"] = 1
    d["zero_out"] = d.s < 8
    d["added"] = d.t // 8 - d.s // 8
    d["any_out"] = d.added > 0
    d["first_out"] = d.zero_out & d.any_out
    d["terminal"] = d.t == 24
    d["recorded_first"] = d.zero_out & d.made.gt(0)
    return d


def out_weights(d):
    # Compare to the same base/out state and three-slot group across all innings.
    a = d[d.usable]
    counts = np.zeros((5, 4, 24, 2))
    role = (a.slot - 1) // 3
    pool = np.zeros(counts.shape[1:])
    ix = (role, a.s, a.any_out.astype(int))
    np.add.at(pool, ix, 1)
    first = a.inning == 0
    np.add.at(counts, (a.band[first], *(x[first] for x in ix)), 1)
    prior = (pool + .5) / (pool.sum(-1, keepdims=True) + 1)
    relative = (counts + 80 * prior) / prior
    return relative / relative.max(-1, keepdims=True)


def skip_cdf(d, original):
    a = d[d.skip_seen]
    counts = np.zeros((4, 3, 9, 9))
    np.add.at(counts, (a.inning, a.s // 8, a.cursor, (a.slot-1-a.cursor) % 9), 1)
    counts += 30 * np.diff(original, axis=-1, prepend=0)
    cdf = counts.cumsum(-1)
    return cdf / cdf[..., -1:]


def joker_weights(d):
    a = d[d.eligible & d.used.lt(7)]
    counts = np.zeros((4, 192, 9, 4))
    np.add.at(counts, (a.inning, a.s + 24*a.used, a.cursor, a.choice), 1)
    calls = counts[..., 1:].sum(-1)
    total = counts.sum(-1)
    baseline = (calls.sum(0)+.5) / (total.sum(0)+1)
    timing = (calls + 40*baseline) / (total-calls + 40*(1-baseline))
    timing *= (1-baseline)/baseline
    taken = counts[..., 1:]
    prior = (taken.sum(0)+.5) / (calls.sum(0)[..., None]+1.5)
    share = (taken + 20*prior) / (calls[..., None]+20) / prior
    return timing, share


class InningPolicy(FourthOrder):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        out.config["research"].update(change="Sequence, regular jumps and joker usage")
        self.batting = annotate(self.data)
        self.samples = []
        return result

    def prepare(self, year):
        super().prepare(year)
        past = self.batting[self.batting.year < year]
        test = self.batting[self.batting.game_id.isin(self.order[year])]
        if not test.year.eq(year).all() or set(test.game_id) & set(past.game_id):
            raise ValueError("Invalid season split")
        self.samples.append(test.groupby(DIMS)[METRICS + ["made", "recorded_first"]]
                            .sum().reset_index().assign(year=year, model="observed"))
        self.outs_table = out_weights(past)
        self.timing, self.share = joker_weights(past)
        self.skip_rows = past[past.skip_seen]

    def matchup_table(self, name):
        return super().matchup_table("FourthOpen")

    def simulation_inputs(self, year, args):
        self.base_skip = np.tile(args[2][None, :3], (4, 1, 1, 1))
        return super().simulation_inputs(year, args)

    def rule_options(self, name):
        if name not in MODELS:
            raise ValueError(name)
        weights = np.ones_like(self.outs_table)
        if name in ("FirstThree", "FirstAll"):
            stop = 3 if name == "FirstThree" else 5
            weights[:stop] = self.outs_table[:stop]
        skip = skip_cdf(self.skip_rows, self.base_skip) if name == "Skip" else self.base_skip
        policy = (weights, skip, self.timing if name == "Call" else np.ones_like(self.timing),
                  self.share if name == "Choice" else np.ones_like(self.share))
        return dict(**super().rule_options("FourthOpen"), inning_policy=policy)

    def record_slots(self, year, name, slots):
        super().record_slots(year, name, slots[..., :155])
        slots = slots[~np.isin(self.order[year], [76284, 76412])]
        values = slots[..., 155:].reshape(-1, 12, 4, 5, 10).sum(0)
        np.testing.assert_allclose(values[..., 0].sum(), slots[..., 9:33].sum())
        np.testing.assert_allclose(values[..., 6].sum(), slots[..., 33:57].sum())
        index = pd.MultiIndex.from_product([range(1,13), range(4), range(5)], names=DIMS)
        frame = pd.DataFrame(values.reshape(-1, 10), columns=METRICS, index=index)
        self.samples.append(frame.reset_index().assign(year=year, model=name))
        self.out.write("sequences", pd.concat(self.samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicate", action="store_true")
    if parser.parse_args().replicate:
        for index in SEEDS:
            replicate(InningPolicy, MODELS[1:], "InningPolicy", index)
    else:
        replicate(InningPolicy, MODELS, "InningPolicy", 0)
