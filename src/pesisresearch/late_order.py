"""Separate regular returns, recorded skips and pressure on the last three turns."""
import argparse
import numpy as np
import pandas as pd
from bayespesissim.config import REPLAY
from .movement_rows import KEYS, PLAYS, OPTIONAL, trailing_skips
from .order_clock import OrderClock, replay, SEEDS, replicate
from .joker_decisions import KEY
from .turns import annotate, adjust

MODELS = ["CleanClock", "Return", "Marked", "Last", "Three", "Score"]
COLS = ["n", "out", "terminal", "score", "extension", "joker", "jump", "links", "returns"]


def verified_gaps(d, markers):
    """Match the exact ordered skipped slots between consecutive regulars."""
    pending = []
    previous = None
    result = []
    for x in d.itertuples():
        half = x.game_id, x.period, x.inning, x.turn
        if half != previous:
            pending = []
            previous = half
        verified = False
        if x.slot <= 9:
            expected = [(x.cursor+k) % 9 + 1 for k in range(x.gap)]
            verified = bool(expected) and expected == pending
            pending = []
        result.append(verified)
        pending.extend(markers.get((*half, x.appearance), []))
    return np.array(result)


def history(out, data):
    d = annotate(out, data.sort_values(KEY + ["appearance"])).reset_index(drop=True)
    clock = replay(d)
    d["gap"] = clock.skipped_slots
    d["clean"] = clock.clean.eq(1)
    d["left"] = clock.before - d.gap + 3 - d.used.map(int.bit_count)
    d["anchored"] = d.slot.le(9).groupby([d[k] for k in KEY]).cumsum() > d.slot.le(9).astype(int)
    pieces = []
    for f in sorted((REPLAY / "plays").glob("*.parquet")):
        if f.name[:4] in set(map(str, range(2021, 2027))):
            p = pd.read_parquet(out.source(f), columns=PLAYS+OPTIONAL+["slot"])
            p = p[p.game_id.isin(d.game_id) & (p.period < 2)]
            pieces.append(p[trailing_skips(p)])
    m = pd.concat(pieces).sort_values(KEYS+["sequence"])
    d["marked"] = verified_gaps(d, m.groupby(KEYS).slot.agg(list).to_dict())
    # Match the same side, not just the first recorded turn of the next inning.
    opener = d[d.appearance == 1][["game_id","period","inning","home","slot","batter"]].copy()
    opener.inning -= 1
    keys = ["game_id","period","inning","home"]
    d = d.join(opener.set_index(keys)[["slot","batter"]].add_prefix("open_"), on=keys)
    d["links"] = d.third & d.slot.le(9) & d.open_slot.le(9)
    d["returns"] = d.links & d.slot.eq(d.open_slot) & d.batter.eq(d.open_batter)
    d["cursor_next"] = d.slot % 9
    d["eligible_gap"] = d.anchored & d.slot.le(9) & d["mask"].eq(0)
    d["n"] = 1
    d["out"] = d.made.gt(0)
    d["terminal"] = d.third
    d["score"] = d.runs.gt(0)
    d["extension"] = d.pair.gt(0)
    d["joker"] = d.slot.gt(9)
    d["jump"] = d.gap
    return d


def returns(d, base):
    """Replace the same-slot mass once. Preserve all relative alternative weights."""
    c = d[d.links]
    counts = np.zeros((24,9,2))
    np.add.at(counts, (c.s, c.cursor_next, c.returns.astype(int)), 1)
    q = (counts[...,1] + 30*(1-base[:,7])) / (counts.sum(-1)+30)
    cdf = np.broadcast_to(base, (24,9,9)).copy()
    cdf[:,:,:8] *= ((1-q)/np.maximum(base[:,7], 1e-12))[...,None]
    return cdf


def skips(d, base):
    # Exclude ambiguous positive gaps, without assuming that they were zero.
    a = d[d.eligible_gap & d.clean & (d.marked | d.gap.eq(0))]
    counts = np.zeros((3,9,9))
    np.add.at(counts, (a.outs, a.cursor, a.gap), 1)
    counts += 30*np.diff(base, axis=-1, prepend=0)
    cdf = counts.cumsum(-1)
    return cdf/cdf[..., -1:]


def pressure(d):
    """Match base/out state. Tilt a full transition, retaining joint outcomes."""
    d = d[d.clean & d.usable & d.left.between(1,12)]
    bg = d[~((d.end == "rotation_candidate") & (d.t == 24))]
    weights = np.ones((3,24,3,2))
    scoring = weights.copy()
    for state, group in bg.groupby("s"):
        cat = group.out.astype(int) + group.third.astype(int)
        counts = np.zeros((3,2))
        np.add.at(counts, (cat,group.score.astype(int)), 1)
        for left in (1,2,3):
            a = d[(d.s == state) & (d.left == left)]
            if not len(a):
                continue
            # Third out vs continuing play and other outs conditional on survival.
            target = np.bincount(a.out.astype(int)+a.third.astype(int), minlength=3)
            pooled = counts.sum(1)
            ratio = (target + 40*(pooled+.5)/(pooled.sum()+1.5))/(pooled+.5)
            w = ratio[:,None]*np.ones((1,2))
            weights[left-1,state] = w/w.max()
            mass = counts*w
            shift = adjust(mass[:,1].sum()/mass.sum(), a.score.sum(), len(a), 50)
            w[:,1] *= np.exp(shift)
            scoring[left-1,state] = w/w.max()
    return weights, scoring


class LateOrder(OrderClock):
    def rates(self, out, methods, history_start, q):
        result = super().rates(out, methods, history_start, q)
        out.config["research"].update(change="Returns, verified skips and late pressure",
                                      exclude_rotation=True)
        self.evidence = history(self.out, self.batting)
        self.depth = []
        return result

    def prepare(self, year):
        super().prepare(year)
        d = self.evidence
        self.train = d[d.year < year]
        test = d[d.game_id.isin(self.order[year])]
        if not test.year.eq(year).all() or set(self.train.game_id) & set(test.game_id):
            raise ValueError("Invalid history")
        self.odds, self.scoring = pressure(self.train)
        valid = test[test.clean & test.left.between(1,12)]
        self.depth.append(valid.groupby("left")[COLS].sum().reset_index().assign(
            year=year, model="observed"))

    def simulation_inputs(self, year, args):
        args = super().simulation_inputs(year,args)
        self.opening = args[2][3]
        return args

    def rule_options(self, name):
        opts = super().rule_options("CleanClock")
        stage = MODELS.index(name)
        opening = np.tile(self.opening, (24,1,1))
        if stage:
            opening = returns(self.train, self.opening)
        if stage >= 2:
            policy = opts["inning_policy"]
            cdf = skips(self.train, self.base_skip[0])
            opts["inning_policy"] = (policy[0], np.tile(cdf, (4,1,1,1)), *policy[2:])
        w = np.ones_like(self.odds)
        if stage >= 3:
            w[0] = self.odds[0]
        if stage >= 4:
            w[:] = self.odds if stage == 4 else self.scoring
        return dict(**opts, late=(opening,w))

    def record_slots(self, year, name, slots):
        super().record_slots(year, name, slots[..., :1983])
        a = slots[~np.isin(self.order[year], [76284,76412])]
        v = a[...,1983:].sum((0,1))
        np.testing.assert_allclose(v[:,0].sum(), a[...,133].sum())
        self.depth.append(pd.DataFrame(v, columns=COLS).assign(
            left=np.arange(1,13), year=year, model=name))
        self.out.write("depth", pd.concat(self.depth))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicate", action="store_true")
    if parser.parse_args().replicate:
        for i in SEEDS:
            replicate(LateOrder, MODELS[1:], "LateOrder", i, exclude_rotation=True)
    else:
        replicate(LateOrder, MODELS, "LateOrder", 0, exclude_rotation=True)
