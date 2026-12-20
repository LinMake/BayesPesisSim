"""Sequentially calibrate the existing Player policy with past out-of-season forecasts."""
from argparse import ArgumentParser
import numpy as np
import pandas as pd
from bayespesissim.config import matches
from .event_study import run
from .joker_decisions import Decisions, SLOTS, lookup, evaluate
from .scoring_attempt import leader
from .second import second_sources, synchronized
from .joker_accuracy import detail, interval

MODELS = ["Player", "Third", "Outs", "Save", "Leader", "Slot10", "LoneCall", "LonePick"]


def tilt(p, delta):
    """Multiply odds by exp(delta), preserving probabilities of zero and one."""
    w = np.exp(delta)
    return w * p / (1 + p * (w - 1))


def offset(p, y):
    # One coefficient with a normal prior, SD 0.5. Fixed for every comparison.
    b = 0.0
    for _ in range(10):
        q = tilt(p, b)
        b += ((y - q).sum() - 4 * b) / ((q * (1 - q)).sum() + 4)
    return b


def adjust(joint, feature, b, conditional=False):
    """Reweight a subset of slots, leaving the total call rate fixed for choice-only tests."""
    mass = joint.sum(-1, keepdims=True) if conditional else 1.0
    inside = (joint * feature).sum(-1, keepdims=True)
    share = inside / np.where(mass > 0, mass, 1.0)
    return joint * np.where(feature, np.exp(b), 1.0) / (1 + share * np.expm1(b))


def fit(train, p):
    """Only historical observed decisions and their prior-season predictions enter."""
    third = train["mask"].to_numpy() >= 4
    call = train.choice.to_numpy() > 0
    base = p.sum(1)
    b = offset(base[third], call[third])
    fitted = tilt(base, b * third)
    out = [b]
    for k in range(3):
        take = third & (train.outs.to_numpy() == k)
        out.append(offset(fitted[take], call[take]))
    top = train[["top0", "top1", "top2"]].to_numpy(bool)
    selected = train.choice.to_numpy()[:, None] == np.arange(1, 4)
    hit = (selected & top).any(1)
    prob = (p * top).sum(1)
    out.append(offset(prob[~third], hit[~third]))
    take = third & call
    out.append(offset(prob[take] / base[take], hit[take]))
    changed = adjust(p, top, out[-1], True)
    out.append(offset(changed[take, 0] / base[take], selected[take, 0]))
    # Post-hoc split. Calibrate only the lone-third subgroup.
    lone = train["mask"].to_numpy() == 4
    local = tilt(fitted, np.array(out[1:4])[train.outs.to_numpy(int)])
    out.append(offset(local[lone], call[lone]))
    changed = adjust(changed, np.arange(3) == 0, out[6], True)
    take = lone & call
    out.append(offset((changed * top).sum(1)[take] / base[take], hit[take]))
    return out


def stages(p, state, top, coef):
    """State and leader masks broadcast across fixtures, cursors and unused slots."""
    third = (state & 4) != 0
    yield "Player", p
    p = adjust(p, third, coef[0])
    yield "Third", p
    for k in range(3):
        p = adjust(p, third & ((state // 8) == k), coef[k + 1])
    yield "Outs", p
    p = adjust(p, (~third) & top, coef[4])
    yield "Save", p
    p = adjust(p, third & top, coef[5], True)
    yield "Leader", p
    p = adjust(p, third & (np.arange(3) == 0), coef[6], True)
    yield "Slot10", p
    lone = (state % 8) == 4
    p = adjust(p, lone, coef[7])
    yield "LoneCall", p
    yield "LonePick", adjust(p, lone & top, coef[8], True)


class Screen(Decisions):
    def __init__(self, follow=False):
        super().__init__("ScorerExtra" if follow else "ScorerAudit")
        self.tags, _ = second_sources(self.out, 3)
        self.records = []
        self.params = []
        self.evals = []

    def rates(self, out, methods, history, q):
        r = super().rates(out, methods, history, q)
        out.config["research"].update(reference="Player", change="Scoring joker selection only")
        f = matches()
        self.order[2022] = f[f.year == 2022].index.to_numpy()
        self.build(2022)
        return r

    def build(self, y):
        super().build(y)
        name, test, joint = self.direct[-2]
        if name != "Player":
            raise ValueError("Check upstream policy ordering")
        g = matches().loc[self.order[y]]
        keys = list(zip(np.repeat(g.index, 2), g[["raw_home", "raw_away"]].values.ravel()))
        ids = self.line.loc[keys, SLOTS].to_numpy()
        leaders = leader(ids, self.tags[self.tags.year < y])
        team = pd.MultiIndex.from_tuples(keys).get_indexer(
            pd.MultiIndex.from_frame(test[["game_id", "offense"]])
        )
        test = test.copy()
        test[["top0", "top1", "top2"]] = leaders[team]
        if self.records:
            train = pd.concat([a for a, _ in self.records])
            if train.year.max() >= y:
                raise ValueError("Nonchronological calibration")
            coef = fit(train, np.concatenate([p for _, p in self.records]))
            self.params.append([y, *coef])
            state = (np.arange(192) % 24)[None, :, None, None]
            self.tables = dict(
                stages(self.tables["Player"], state, leaders[:, None, None, :], coef)
            )
            for m, table in self.tables.items():
                prob = table[(team, *lookup(test))]
                self.evals.append((m, test, prob))
        self.records.append((test, joint))

    def selector(self, name):
        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.build(year)
            choices = self.tables[name].cumsum(-1).reshape(-1, 2, 192, 9, 3)
            scores, slots = synchronized(n, seed, *args, target=4, choices=choices, audit=True)
            np.save(self.out.folder / f"{year}_{name}.npy", slots[:, :, 9:, 3:])
            return scores, np.ascontiguousarray(slots[:, :, :, :3])

        return simulate

    def finish(self):
        rows = []
        effects = []
        for group in ["all", "third", "lone", "two_outs"]:
            previous = None
            for name in MODELS:
                frames = [(a, p) for m, a, p in self.evals if m == name]
                a = pd.concat([t for t, _ in frames], ignore_index=True)
                p = np.concatenate([x for _, x in frames])
                keep = {
                    "all": a.year > 0,
                    "third": a["mask"] >= 4,
                    "lone": a["mask"] == 4,
                    "two_outs": (a["mask"] >= 4) & a.outs.eq(2),
                }[group]
                a = a[keep]
                p = p[keep]
                data = detail(a, p)
                for year in ["all", 2023, 2024, 2025, 2026]:
                    ix = (a.year > 0 if year == "all" else a.year == year).values
                    subset = data[ix]
                    row = evaluate(a[ix], p[ix], name, year)
                    row.update(group=group, identity=subset[subset.which.notna()].hit.mean())
                    rows.append(row)
                if previous is not None:
                    for metric in ["when", "which", "joint"]:
                        delta = (data[metric] - previous[metric]).dropna()
                        lo, hi = interval(delta, data.day, self.out.config["research"])
                        effects.append(
                            dict(
                                group=group,
                                model=name,
                                metric=metric,
                                delta=delta.mean(),
                                low=lo,
                                high=hi,
                            )
                        )
                previous = data
        self.out.write(
            "parameters",
            pd.DataFrame(
                self.params,
                columns=[
                    "year",
                    "third",
                    "out0",
                    "out1",
                    "out2",
                    "save",
                    "leader",
                    "slot10",
                    "lone_call",
                    "lone_pick",
                ],
            ),
        )
        self.out.write("direct", rows)
        self.out.write("changes", effects)
        self.out.finish("Chronological scoring-joker contrasts.")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--follow", action="store_true")
    follow = parser.parse_args().follow
    d = Screen(follow)
    names = ["Player", *MODELS[-2:]] if follow else MODELS[:-2]
    run(
        names,
        10000,
        42,
        "ScorerFollow" if follow else "ScorerPolicy",
        d.rates,
        2005,
        target_base=3,
        policy=d.selector,
    )
    d.finish()
