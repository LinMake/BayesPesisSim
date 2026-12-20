"""Estimate the joker call and choice separately using pre-decision information."""
from argparse import ArgumentParser
import numpy as np
import pandas as pd
from bayespesissim.config import MODEL, FEATURES, OUTPUT, matches
from bayespesissim.simulation.batting_roles import policy
from .common import Snapshot
from .metrics import binary
from .second import synchronized
from .event_study import run

MODELS = ["HB3", "When", "Which", "Player", "Lone"]
KEY = ["game_id", "period", "inning", "turn"]
SLOTS = ["10", "11", "12"]


def reconstruct(a):
    """The used mask is per half. Treat the regular cursor as unknown until anchored."""
    a = a.sort_values(KEY + ["appearance"]).copy()
    if not a.appearance.eq(a.groupby(KEY).cumcount() + 1).all():
        raise ValueError("Missing or repeated appearance")
    state = []
    previous = None
    for row in a.itertuples():
        key = (row.game_id, row.period, row.inning, row.turn)
        if key != previous:
            previous = key
            used = 0
            valid = True
            cursor = 0 if row.inning == 0 else -1
        slot = int(row.slot)
        if not 1 <= slot <= 12:
            raise ValueError("Invalid slot")
        bit = 1 << (slot - 10) if slot >= 10 else 0
        repeat = bool(used & bit)
        valid = valid and not repeat
        state.append((used, cursor, repeat, valid and cursor >= 0))
        used |= bit
        if slot < 10:
            cursor = slot % 9
    a[["used", "cursor", "repeat", "eligible"]] = pd.DataFrame(state, index=a.index)
    a["choice"] = np.maximum(a.slot.astype(int) - 9, 0)
    return a


def split_policy(a, original):
    """Preserve the old surviving slot probabilities for the When-only contrast."""
    masses = np.diff(original, axis=2, prepend=0)
    available = (np.arange(8)[:, None] & (1 << np.arange(3))) == 0
    base = (available[:, None, None, :] * masses).reshape(192, 9, 3)
    p = base.sum(-1, keepdims=True)
    share = base / np.where(p > 0, p, 1)
    count = np.zeros((192, 9, 4))
    np.add.at(count, (a.s + 24 * a.used, a.cursor, a.choice), 1)
    taken = count[:, :, 1:]
    calls = taken.sum(-1, keepdims=True)
    # Fixed pseudocounts. The no-joker option remains possible even in rare states.
    when = (calls + 20 * p) / (count.sum(-1, keepdims=True) + 20)
    which = (taken + 10 * share) / (calls + 10)
    return base, when, share, which


def lookup(a):
    return ((a.s + 24 * a.used).to_numpy(int), a.cursor.to_numpy(int))


def player_factors(a, which):
    """Historical selection vs expected selection by announced player and third occupied."""
    j = a[a.choice > 0]
    expected = which[lookup(j)]
    parts = []
    for i, slot in enumerate(SLOTS):
        parts.append(
            pd.DataFrame(
                dict(
                    player=j[slot],
                    third=(j.s & 4) > 0,
                    observed=(j.choice == i + 1).astype(int),
                    expected=expected[:, i],
                )
            )
        )
    t = pd.concat(parts).groupby(["player", "third"]).sum()
    return (t.observed + 20) / (t.expected + 20)


def personalize(which, ids, factors):
    # ids has one row per team-game, in home then away fixture order.
    z = np.empty((len(ids), 2, 3))
    for flag in [0, 1]:
        weights = factors.xs(bool(flag), level="third")
        z[:, flag, :] = weights.reindex(ids.ravel(), fill_value=1).to_numpy().reshape(-1, 3)
    raw = which[None, ...] * z[:, ((np.arange(192) & 4) > 0).astype(int), None, :]
    total = raw.sum(-1, keepdims=True)
    return raw / np.where(total > 0, total, 1)


def evaluate(rows, joint, model, year):
    called = rows.choice.to_numpy() > 0
    p = joint.sum(1)
    outcome = dict(model=model, year=year, **binary(called.astype(int), p)[0])
    # Score the actual slot conditional on a call and at least two unused jokers.
    free = called & rows.used.isin([0, 1, 2, 4]).to_numpy()
    conditional = joint[free] / p[free, None]
    target = rows.choice.to_numpy(int)[free] - 1
    selected = conditional[np.arange(len(target)), target]
    outcome.update(
        choices=len(target),
        slot_loss=-np.log(selected.clip(1e-12)).mean(),
        slot_accuracy=(conditional.argmax(1) == target).mean(),
        slot_brier=((conditional - np.eye(3)[target]) ** 2).sum(1).mean(),
        joint_loss=-np.log(
            np.where(
                called, joint[np.arange(len(rows)), rows.choice.to_numpy(int) - 1], 1 - p
            ).clip(1e-12)
        ).mean(),
    )
    return outcome


class Decisions:
    def __init__(self, label="JokerAudit"):
        out = Snapshot(label)
        raw = pd.read_parquet(out.source(MODEL / "states.parquet"))
        line = pd.read_csv(out.source(FEATURES / "line.csv")).set_index(
            ["game_id", "team"], verify_integrity=True
        )
        self.line = line
        a = reconstruct(raw).join(line[SLOTS], on=["game_id", "offense"], validate="m:1")
        if a[SLOTS].isna().any().any():
            raise ValueError("Missing starting joker")
        a["unknown"] = a.cursor < 0
        a["call"] = a.choice > 0
        a["different"] = a.call & (a.batter != a[SLOTS].to_numpy()[np.arange(len(a)), a.choice - 1])
        a["exhausted"] = a.used == 7
        out.write(
            "audit",
            a.groupby("year")
            .agg(
                rows=("slot", "size"),
                unknown=("unknown", "sum"),
                repeated=("repeat", "sum"),
                eligible=("eligible", "sum"),
                calls=("call", "sum"),
                different=("different", "sum"),
                exhausted=("exhausted", "sum"),
            )
            .reset_index(),
        )
        a.to_parquet(out.folder / "history.parquet", index=False)
        self.raw = raw
        self.a = a[a.eligible]
        self.out = out
        self.results = []
        self.direct = []
        self.year = None

    def build(self, y):
        a = self.a[self.a.year < y]
        base, when, share, which = split_policy(a, policy(self.raw[self.raw.year < y])[0])
        f = matches()
        games = f[f.year == y]
        # Align exactly to the forecast grid used in simulations.
        games = games.loc[self.order[y]]
        keys = list(zip(np.repeat(games.index, 2), games[["raw_home", "raw_away"]].values.ravel()))
        ids = self.line.loc[keys, SLOTS].to_numpy()
        personal = personalize(which, ids, player_factors(a, which))
        self.tables = {
            "HB3": base,
            "When": when * share,
            "Which": when * which,
            "Player": when * personal,
        }
        # Follow-up: change only the source of player evidence for third alone.
        lone_mask = (np.arange(192) % 8) == 4
        special = player_factors(a[a["mask"] == 4], which)
        together = player_factors(a, which)
        combined = pd.concat([together.xs(False, level="third", drop_level=False), special])
        alt = personalize(which, ids, combined)
        alt[:, ~lone_mask] = personal[:, ~lone_mask]
        self.tables["Lone"] = when * alt
        test = self.a[(self.a.year == y) & (self.a.used != 7) & self.a.game_id.isin(games.index)]
        team = pd.MultiIndex.from_tuples(keys).get_indexer(
            pd.MultiIndex.from_frame(test[["game_id", "offense"]])
        )
        if (team < 0).any():
            raise ValueError("Team mismatch")
        index = lookup(test)
        for name, table in self.tables.items():
            joint = table[(team, *index)] if table.ndim == 4 else table[index]
            self.results.append(evaluate(test, joint, name, y))
            self.direct.append((name, test, joint))
        self.year = y

    def rates(self, out, methods, history, q):
        self.order = {y: g.game_id.unique() for y, g in q.groupby("year")}
        out.config["research"]["change"] = "Joker timing, slot and starter preference only"
        return {name: np.full(len(q), -1.0) for name in methods}

    def selector(self, name):
        def simulate(n, seed, *args):
            y = seed - 42
            if self.year != y:
                self.build(y)
            if name == "HB3":
                return synchronized(n, seed, *args, target=4)
            table = self.tables[name]
            if table.ndim == 3:
                table = np.broadcast_to(table, (2 * len(self.order[y]), *table.shape))
            choices = table.cumsum(-1).reshape(-1, 2, 192, 9, 3)
            return synchronized(n, seed, *args, target=4, choices=choices)

        return simulate

    def finish(self):
        for name in MODELS:
            xs = [(a, p) for m, a, p in self.direct if m == name]
            self.results.append(
                evaluate(
                    pd.concat([a for a, p in xs]), np.concatenate([p for a, p in xs]), name, "all"
                )
            )
        self.out.write("decisions", self.results)
        self.out.finish(pd.DataFrame(self.results).tail(4).round(6).to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--lone", action="store_true")
    lone = parser.parse_args().lone
    d = Decisions("JokerLoneAudit" if lone else "JokerAudit")
    run(
        ["HB3", "Lone"] if lone else MODELS[:-1],
        10000,
        42,
        "JokerLone" if lone else "JokerDecisions",
        d.rates,
        2005,
        target_base=3,
        policy=d.selector,
    )
    d.finish()
