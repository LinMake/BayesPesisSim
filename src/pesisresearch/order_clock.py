"""Isolate regular capacity, within-half skips and repeated run pairs."""
import argparse
import numpy as np
import pandas as pd
from .joker_remaining import JokerRemaining, SEEDS, replicate
from .joker_decisions import KEY

STAGES = {"FourthOpen": 2, "Nine": 4, "SkipClock": 5, "PairClock": 6}
MODELS = list(STAGES)
CLOCK = ["turns", "joker_only", "skipped_slots", "pairs", "stops", "terminal_ties", "extended_stops"]


def replay(d):
    """Infer pre-batter positions without clipping contradictory observations.

    First regular anchors the order. The cursor continues across run pairs,
    including a pair driven in by a joker. Retain the raw disagreements.
    """
    rows = []
    previous = None
    for x in d.sort_values(KEY + ["appearance"]).itertuples():
        key = (x.game_id, x.period, x.inning, x.turn)
        if key != previous:
            left, cursor, used, runs = 9, None, 0, 0
            clean = True
            previous = key
        before = left
        i = int(x.slot) - 1
        gap = 0
        conflict = False
        if i < 9:
            if cursor is not None:
                gap = (i - cursor) % 9
            cursor = (i + 1) % 9
            left -= gap + 1
            conflict = left < 0
        else:
            bit = 1 << (i-9)
            conflict = bool(used & bit)
            used |= bit
        clean = clean and not conflict
        pairs = (runs + x.runs)//2 - runs//2
        rescued = pairs > 0 and left == 0 and used == 7
        if pairs:
            left = 9
        exhausted = left == 0 and used == 7
        terminal = x.t == 24
        third = x.outs + x.made >= 3
        rows.append((x.year, x.inning+1, x.appearance, before, left,
                     gap, int(gap > 0 and x.s % 8 != 0), pairs, pairs * (i >= 9),
                     int(rescued), int(conflict), int(clean), int(exhausted),
                     int(exhausted and not terminal), int(exhausted and third),
                     int(terminal and x.end == "rotation_candidate"),
                     int(exhausted and terminal and x.end == "rotation_candidate"),
                     int(runs >= 2), int(i >= 9)))
        runs += x.runs
    return pd.DataFrame(rows, columns=[
        "year", "inning", "appearance", "before", "after", "skipped_slots", "occupied_gap",
        "pairs", "joker_pairs", "rescued", "conflict", "clean", "exhausted", "continued",
        "third_ties", "candidate", "matched", "extended", "joker"])


class OrderClock(JokerRemaining):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        out.config["research"].update(change="Regular allowance, skips and run pairs")
        self.clocks = []
        return result

    def rule_options(self, name):
        opts = super().rule_options("FourthOpen")
        opts["rule"] = STAGES["PairClock" if name == "CleanClock" else name]
        return opts

    def record_slots(self, year, name, slots):
        super().record_slots(year, name, slots[..., :1955])
        if name == "FourthOpen":
            return
        keep = ~np.isin(self.order[year], [76284, 76412])
        v = slots[keep, ..., 1955:].sum((0,1)).reshape(12,4,7)
        np.testing.assert_allclose(v[..., 0].sum(0), slots[keep, ..., 57:61].sum((0,1,2)))
        np.testing.assert_allclose(v[..., 4].sum(0),
                                   slots[keep, :, :4, 115].sum((0,1)))
        ix = pd.MultiIndex.from_product([range(1,13), range(1,5)], names=["turn_band", "inning"])
        z = pd.DataFrame(v.reshape(-1,7), index=ix, columns=CLOCK).reset_index()
        self.clocks.append(z.assign(model=name, year=year))
        self.out.write("clock", pd.concat(self.clocks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--replicate", action="store_true")
    group.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    if args.clean:
        for index in (0, *SEEDS):
            replicate(OrderClock, ["CleanClock"], "CleanClock", index, exclude_rotation=True)
    elif args.replicate:
        for index in SEEDS:
            replicate(OrderClock, MODELS[1:], "OrderClock", index)
    else:
        replicate(OrderClock, MODELS, "OrderClock", 0)
