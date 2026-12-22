"""Distinguish joker availability, calling and selection on FourthOpen."""
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from .inning_policy import InningPolicy
from .joker_decisions import evaluate, lookup, KEY
from .runner_seeds import replicate, SEEDS

MODELS = ["FourthOpen", "Count", "Remaining", "Select"]
ACTIONS = ["regular", "j10", "j11", "j12"]
USED = np.array([bin(i).count("1") for i in range(8)])


def fit(rows, prior):
    """Fit residual call odds by turn and count, then by exact used mask.

    The offset is the existing state/cursor/mask call probability. Penalize
    deviations from the parent by adding 10 units of logit precision.
    """
    t = np.minimum(rows.appearance.to_numpy(int)-1, 12)
    mask = rows.used.to_numpy(int)
    called = rows.choice.to_numpy(int) > 0
    base = logit(prior.sum(1).clip(1e-8, 1-1e-8))

    def correction(group, offset):
        cell = t*8 + group
        coef = np.zeros(13*8)
        for _ in range(15):
            p = expit(offset + coef[cell])
            grad = np.bincount(cell, called-p, minlength=len(coef)) - 10*coef
            info = np.bincount(cell, p*(1-p), minlength=len(coef)) + 10
            coef += np.clip(grad/info, -1, 1)
        return coef.reshape(13, 8)

    count = correction(USED[mask], base)[:, USED]
    exact = count + correction(mask, base + count[t, mask])
    # Relative slot preferences among actual calls. Preserve existing player
    # effects and impossible slots. Single-option decisions need no correction.
    eligible = called & (USED[mask] < 2)
    observed = np.zeros((13, 8, 3))
    expected = np.zeros_like(observed)
    ix = t[eligible], mask[eligible]
    joint = prior[eligible]
    np.add.at(observed, (*ix, rows.choice.to_numpy(int)[eligible]-1), 1)
    np.add.at(expected, ix, joint / joint.sum(1, keepdims=True))
    share = (observed + 20) / (expected + 20)
    turn = np.minimum(np.arange(150), 12)
    return np.exp(count[turn]), np.exp(exact[turn]), share[turn]


def adjust(joint, timing, share):
    """Vector counterpart of the simulator's call and conditional slot draw."""
    p = joint.sum(1, keepdims=True)
    probability = p * timing / (1 - p + p * timing)
    slot = joint * share
    return probability * slot / np.maximum(slot.sum(1, keepdims=True), 1e-15)


def exposure(values, year, model):
    index = pd.MultiIndex.from_product([range(1,5), range(1,151), range(8)],
                                       names=["inning", "appearance", "used"])
    table = pd.DataFrame(values.reshape(-1,4), columns=ACTIONS, index=index)
    return table[table.sum(1) > 0].reset_index().assign(year=year, model=model)


class JokerRemaining(InningPolicy):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        out.config["research"].update(change="Remaining jokers by appearance")
        self.exposures, self.events, self.exclusions = [], [], []
        return result

    def prepare(self, year):
        super().prepare(year)
        d = self.batting
        test = d[d.game_id.isin(self.order[year])]
        # Retain unknown cursors in the availability audit. Censor from the
        # first duplicate joker slot onwards because the mask is ambiguous.
        invalid = test.groupby(KEY).repeat.cummax()
        valid = test[~invalid]
        values = np.zeros((4,150,8,4))
        np.add.at(values, (valid.inning, valid.appearance-1, valid.used, valid.choice), 1)
        self.exposures.append(exposure(values, year, "observed"))
        self.exclusions.append(dict(year=year, rows=len(test), repeated=test.repeat.sum(),
                                    censored=invalid.sum(), unknown=(valid.cursor < 0).sum(),
                                    exhausted=(valid.used == 7).sum()))
        self.out.write("exclusions", self.exclusions)
        # Which is the unpersonalized prior for slot selection. Its call
        # probability is shared by the personalized Player table.
        past = d[(d.year < year) & d.eligible & (d.used < 7)]
        prior = self.tables["Which"][lookup(past)]
        count, exact, share = fit(past, prior)
        self.policies = {
            "FourthOpen": (np.ones_like(count), np.ones_like(share)),
            "Count": (count, np.ones_like(share)),
            "Remaining": (exact, np.ones_like(share)),
            "Select": (exact, share),
        }
        rows, joint = next((a, p) for m, a, p in reversed(self.direct) if m == "Player")
        keep = (rows.period < 2) & rows.game_id.isin(test.game_id)
        rows, joint = rows[keep], joint[keep]
        if not rows.year.eq(year).all() or len(rows) != (test.eligible & (test.used < 7)).sum():
            raise ValueError("Unmatched test decisions")
        ix = rows.appearance.to_numpy(int)-1, rows.used.to_numpy(int)
        for name, (timing, mix) in self.policies.items():
            adjusted = adjust(joint, timing[ix][:, None], mix[ix])
            self.events.append(evaluate(rows, adjusted, name, year))
        self.out.write("decision_scores", self.events)

    def rule_options(self, name):
        opts = super().rule_options("FourthOpen")
        timing, share = self.policies[name]
        opts["inning_policy"] = (*opts["inning_policy"][:2], timing[..., None], share[:, :, None])
        return opts

    def record_slots(self, year, name, slots):
        super().record_slots(year, name, slots[..., :355])
        slots = slots[~np.isin(self.order[year], [76284, 76412])]
        values = slots[..., 355:].sum((0,1)).reshape(4,150,8,4)
        np.testing.assert_allclose(values.sum((1,2,3)), slots[..., 57:61].sum((0,1,2)))
        np.testing.assert_allclose(values[..., 1:].sum((0,1,2)), slots[:, :, 9:, 133].sum((0,1)))
        self.exposures.append(exposure(values, year, name))
        self.out.write("availability", pd.concat(self.exposures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicate", action="store_true")
    if parser.parse_args().replicate:
        for index in SEEDS:
            replicate(JokerRemaining, MODELS[1:], "JokerRemaining", index)
    else:
        replicate(JokerRemaining, MODELS, "JokerRemaining", 0)
