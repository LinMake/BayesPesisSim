"""Vary only the added first-base signal, keeping Player intact."""
import numpy as np
from scipy.special import expit, logit
from .hitter import Hitters, posterior, run

MODELS = ["Player", "R10", "R25", "R50", "R75", "Reach", "Half1", "Half2", "Half4"]


def discounted(train, players, bg, year, half):
    # Hold the state/slot baseline fixed. Discount only individual evidence.
    w = np.exp2((train.year.to_numpy() - year + 1) / half)
    ix = players.get_indexer(train.batter)
    if (ix < 0).any() or (train.year >= year).any():
        raise ValueError("Invalid training history")
    n = np.zeros((len(players), 288))
    np.add.at(n, (ix, train.context), w)
    hits = np.bincount(ix, weights=w * train.reach.to_numpy(), minlength=len(players))
    p, scale = posterior(n, hits, bg[:, 0])
    return np.vstack([p, bg[:, 0]]), scale


class Decay(Hitters):
    def selector(self, name):
        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.prepare(year)
            original = self.rates_by_player
            self.rates_by_player = original.copy()
            try:
                if name.startswith("Half"):
                    a = self.data
                    p, scale = discounted(
                        a[a.valid & a.usable & (a.year < year)],
                        self.players,
                        self.bg,
                        year,
                        int(name[-1]),
                    )
                    self.rates_by_player[:, :, 0] = p
                    self.hyper.append(dict(year=year, trait=name, scale=scale))
                elif name.startswith("R") and name != "Reach":
                    b = logit(self.bg[:, 0])
                    self.rates_by_player[:, :, 0] = expit(
                        b + int(name[1:]) / 100 * (logit(original[:, :, 0]) - b)
                    )
                return super(Decay, self).selector("Player" if name == "Player" else "Reach")(
                    n, seed, *args
                )
            finally:
                self.rates_by_player = original

        return simulate


if __name__ == "__main__":
    d = Decay("DecayAudit")
    run(MODELS, 10000, 42, "DecaySim", d.rates, 2005, target_base=3, policy=d.selector)
    d.out.write("hyper", d.hyper)
    d.out.finish("Reach logit weight and half-life in seasons.")
