"""Isolate first-out hazard, wounded batters and early tactical skips."""
import numpy as np
from bayespesissim.config import matches
from .event_study import run
from .removals import Removals, fit_removals, WIDTH
from .turns import HALF, adjust
from .second import synchronized

MODELS = ["Runner", "FirstOut", "Batter", "Skip"]
ACCEPT = WIDTH
WOUND = ACCEPT + 3000
SKIP = WOUND + 3000
SIZE = SKIP + 243


def positions(a):
    d = a[a.slot <= 9].copy()
    d["order"] = d.groupby(HALF, sort=False).cumcount()
    d["cursor"] = (d.slot.astype(int) - 1 - d.skip) % 9
    d["known"] = (d["mask"] == 0) & ((d.order > 0) | (d.inning == 0))
    return d


def skip_table(d):
    """Shrink the rank-specific decisions toward the known-cursor policy."""
    n = np.zeros((4, 3, 9, 9))
    b = d[d.known]
    np.add.at(n, (b.order.clip(upper=3), b.outs, b.cursor, b.skip), 1)
    prior = n.sum(0)
    prior[:, :, 0] += 20
    prior /= prior.sum(-1, keepdims=True)
    sm = n[:3] + 25 * prior
    return (sm / sm.sum(-1, keepdims=True)).cumsum(-1).reshape(3, -1)


def calibrate(d, base, year):
    """Apply one adjustment at a time to the same Runner draws."""
    tables = {m: np.pad(base, ((0, 0), (0, SIZE - WIDTH))) for m in MODELS}
    params = []
    d = d[d.year < year]
    tables["Skip"][0, 6] = 1
    tables["Skip"][:3, SKIP:] = skip_table(d)
    d = d[d.usable & d.left.between(1, 12)]
    clean = d[~((d.end == "rotation_candidate") & (d.t == 24))]
    items = np.arange(125)
    for state in range(24):
        b = clean[clean.s == state]
        c = d[(d.s == state) & (d.ambiguous == 0)]
        idx = b.runs * 25 + b.t
        known = b.ambiguous == 0
        support = np.bincount(idx[known], minlength=125)
        wounded = np.bincount(
            idx[known], weights=b.batter_wound[known].gt(0).astype(float), minlength=125
        )
        q = np.divide(wounded, support, out=np.zeros(125), where=support > 0)
        # Approximate the regular-hitter proposal with earlier transitions,
        # matching the actual remaining capacity and run parity distribution.
        freq = np.bincount(idx, minlength=125)
        dest = items % 25
        out = dest // 8 > state // 8
        cat = np.where(dest == 24, 2, out.astype(int))
        for rank in range(3):
            part = c[c.order == rank]
            mass = np.zeros(125)
            for (left, odd), count in part.groupby(["left", part.prior % 2]).size().items():
                cols = 5 + 12 * state + 6 * odd + 2 * cat + (items // 25 + odd >= 2)
                w = freq * base[left, cols] * base[left, 317 + 125 * state + items]
                mass += count * w / w.sum()
            beta = gamma = 0.0
            if len(part):
                mass /= mass.sum()
                if state < 8:
                    beta = adjust(mass @ out, part.risk.sum(), len(part), 75)
                tilted = mass * np.exp(beta * out)
                gamma = adjust(
                    tilted @ q / tilted.sum(), part.batter_wound.gt(0).sum(), len(part), 75
                )
            params.append(
                dict(year=year, state=state, rank=rank + 1, n=len(part), first=beta, batter=gamma)
            )
            for name, p in tables.items():
                odds = np.exp(gamma) if name in ("Batter", "Skip") else 1.0
                mix = 1 - q + q * odds
                f = mix * np.exp(beta * out) if name != "Runner" else np.ones(125)
                p[rank, ACCEPT + 125 * state + items] = f / f.max()
                p[rank, WOUND + 125 * state + items] = q * odds / mix
    return tables, params


class Early(Removals):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        self.regular = positions(self.rows)
        out.config["research"]["change"] = "First three regular batters, wounds and skips"
        return result

    def selector(self, name):
        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.build(year)
                prior = fit_removals(self.rows, year)[0]["Runner"]
                self.p, params = calibrate(self.regular, prior, year)
                self.params.extend(params)
            choices = self.tables["Player"].cumsum(-1).reshape(-1, 2, 192, 9, 3)
            playoffs = matches().loc[self.order[year], "phase"].eq(2).to_numpy(bool)
            scores, slots = synchronized(
                n,
                seed,
                *args,
                target=4,
                choices=choices,
                audit=2,
                rule=5,
                playoffs=playoffs,
                pressure=self.p[name],
            )
            np.testing.assert_allclose(slots[:, :, :, 33:57].sum((2, 3)), scores[:, 1:3])
            np.testing.assert_allclose(slots[:, :, :, 116], slots[:, :, :, 129:132].sum(3))
            if slots[:, :, :, 123].sum() <= 0 or slots[:, :, :, 132].sum() <= 0:
                raise ValueError("Missing returns or early counters")
            np.savez(self.out.folder / f"{year}_{name}.npz", ids=self.order[year], counts=slots)
            return scores, np.ascontiguousarray(slots[:, :, :, :3])

        return simulate


if __name__ == "__main__":
    d = Early("EarlyAudit")
    run(
        MODELS,
        10000,
        42,
        "EarlySim",
        d.rates,
        2005,
        target_base=3,
        policy=d.selector,
        exclude_rotation=True,
    )
    d.out.write("params", d.params)
    d.out.finish("First three regular batters.")
