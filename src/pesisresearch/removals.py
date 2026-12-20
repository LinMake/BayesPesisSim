"""Isolate multiple outs, wounded runners and the accumulation of outs."""
import numpy as np
import pandas as pd
from bayespesissim.config import REPLAY, matches
from .event_study import run
from .turns import Study, HALF, tables, adjust
from .rotation import BANDS
from .second import synchronized

MODELS = ["Pair", "Multi", "Runner", "Accum"]
# Extra columns after the existing return probabilities. Each block contains
# 24 starting states by 125 possible (runs, destination) draws.
ACCEPT, WOUND, BOTH, WIDTH = 317, 3317, 6317, 9317


def wounds(actions, actors, batter):
    labels = actions.split("|")
    people = str(actors).split(",")
    if len(labels) != len(people) or pd.isna(batter):
        return 0, 0, 1
    wounded = [who for what, who in zip(labels, people) if what == "haavoittui"]
    if any(not who.isdigit() for who in wounded):
        return 0, 0, 1
    current = sum(int(who) == batter for who in wounded)
    return len(wounded) - current, current, 0


def tag(out, a):
    keys = HALF + ["appearance"]
    files = []
    for f in sorted((REPLAY / "plays").glob("*.parquet")):
        if f.name[:4] in set(map(str, range(2021, 2027))):
            files.append(
                pd.read_parquet(
                    out.source(f), columns=keys + ["actions", "actors", "batter", "outs_added"]
                )
            )
    p = pd.concat(files, ignore_index=True)
    p = p[p.game_id.isin(a.game_id) & (p.period < 2)]
    w = p[p.actions.str.contains("haavoittui", na=False)].copy()
    cols = ["runner", "batter_wound", "ambiguous"]
    w[cols] = [wounds(x.actions, x.actors, x.batter) for x in w.itertuples()]
    z = a.join(w.groupby(keys)[cols].sum(), on=keys)
    z[cols] = z[cols].fillna(0).astype(int)
    z = z.join(p.groupby(keys).outs_added.max().rename("max_play"), on=keys)
    z["added"] = np.minimum(z.made, 3 - z.outs)
    z["multi"] = z.added >= 2
    z["wound"] = z.runner > 0
    return z


def mean_tilt(mass, added, target, n, strength=60):
    """Match the regularized mean increment, holding the outcome support fixed."""
    mean = mass @ added
    goal = (target + strength * mean) / (n + strength)
    if abs(goal - mean) < 1e-10 or np.ptp(added[mass > 0]) == 0:
        return 0.0
    lo, hi = -0.8, 0.8
    for _ in range(24):
        mid = (lo + hi) / 2
        w = mass * np.exp(mid * added)
        if w @ added < goal * w.sum():
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def fit_removals(a, year, single=False):
    base = tables(a, year)[0]["Pair"]
    names = ["SinglePlay"] if single else MODELS
    result = {name: np.pad(base, ((0, 0), (0, WIDTH - 317))) for name in names}
    for name in names:
        result[name][0, 4] = int(name != "Pair")
    train = a[(a.year < year) & a.usable & a.left.between(1, 12)]
    clean = train[~((train.end == "rotation_candidate") & (train.t == 24))]
    params = []
    items = np.arange(125)
    dest = items % 25
    for state in range(24):
        offset = 125 * state
        c = train[train.s == state]
        b = clean[clean.s == state]
        freq = np.bincount(b.runs * 25 + b.t, minlength=125)
        known = b[b.ambiguous == 0]
        code = known.runs * 25 + known.t
        support = np.bincount(code, minlength=125)
        # Integrate the unobserved wound flag rather than redrawing a
        # destination or treating an empty base as proof of a wound.
        wound = np.bincount(code, weights=known.wound.astype(float), minlength=125)
        q = np.divide(wound, support, out=np.zeros(125), where=support > 0)
        added = np.maximum(0, dest // 8 - state // 8)
        multi = added >= 2
        if single:
            codes = b.runs * 25 + b.t
            same = np.bincount(codes, weights=b.max_play.ge(2).astype(float), minlength=125)
            chance = np.divide(same, freq, out=np.zeros(125), where=freq > 0)
        for lo, hi in BANDS:
            d = c[c.left.between(lo, hi)]
            # Marginalize over parity using earlier appearances only.
            parity = (1 + (d.prior % 2).sum()) / (2 + len(d))
            cat = np.where(dest == 24, 2, (added > 0).astype(int))
            mass = np.zeros(125)
            for odd, share in enumerate([1 - parity, parity]):
                idx = 5 + 12 * state + 6 * odd + 2 * cat + (items // 25 + odd >= 2)
                w = freq * base[lo, idx]
                mass += share * w / w.sum()
            beta = adjust(mass @ multi, d.multi.sum(), len(d), 50)
            if single:
                # This contrast branches directly from Pair. Integrate over
                # earlier events consistent with the whole appearance.
                beta = adjust(mass @ chance, d.max_play.ge(2).sum(), len(d), 50)
                factor = 1 - chance + chance * np.exp(beta)
                p = result["SinglePlay"]
                for left in range(lo, hi + 1):
                    p[left, ACCEPT + offset : ACCEPT + offset + 125] = factor / factor.max()
                    p[left, WOUND + offset : WOUND + offset + 125] = q
                    p[left, BOTH + offset : BOTH + offset + 125] = q * (added > 0)
                    params.append(dict(year=year, state=state, left=left, n=len(d), single=beta))
                continue
            factor = np.exp(beta * multi)
            after = mass * factor
            after /= after.sum()
            linked = d[d.ambiguous == 0]
            gamma = adjust(after @ q, linked.wound.sum(), len(linked), 50)
            mixture = 1 - q + q * np.exp(gamma)
            q2 = q * np.exp(gamma) / mixture
            final = after * mixture
            final /= final.sum()
            for left in range(lo, hi + 1):
                cell = d[d.left == left]
                delta = (
                    mean_tilt(final, added, cell.added.sum(), len(cell)) if 2 <= left <= 6 else 0.0
                )
                params.append(
                    dict(
                        year=year,
                        state=state,
                        left=left,
                        n=len(cell),
                        multiple=beta,
                        runner=gamma,
                        accum=delta,
                    )
                )
                for name, p in result.items():
                    r = q2 if name in ("Runner", "Accum") else q
                    f = factor if name == "Multi" else factor * mixture
                    if name == "Accum":
                        f = f * np.exp(delta * added)
                    p[left, ACCEPT + offset : ACCEPT + offset + 125] = f / f.max()
                    p[left, WOUND + offset : WOUND + offset + 125] = r
                    p[left, BOTH + offset : BOTH + offset + 125] = r * (added > 0)
    return result, params


class Removals(Study):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        self.rows = tag(self.out, self.rows)
        out.config["research"]["change"] = "Multiple outs, wounded runners and mid-rotation outs"
        return result

    def selector(self, name):
        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.build(year)
                self.p, params = fit_removals(self.rows, year, name == "SinglePlay")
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
            if slots[:, :, :, 123].sum() <= 0:
                raise ValueError("Missing returns")
            np.savez(self.out.folder / f"{year}_{name}.npz", ids=self.order[year], counts=slots)
            return scores, np.ascontiguousarray(slots[:, :, :, :3])

        return simulate


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--single", action="store_true")
    single = parser.parse_args().single
    prefix = "SinglePlay" if single else "Removal"
    d = Removals(prefix + "Audit")
    run(
        ["SinglePlay"] if single else MODELS,
        10000,
        42,
        prefix + "Sim",
        d.rates,
        2005,
        target_base=3,
        policy=d.selector,
        exclude_rotation=True,
    )
    d.out.write("params", d.params)
    d.out.finish("Regulation removals and out accumulation.")
