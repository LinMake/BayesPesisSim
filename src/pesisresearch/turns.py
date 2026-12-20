"""Separate third outs, returning regulars, and run-pair opportunities."""
import numpy as np
import pandas as pd
from scipy.special import logit
from bayespesissim.config import REPLAY, matches
from .event_study import run
from .rotation import Rotation, fit, weights, BANDS
from .second import synchronized

MODELS = ["Depth", "ThirdOut", "Return", "Pair"]
HALF = ["game_id", "period", "inning", "turn"]


def annotate(out, a):
    """Match original scoring and out events to the reconstructed appearances."""
    keys = HALF + ["appearance"]
    files = []
    for f in sorted((REPLAY / "plays").glob("*.parquet")):
        if f.name[:4] in set(map(str, range(2021, 2027))):
            files.append(
                pd.read_parquet(
                    out.source(f),
                    columns=keys
                    + [
                        "sequence",
                        "half_before",
                        "half_after",
                        "runs_added",
                        "outs_after",
                        "outs_added",
                        "hit_no",
                        "actors",
                        "batter",
                    ],
                )
            )
    p = pd.concat(files, ignore_index=True)
    p = p[p.game_id.isin(a.game_id) & (p.period < 2)].sort_values(["game_id", "sequence"])
    p["cross"] = p.half_after // 2 - p.half_before // 2
    agg = p.groupby(keys).agg(
        raw_runs=("runs_added", "sum"), pairs=("cross", "sum"), raw_outs=("outs_added", "sum")
    )
    last = p[(p.outs_added > 0) & (p.outs_after >= 3)].drop_duplicates(keys, keep="last").copy()
    last["other"] = [
        pd.notna(b) and pd.notna(s) and bool(str(s)) and str(int(b)) not in str(s).split(",")
        for b, s in zip(last.batter, last.actors)
    ]
    a = a.join(agg, on=keys).join(last.set_index(keys)[["hit_no", "other"]], on=keys)
    a["prior"] = a.groupby(HALF).runs.cumsum() - a.runs
    a["pair"] = (a.prior + a.runs) // 2 - a.prior // 2
    a["third"] = a.outs + a.made >= 3
    a["risk"] = a.made > 0
    a["outcome3"] = a.risk.astype(int) + a.third.astype(int)
    # A same-slot return is observable even when pitch metadata is incomplete.
    nxt = a[a.slot <= 9].drop_duplicates(HALF)[HALF + ["slot", "batter"]].copy()
    nxt["inning"] -= 1
    a = a.join(nxt.set_index(HALF).add_prefix("next_"), on=HALF)
    a["eligible"] = a.third & (a.slot <= 9) & a.next_slot.notna()
    a["returned"] = a.eligible & (a.slot == a.next_slot) & (a.batter == a.next_batter)
    # Descriptive flag only. Use actual same-batter returns for estimation.
    a["interrupted"] = a.other.eq(True) & a.hit_no.isin([1, 2])
    return a


def adjust(prob, hits, n, strength):
    """Regularize a local log odds correction toward the proposal."""
    p = np.clip(prob, 1e-6, 1 - 1e-6)
    return np.clip(logit((hits + strength * p) / (n + strength)) - logit(p), -1.6, 1.6)


def initialize(offsets):
    """Activate each intervention explicitly, preserving the Depth control."""
    old = weights("Depth", offsets)
    tables = {m: np.pad(old, ((0, 0), (0, 312))) for m in MODELS}
    for name in MODELS[1:]:
        tables[name][0, 2] = 1
    for name in MODELS[2:]:
        tables[name][0, 3] = 1
    return tables


def tables(a, year):
    tables = initialize(fit(a, year))
    old = tables["Depth"]
    train = a[(a.year < year) & a.usable & a.left.between(1, 12)]
    clean = train[~((train.end == "rotation_candidate") & (train.t == 24))]
    eligible = train[train.eligible]
    pooled = eligible.groupby("slot").returned.mean()
    pars = []
    for state in range(24):
        b = clean[clean.s == state]
        c = train[train.s == state]
        for slot in range(1, 10):
            d = c[c.eligible & (c.slot == slot)]
            q = (d.returned.sum() + 30 * pooled.loc[slot]) / (len(d) + 30)
            for name in MODELS[2:]:
                tables[name][slot, 293 + state] = q
        for lo, hi in BANDS:
            d = c[c.left.between(lo, hi)]
            proposal = old[lo, 2 * b.outcome3.clip(upper=1).to_numpy()]
            terminal = (proposal * b.t.eq(24)).sum() / proposal.sum()
            third = adjust(terminal, d.third.sum(), len(d), 35)
            for parity in [0, 1]:
                part = d[d.prior % 2 == parity]
                w = proposal * np.exp(third * b.t.eq(24).to_numpy())
                prob = np.average(b.runs + parity >= 2, weights=w)
                pair = adjust(prob, (part.pair > 0).sum(), len(part), 50)
                pars.append(
                    dict(
                        year=year,
                        state=state,
                        lo=lo,
                        hi=hi,
                        parity=parity,
                        n=len(part),
                        third=third,
                        pair=pair,
                    )
                )
                start = 5 + 12 * state + 6 * parity
                for name in MODELS[1:]:
                    scores = np.repeat([old[lo, 0], old[lo, 2], old[lo, 2] * np.exp(third)], 2)
                    if name == "Pair":
                        scores[1::2] *= np.exp(pair)
                    tables[name][lo : hi + 1, start : start + 6] = scores / scores.max()
    return tables, pars


class Study(Rotation):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        self.rows = annotate(self.out, self.rows)
        out.config["research"]["change"] = "Third outs, same-batter returns and two-run extensions"
        return result

    def selector(self, name):
        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.build(year)
                self.p, params = tables(self.rows, year)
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
            np.testing.assert_allclose(slots[:, :, :, 116].sum(2), slots[:, :, :, 9:33].sum((2, 3)))
            if (slots[:, :, :, 123].sum() > 0) != (name in MODELS[2:]):
                raise ValueError(f"Incorrect return activation for {year} {name}")
            np.savez(self.out.folder / f"{year}_{name}.npz", ids=self.order[year], counts=slots)
            return scores, np.ascontiguousarray(slots[:, :, :, :3])

        return simulate


if __name__ == "__main__":
    d = Study("TurnAudit")
    run(
        MODELS,
        10000,
        42,
        "TurnSim",
        d.rates,
        2005,
        target_base=3,
        policy=d.selector,
        exclude_rotation=True,
    )
    d.out.write("params", d.params)
    d.out.finish("Regulation thirds, returns and run pairs.")
