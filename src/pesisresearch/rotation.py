"""Estimate rotation pressure on earlier summers and test sequential contrasts."""
from argparse import ArgumentParser
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from bayespesissim.config import MODEL, matches
from .event_study import run
from .joker_decisions import Decisions
from .second import synchronized

MODELS = ["Playoff", "Last", "Depth", "Scoring"]
BANDS = [(1, 1), (2, 3), (4, 6), (7, 9), (10, 12)]
FLAGS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)


def replay(a):
    """Reconstruct the allowance before the observed outcome. Unknown opening
    skips in later innings are conservatively counted as zero."""
    rows = []
    prev = None
    for x in a.itertuples():
        key = x.game_id, x.period, x.inning, x.turn
        if key != prev:
            cursor = 0 if key[2] == 0 else None
            rem = 9
            used = 0
            runs = 0
            prev = key
        i = int(x.slot) - 1
        skip = 0
        if i < 9:
            skip = 0 if cursor is None else (i - cursor) % 9
            cursor = (i + 1) % 9
            rem -= skip
        left = rem + 3 - used.bit_count()
        if i < 9:
            rem -= 1
        else:
            used |= 1 << (i - 9)
        if (runs + x.runs) // 2 > runs // 2:
            rem = 9
        runs += x.runs
        rows.append((x.Index, left, skip, rem == 0 and used == 7, rem < 0))
    return a.join(
        pd.DataFrame(rows, columns=["index", "left", "skip", "stop", "past"]).set_index("index")
    )


def fit(a, year):
    """Match pooled earlier risk by state and slot. Learn log odds offsets
    for actual outs and scoring. Censored endings count only their real outs."""
    train = a[(a.year < year) & a.left.between(1, 12) & a.usable].copy()
    train["cat"] = 2 * train.made.gt(0).astype(int) + train.runs.gt(0).astype(int)
    clean = train[~((train.end == "rotation_candidate") & (train.t == 24))]
    pooled = pd.crosstab([clean.s, clean.slot], clean.cat).reindex(columns=range(4), fill_value=0)
    pooled = (pooled + 0.5).div(pooled.sum(axis=1) + 2, axis=0)
    offsets = []
    for lo, hi in BANDS:
        part = train[train.left.between(lo, hi)]
        counts = part.groupby(["s", "slot"]).size()
        base = pooled.reindex(counts.index).to_numpy()
        if not np.isfinite(base).all():
            raise ValueError("No matching state/slot")
        target = FLAGS[part.cat].sum(axis=0)

        def loss(x):
            z = base @ np.exp(FLAGS[:, : len(x)] @ x)
            return counts.to_numpy() @ np.log(z) - target[: len(x)] @ x + 2 * x @ x

        single = minimize(loss, [0.0], bounds=[(-2.5, 2.5)], tol=1e-6)
        joint = minimize(loss, [0.0, 0.0], bounds=[(-2.5, 2.5)] * 2, tol=1e-6)
        if not single.success or not joint.success:
            raise ValueError("Offset fit failed")
        offsets.append(
            dict(
                year=year,
                lo=lo,
                hi=hi,
                n=len(part),
                out=single.x[0],
                joint_out=joint.x[0],
                joint_score=joint.x[1],
            )
        )
    return offsets


def weights(name, offsets):
    """Four acceptance probabilities plus a flag to preserve control RNG."""
    p = np.zeros((13, 5))
    # Row zero cannot be a legal remaining-batter count. Reserve it for
    # the isolated half-opening skip sensitivity switch.
    if name == "Opening":
        p[0, 0] = 1
        name = "Scoring"
    if name == "Anchor":
        p[0, 1] = 1
        name = "Scoring"
    for row in offsets:
        if name == "Playoff" or (name == "Last" and row["lo"] != 1):
            continue
        x = [row["joint_out"], row["joint_score"]] if name == "Scoring" else [row["out"], 0]
        logw = FLAGS @ x
        p[row["lo"] : row["hi"] + 1, :4] = np.exp(logw - logw.max())
        p[row["lo"] : row["hi"] + 1, 4] = 1
    return p


class Rotation(Decisions):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        out.config["research"].update(
            reference=methods[0], change="Rotation-dependent transitions", exclude_rotation=True
        )
        a = pd.read_parquet(self.out.source(MODEL / "states.parquet"))
        self.rows = replay(a[(a.period < 2) & ~a.game_id.isin([76284, 76412])])
        self.params = []
        return result

    def selector(self, name):
        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.build(year)
                self.offsets = fit(self.rows, year)
                self.params.extend(self.offsets)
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
                pressure=weights(name, self.offsets),
            )
            np.testing.assert_allclose(slots[:, :, :, 33:57].sum((2, 3)), scores[:, 1:3])
            np.testing.assert_allclose(slots[:, :, :, 116].sum(2), slots[:, :, :, 9:33].sum((2, 3)))
            np.savez(self.out.folder / f"{year}_{name}.npz", ids=self.order[year], counts=slots)
            return scores, np.ascontiguousarray(slots[:, :, :, :3])

        return simulate


if __name__ == "__main__":
    parser = ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--opening", action="store_true")
    group.add_argument("--anchor", action="store_true")
    args = parser.parse_args()
    prefix = "Opening" if args.opening else "Anchor" if args.anchor else "Rotation"
    d = Rotation(prefix + "Audit")
    run(
        [prefix] if prefix != "Rotation" else MODELS,
        10000,
        42,
        prefix + "Sim",
        d.rates,
        2005,
        target_base=3,
        policy=d.selector,
        exclude_rotation=True,
    )
    d.out.write("offsets", d.params)
    d.out.finish("Rotation pressure by available batter count.")
