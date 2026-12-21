"""Isolated runners. Estimate identity effects before each season starts."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from bayespesissim.config import REPLAY
from .hitter import Hitters, HALF, factors, posterior, run, synchronized

MODELS = ["Reach", "Run1", "Run2", "Run3", "Arm2", "Arm3", "BatRun", "BatArm", "RunArm"]
PAIRS = [(0, 1), (0, 2), (1, 2)]


def examples(data, out):
    keys = HALF + ["appearance"]
    cols = ["first_before", "second_before", "third_before"]
    plays = pd.concat(
        [
            pd.read_parquet(out.source(f), columns=keys + cols + ["sequence"])
            for f in sorted((REPLAY / "plays").glob("*.parquet"))
            if f.name[:4] in set(map(str, range(2021, 2027)))
        ]
    )
    starts = plays.sort_values("sequence").drop_duplicates(keys).set_index(keys)
    a = data[data.usable & data.valid & data["mask"].isin([1, 2, 4])].join(
        starts[cols], on=keys, validate="1:1"
    )
    a["runner"] = np.select(
        [a["mask"] == 1, a["mask"] == 2], [a.first_before, a.second_before], a.third_before
    )
    a["advanced"] = ((a.runs > 0) | ((a.t < 24) & (a.t % 8 > a["mask"]))).astype(int)
    a["ctx"] = a.outs.astype(int) * 12 + a.slot.astype(int) - 1
    return a.dropna(subset=["runner", "pitcher", "batter"])


def fit(train):
    """Separate marginal random effects with the same outs/slot background."""
    x = train.ctx.to_numpy()
    y = train.advanced.to_numpy()
    p = (np.bincount(x, weights=y, minlength=36) + 2 * y.mean()) / (
        np.bincount(x, minlength=36) + 2
    )
    effects = []
    scales = []
    for field in ["batter", "runner", "pitcher"]:
        ids, ix = np.unique(train[field], return_inverse=True)
        n = np.zeros((len(ids), 36))
        np.add.at(n, (ix, x), 1)
        prob, sd = posterior(n, np.bincount(ix, weights=y), p)
        effects.append(pd.Series((logit(prob) - logit(p)).mean(1), index=ids))
        scales.append(sd)
    return effects, scales


def interactions(a, year):
    """Estimate each product separately on out-of-season ability forecasts."""
    rows = []
    for y in range(2022, year):
        eff, _ = fit(a[a.year < y])
        test = a[a.year == y]
        rows.append(
            np.column_stack(
                [test.ctx, test.advanced]
                + [test[c].map(e).fillna(0) for c, e in zip(["batter", "runner", "pitcher"], eff)]
            )
        )
    z = np.vstack(rows)
    main = np.column_stack([np.eye(36)[z[:, 0].astype(int)], z[:, 2:]])
    weights = []
    for i, j in PAIRS:
        x = np.column_stack([main, z[:, 2 + i] * z[:, 2 + j]])

        def loss(w):
            eta = x @ w
            return (np.logaddexp(0, eta) - z[:, 1] * eta).sum() + 0.5 * w @ w, x.T @ (
                expit(eta) - z[:, 1]
            ) + w

        res = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
        if not res.success:
            raise ValueError(res.message)
        weights.append(res.x[-1])
    return weights


class Matchups(Hitters):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        self.sample = examples(self.data, self.out)
        self.arms = q.drop_duplicates(["game_id", "home"]).set_index(["game_id", "home"]).pitcher
        self.summary = []
        self.coverage = []
        out.config["research"].update(
            reference="Reach", change="Isolated runner, arm and pair effects"
        )
        return result

    def prepare(self, year):
        super().prepare(year)
        arms = self.arms.unstack().reindex(index=self.order[year], columns=[True, False]).to_numpy()
        if arms.shape != self.ids.shape[:2] or pd.isna(arms).any():
            raise ValueError("Check arms")
        self.parts = []
        for mask in [1, 2, 4]:
            a = self.sample[(self.sample.year < year) & (self.sample["mask"] == mask)]
            eff, sd = fit(a)
            coef = interactions(a, year)
            self.summary.append(
                dict(
                    year=year,
                    mask=mask,
                    n=len(a),
                    bat_sd=sd[0],
                    run_sd=sd[1],
                    arm_sd=sd[2],
                    BR=coef[0],
                    BP=coef[1],
                    RP=coef[2],
                )
            )
            bat, runner, arm = [
                e.reindex(v.ravel()).fillna(0).to_numpy().reshape(v.shape)
                for e, v in zip(eff, [self.ids, self.ids, arms])
            ]
            self.parts.append(
                (
                    bat[..., None],
                    np.pad(runner, ((0, 0), (0, 0), (0, 1)))[:, :, None, :],
                    arm[:, :, None, None],
                    coef,
                )
            )

    def tilt(self, name):
        """Log-odds shifts by side, base, batting slot and runner slot (12 unknown)."""
        table = np.zeros((*self.ids.shape[:2], 3, 12, 13))
        stage = MODELS.index(name)
        for b, (bat, runner, arm, coef) in enumerate(self.parts):
            t = table[:, :, b]
            if stage >= b + 1:
                t += runner
            if b > 0 and stage >= 3 + b:
                t += arm
            if stage >= 6:
                i, j = PAIRS[stage - 6]
                values = [bat, runner, arm]
                t += coef[stage - 6] * values[i] * values[j]
        if not np.isfinite(table).all():
            raise ValueError("Invalid tilt")
        return table

    def selector(self, name):
        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.prepare(year)
            skills = factors(self.ids, self.players, self.rates_by_player, self.bg, self.mix, 1)
            table = self.tilt(name)
            choices = self.tables["Player"].cumsum(-1).reshape(-1, 2, 192, 9, 3)
            scores, slots = synchronized(
                n, seed, *args, target=4, choices=choices, audit=2, skills=skills, matchups=table
            )
            np.testing.assert_allclose(slots[:, :, :, 33:57].sum((2, 3)), scores[:, 1:3])
            counts = slots[:, :, :, 116:].sum((0, 1, 2)).reshape(3, 2)
            for b, (total, known) in enumerate(counts):
                self.coverage.append(
                    dict(year=year, model=name, base=b + 1, total=total, known=known)
                )
            return scores, np.ascontiguousarray(slots[:, :, :, :3])

        return simulate


if __name__ == "__main__":
    d = Matchups("MatchupAudit")
    run(MODELS, 10000, 42, "MatchupSim", d.rates, 2005, target_base=3, policy=d.selector)
    d.out.write("effects", d.summary)
    d.out.write("coverage", d.coverage)
    d.out.finish("Chronological isolated-base studies.")
