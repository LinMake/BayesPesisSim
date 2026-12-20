"""Isolate the fitted batter component while retaining all contextual terms."""
from argparse import ArgumentParser
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from bayespesissim.bayesian import posterior
from bayespesissim.config import MODEL, settings, matches
from .event_study import run
from .hitter import Hitters, factors
from .second import synchronized
from .removals import tag, fit_removals
from .turns import annotate
from .rotation import replay

WEIGHTS = {
    "Player": 1.0,
    "Reach": 1.0,
    "Replace": 0.0,
    "Keep25": 0.25,
    "Keep50": 0.5,
    "Keep75": 0.75,
    "NoBatter": 0.0,
}
RUNNER = ["Runner", "RunnerReach"]


def decompose():
    cfg = settings("model")
    a, z = posterior.panel()
    full, component = [], []
    with threadpool_limits(1):
        estimates = posterior.fit(
            a,
            z,
            cfg["precision"],
            cfg["half_life_days"],
            cfg["update_days"],
            players_out=full,
            batter_out=component,
        )

    def frame(rows):
        return pd.DataFrame(rows, columns=["game_id", "side", *map(str, range(1, 13))]).set_index(
            ["game_id", "side"], verify_integrity=True
        )

    ref = pd.read_csv(MODEL / "players.csv").set_index(["game_id", "side"])
    joint = pd.read_csv(MODEL / "joint_season.csv").set_index("game_id")
    np.testing.assert_allclose(estimates.loc[joint.index], joint, atol=1e-10, rtol=0)
    np.testing.assert_allclose(frame(full).loc[ref.index], ref, atol=1e-10, rtol=0)
    return frame(component) * cfg["effect_scale"]


def blend(theta, batter, weight):
    if not 0 <= weight <= 1 or batter.shape != theta[:, :, :12].shape:
        raise ValueError("Invalid batter adjustment")
    result = theta.copy()
    result[:, :, :12] -= (1 - weight) * batter
    return result


class Experiment(Hitters):
    def rates(self, out, methods, history, q):
        r = super().rates(out, methods, history, q)
        out.config["research"].update(
            reference=methods[0], change="Reach and original batter contribution"
        )
        if methods == RUNNER:
            # Decisions.build uses self.raw for the original joker prior,
            # including extra innings. Keep regulation-only data separate.
            self.regulation = tag(self.out, annotate(self.out, replay(self.data)))
        else:
            self.effects = decompose()
        return r

    def selector(self, name):
        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.prepare(year)
                self.reach = factors(
                    self.ids, self.players, self.rates_by_player, self.bg, self.mix, 1
                )
                if name in RUNNER:
                    self.pressure = fit_removals(self.regulation, year)[0]["Runner"]
                else:
                    self.bat = np.stack(
                        [self.effects.xs(i, level=1).loc[self.order[year]].values for i in (1, 0)],
                        axis=1,
                    )
            opt = {}
            if name in RUNNER:
                opt.update(
                    rule=5,
                    pressure=self.pressure,
                    playoffs=matches().loc[self.order[year], "phase"].eq(2).to_numpy(bool),
                )
            else:
                opt["regulation_theta"] = blend(args[3], self.bat, WEIGHTS[name])
            if name not in ("Player", "NoBatter", "Runner"):
                opt["skills"] = self.reach
            choices = self.tables["Player"].cumsum(-1).reshape(-1, 2, 192, 9, 3)
            scores, slots = synchronized(n, seed, *args, target=4, choices=choices, audit=2, **opt)
            np.testing.assert_allclose(slots[:, :, :, 33:57].sum((2, 3)), scores[:, 1:3])
            np.savez(self.out.folder / f"{year}_{name}.npz", ids=self.order[year], counts=slots)
            return scores, np.ascontiguousarray(slots[:, :, :, :3])

        return simulate


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--runner", action="store_true")
    runner = parser.parse_args().runner
    prefix = "MatchedRunnerReach" if runner else "ReachWeight"
    d = Experiment(prefix + "Audit")
    run(
        RUNNER if runner else list(WEIGHTS),
        10000,
        42,
        prefix + "Sim",
        d.rates,
        2005,
        target_base=3,
        policy=d.selector,
        exclude_rotation=runner,
    )
    d.out.finish("Chronological Reach contrasts.")
