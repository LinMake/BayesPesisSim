"""Separate the opening side, fourth-inning censoring and rotation."""
from argparse import ArgumentParser
from bayespesissim.config import matches
import numpy as np
from .event_study import run
from .joker_decisions import Decisions
from .second import synchronized


MODELS = ["Player", "Order", "Fourth", "Rotation", "Clean", "Playoff"]


class Audit(Decisions):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        out.config["research"].update(
            reference=methods[0],
            change="Regulation stopping rules",
            exclude_rotation=methods[0] in MODELS[4:],
        )
        return result

    def selector(self, name):
        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.build(year)
            choices = self.tables["Player"].cumsum(-1).reshape(-1, 2, 192, 9, 3)
            playoffs = None
            if name == "Playoff":
                playoffs = matches().loc[self.order[year], "phase"].eq(2).to_numpy(bool)
            scores, slots = synchronized(
                n,
                seed,
                *args,
                target=4,
                choices=choices,
                audit=2,
                rule=MODELS.index(name),
                playoffs=playoffs,
            )
            np.testing.assert_allclose(slots[:, :, :, 33:57].sum((2, 3)), scores[:, 1:3])
            np.savez(self.out.folder / f"{year}_{name}.npz", ids=self.order[year], counts=slots)
            return scores, np.ascontiguousarray(slots[:, :, :, :3])

        return simulate


if __name__ == "__main__":
    parser = ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--clean", action="store_true")
    group.add_argument("--playoff", action="store_true")
    args = parser.parse_args()
    prefix = "Playoff" if args.playoff else "Clean" if args.clean else "Stopping"
    clean = prefix != "Stopping"
    d = Audit(prefix + "Audit")
    run(
        [prefix] if clean else MODELS[:4],
        10000,
        42,
        prefix + "Sim",
        d.rates,
        2005,
        target_base=3,
        policy=d.selector,
        exclude_rotation=clean,
    )
    d.out.finish("Regulation paths instrumented. Compare against JokerDecisions before reporting.")
