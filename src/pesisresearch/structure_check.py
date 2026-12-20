"""Regulation-only counters on paired HB3 and Player simulation paths."""
import numpy as np
from .event_study import run
from .joker_decisions import Decisions
from .second import synchronized


class Audit(Decisions):
    def selector(self, name):
        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.build(year)
            choices = (
                None if name == "HB3" else self.tables[name].cumsum(-1).reshape(-1, 2, 192, 9, 3)
            )
            scores, slots = synchronized(n, seed, *args, target=4, choices=choices, audit=2)
            np.testing.assert_allclose(slots[:, :, :, 33:57].sum((2, 3)), scores[:, 1:3])
            np.savez(self.out.folder / f"{year}_{name}.npz", ids=self.order[year], counts=slots)
            return scores, np.ascontiguousarray(slots[:, :, :, :3])

        return simulate


if __name__ == "__main__":
    d = Audit("StructureAudit")
    run(
        ["HB3", "Player"], 1000, 42, "StructureSim", d.rates, 2005, target_base=3, policy=d.selector
    )
    d.out.finish(
        "Regulation paths instrumented. Compare against TimingSimulation before reporting."
    )
