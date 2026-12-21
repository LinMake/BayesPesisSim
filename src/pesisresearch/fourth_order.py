"""Isolate fourth-inning stopping on TrackRun2 and then change the regular opener."""
import argparse
import numpy as np
from bayespesissim.config import matches
from .reach_rotation import ReachOrder
from .runner_seeds import replicate, SEEDS

MODELS = ["TrackRun2", "Balanced", "Omit", "Chase", "Fourth", "FourthOpen"]


def no_points(phase, year):
    """The eight phase-3 games in 2024 are relegation/qualification series."""
    if not phase.isin([1, 2, 3] if year == 2024 else [1, 2]).all():
        raise ValueError("Check phase coverage")
    return phase.isin([2, 3]).to_numpy(bool)


def options(name, playoff):
    """Keep the original rotation clock and joker policy in every arm."""
    stage = MODELS.index(name)
    return dict(rule=0 if stage == 0 else (1 if stage < 3 else 2),
                skip_decided=name == "Omit", playoffs=playoff if stage >= 4 else None)


class FourthOrder(ReachOrder):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        out.config["research"].update(change="Fourth-inning replies and opening order")
        return result

    def prepare(self, year):
        super().prepare(year)
        phase = matches().loc[self.order[year], "phase"]
        self.playoff = no_points(phase, year)

    def rule_options(self, name):
        return options(name, self.playoff)

    def matchup_table(self, name):
        return super().matchup_table("OpenOrder" if name == "FourthOpen" else "TrackRun2")

    def record_slots(self, year, name, slots):
        super().record_slots(year, name, slots)
        # Preserve the per-fixture alignment for the structural report. The shared
        # ReachOrder counters already record opener offsets and empty-base starts.
        np.savez(self.out.folder / f"{year}_{name}.npz", ids=self.order[year],
                 counts=slots[..., :116])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicate", action="store_true")
    if parser.parse_args().replicate:
        for index in SEEDS:
            replicate(FourthOrder, MODELS[-2:], "FourthOrder", index)
    else:
        replicate(FourthOrder, MODELS, "FourthOrder", 0)
