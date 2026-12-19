"""Run after 12 and 13. Keep development choices separate from match results."""
from bayespesissim.config import ROOT, OUTPUT
import sys

sys.path.insert(0, str(ROOT / "src"))
from pesisresearch import development, diagnose, event_study
from pesisresearch.archive import completed


def study(stage):
    development.main(stage)
    if stage != "E":
        # Replay every development candidate, including the population control.
        import pandas as pd

        folder = completed(OUTPUT / "research", "dev" + stage)
        models = pd.read_csv(folder / "selection.csv").model.tolist()
        if stage == "T":
            models.insert(0, "recent4")
        event_study.run(["H00", *models], 1000, 42, stage, first=2005)
    diagnose.check(completed(OUTPUT / "research", stage))


# %% Run the stages in order. Each creates a new local snapshot.
if __name__ == "__main__":
    for stage in ("E", "T", "B", "BT"):
        study(stage)
