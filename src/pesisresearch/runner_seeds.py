"""Replicate first-base comparisons with non-overlapping match simulation streams."""
from .joint_matches import JointMatches, ROOT, completed, read_rows, run

SEEDS = (1, 2, 3)


def replicate(cls, models, label, index, separate=False, exclude_rotation=False):
    # synchronized reserves ten million seeds per season. The year key stays fixed.
    source = completed(ROOT, "RunnerMovements") / "rows.csv"
    d = cls(read_rows(source), f"{label}Audit{index}")
    d.offset = index * 40_000_000
    d.out.source(source)
    d.out.config["research"]["match_offset"] = d.offset

    def rates(out, *args):
        out.config["research"]["match_offset"] = d.offset
        return d.rates(out, *args)

    run(models, 10000, 42, f"{label}Sim{index}", rates, 2005, target_base=3,
        policy=d.selector, separate_first=separate, exclude_rotation=exclude_rotation)
    d.out.write("estimates", d.estimates)
    d.out.write("coverage", d.coverage)
    d.out.finish(f"Match seed offset {d.offset}.")


if __name__ == "__main__":
    for index in SEEDS:
        replicate(JointMatches, ["TrackRun2", "Runner1"], "RunnerSeed", index)
