"""Sampled runner identities for the isolated-runner matchups. Opt-in research entry point.

The lookup comes from movement_model.fit_lookup on research/runner-estimate (#3), fitted on
rows exported by research/runner-extract (#1). Merge both before this branch (#2). The
estimator is imported lazily, per fold, so this module and its tests run without them.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot
from .hitter import factors, run
from .matchups import Matchups
from .metrics import paired
from .second import synchronized

TRACKED = {"Track": "Reach", "TrackRun1": "Run1", "TrackRun2": "Run2", "TrackRun3": "Run3"}
MODELS = list(TRACKED.values()) + list(TRACKED)
COLUMNS = ["year", "game_id", "s", "item", "src1", "src2", "src3", "valid"]
WIDTH = 133


def compile_lookup(lookup):
    """Flatten {(s, item): (sources (K,3), cdf (K,))} into engine arrays.

    Returns index (24,125,2) int64 with offset and count (0 = missing key), sources (N,3)
    int8 and cdf (N,) float64. Rows must be complete legal joint assignments.
    """
    index = np.zeros((24, 125, 2), np.int64)
    sources = []
    cdfs = []
    offset = 0
    for (s, item), (src, cdf) in sorted(lookup.items()):
        s, item = int(s), int(item)
        src = np.asarray(src)
        cdf = np.asarray(cdf, np.float64)
        if not (0 <= s < 24 and 0 <= item < 125):
            raise ValueError(f"Invalid key {(s, item)}")
        if src.ndim != 2 or src.shape[1] != 3 or cdf.shape != (len(src),) or not len(src):
            raise ValueError(f"Invalid shapes for {(s, item)}")
        if np.any(np.diff(cdf) < 0) or cdf[0] < 0 or abs(cdf[-1] - 1.0) > 1e-12:
            raise ValueError(f"Invalid cdf for {(s, item)}")
        dest = item % 25
        for row in src.astype(np.int64):
            occupied = [dest < 24 and bool(dest & (1 << b)) for b in range(3)]
            known = [c for c in row if c > 0]
            if (
                any(c < -1 or c > 4 for c in row)
                or any(o != (c != 0) for o, c in zip(occupied, row))
                or any(1 <= c <= 3 and not s & (1 << (c - 1)) for c in row)
                or len(set(known)) < len(known)
            ):
                raise ValueError(f"Illegal assignment {row.tolist()} for {(s, item)}")
        index[s, item] = offset, len(src)
        sources.append(src.astype(np.int8))
        cdfs.append(np.concatenate([cdf[:-1], [1.0]]))
        offset += len(src)
    if not sources:
        return index, np.zeros((0, 3), np.int8), np.zeros(0)
    return index, np.concatenate(sources), np.concatenate(cdfs)


def read_rows(path):
    """Exported movement frame (.parquet or .csv) from research/runner-extract."""
    path = Path(path)
    rows = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = set(COLUMNS) - set(rows.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}")
    return rows


def fold_lookup(rows, year, fit=None):
    """Compiled lookup from rows strictly before year. Tests inject fit."""
    if fit is None:
        from .movement_model import fit_lookup as fit
    lookup = fit(rows, year)
    return len(lookup), compile_lookup(lookup)


def coverage(slots, year, model):
    """Tracking counters summed over fixtures, sides and batting slots, by base.

    Values are per replication, as returned by games. lone/lone_known count appearances
    with only that base occupied. occupied/known/fallback count occupied destinations after
    accepted regulation transitions. Untracked models leave those columns empty.
    """
    t = slots.sum((0, 1, 2))
    rows = []
    for b in range(3):
        row = dict(year=year, model=model, base=b + 1, lone=t[116 + 2 * b])
        row["lone_known"] = t[117 + 2 * b]
        if len(t) >= WIDTH:
            occupied, known, fallback = t[122 + 3 * b : 125 + 3 * b]
            row.update(
                occupied=occupied,
                known=known,
                unknown=occupied - known,
                fallback=fallback,
                sampled_transitions=t[131],
                fallback_transitions=t[132],
            )
        rows.append(row)
    return rows


class RunnerTracking(Matchups):
    def __init__(self, rows, label="RunnerTrackAudit", fit=None):
        super().__init__(label)
        self.rows = rows
        self.fit = fit
        self.lookups = {}
        self.keys = []
        self.controls = {}

    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        out.config["research"].update(
            reference="Reach", change="Sampled runner identities for isolated-runner effects"
        )
        return result

    def lookup(self, year):
        if year not in self.lookups:
            n, self.lookups[year] = fold_lookup(self.rows, year, self.fit)
            self.keys.append(dict(year=year, keys=n, assignments=len(self.lookups[year][1])))
        return self.lookups[year]

    def selector(self, name):
        original = TRACKED.get(name, name)

        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.prepare(year)
            skills = factors(self.ids, self.players, self.rates_by_player, self.bg, self.mix, 1)
            choices = self.tables["Player"].cumsum(-1).reshape(-1, 2, 192, 9, 3)
            scores, slots = synchronized(
                n,
                seed,
                *args,
                target=4,
                choices=choices,
                audit=2,
                skills=skills,
                matchups=self.tilt(original),
                tracking=self.lookup(year) if name in TRACKED else None,
            )
            np.testing.assert_allclose(slots[:, :, :, 33:57].sum((2, 3)), scores[:, 1:3])
            if name == "Reach":
                self.controls[year] = scores
            if name == "Track" and not np.array_equal(scores, self.controls[year]):
                raise ValueError("Runner tracking changed Reach")
            self.coverage.extend(coverage(slots, year, name))
            return scores, np.ascontiguousarray(slots[:, :, :, :3])

        return simulate


def report():
    """Paired match-level comparisons of each tracked model against its original."""
    out = Snapshot("RunnerTrackComparison")
    sim = completed(OUTPUT / "research", "RunnerTrackSim")
    audit = completed(OUTPUT / "research", "RunnerTrackAudit")
    g = pd.read_csv(out.source(sim / "forecasts.csv"))
    if not g["Track"].equals(g["Reach"]):
        raise ValueError("Runner tracking changed Reach")
    rows = [
        dict(model=k, reference=v, **paired(g, k, v, out.config["research"]))
        for k, v in TRACKED.items()
        if k != "Track"
    ]
    out.write("runner-pairs", pd.DataFrame(rows).round(8))
    out.write("runner-coverage", pd.read_csv(out.source(audit / "coverage.csv")))
    out.write("runner-lookups", pd.read_csv(out.source(audit / "lookups.csv")))
    out.finish("Tracking placebo reproduced Reach. Exploratory paired comparisons only.")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("rows", nargs="?", help="Exported movement frame (.parquet or .csv)")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report()
    else:
        if args.rows is None:
            parser.error("rows is required")
        d = RunnerTracking(read_rows(args.rows))
        run(MODELS, 10000, 42, "RunnerTrackSim", d.rates, 2005, target_base=3, policy=d.selector)
        d.out.write("effects", d.summary)
        d.out.write("coverage", d.coverage)
        d.out.write("lookups", d.keys)
        d.out.finish("Sampled runner tracking. The placebo reproduced Reach in every fold.")
