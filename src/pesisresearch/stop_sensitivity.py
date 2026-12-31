"""Aggregate stop evidence and paired season-stratified endpoint resampling."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .destination_comparison import _weights
from .stop_evidence import FLAGS, bounds, prepare, samples

STRATA = [(s, entry, score) for s in (17, 19, 23)
          for entry in (["all", "from19", "other"] if s == 23 else ["all"])
          for score in (["all", "scoring", "scoreless"] if s == 23 else ["all"])]


def _rollup(a):
    x = a.copy()
    x[FLAGS] = x[FLAGS].astype("int64")
    return x.groupby(["game_id", "s", "from19", "scored"])[FLAGS].sum().reset_index()


def _estimate(a, games, weights, draws):
    a = _rollup(a)
    for s, entry, score in STRATA:
        z = a[a.s.eq(s)]
        if entry != "all":
            z = z[z.from19.eq(entry == "from19")]
        if score != "all":
            z = z[z.scored.eq(score == "scoring")]
        counts = z[FLAGS].sum().to_dict()
        n = counts["live"] + counts["stop"]
        if (n != sum(counts[k] for k in ("link", "other", "excluded", "stop")) or
                counts["stop"] != sum(counts[k] for k in ("win", "nonwin", "conflict", "unknown"))):
            raise ValueError("Origin accounting failed")
        summary = dict(s=s, entry=entry, departure=score, draws=draws,
                       games=len(games), supporting_games=z.game_id.nunique(),
                       origins=n/draws, full_rate=counts["link"]/n if n else np.nan,
                       **{k: v/draws for k, v in counts.items()})
        # The same multiplicity applies to all draws of a fixture.
        cols = ["link", "live", "nonwin", "unknown", "ambiguous", "conflict", "disputed_possible"]
        matrix = z.groupby("game_id")[cols].sum().reindex(games.game_id, fill_value=0)
        hits, live, nonwin, unknown, ambiguous, conflict, disputed = (
            weights @ csr_matrix(matrix.to_numpy(dtype=float))).T
        for policy in ("exclude", "unresolved"):
            fixed = live + nonwin + unknown - ambiguous
            optional = ambiguous
            if policy == "unresolved":
                fixed = fixed + conflict - disputed
                optional = optional + disputed
            lower, upper = bounds(hits, fixed, optional)
            row = dict(summary, conflicts=policy, fixed=fixed[0]/draws,
                       optional=optional[0]/draws, maximum=(fixed[0]+optional[0])/draws,
                       lower=lower[0], upper=upper[0])
            yield row, lower, upper


def _interval(row, key, values):
    valid = values[1:][np.isfinite(values[1:])]
    limits = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
    row[key + "_valid"] = len(valid)
    row[key + "_p025"], row[key + "_p975"] = limits


def summarize(anchors, panel, *, repeats=2000, seed=270037, drop_game=None):
    """Return aggregate rates, paired differences and coverage for all views."""
    if repeats < 0:
        raise ValueError("Negative repeats")
    if drop_game is not None and (drop_game not in set(panel.game_id) or panel.game_id.nunique() < 2):
        raise ValueError("Invalid fixture exclusion")
    rates, paired, coverage = [], [], []
    for sensitivity in (["full", "excluded"] if drop_game is not None else ["full"]):
        p = panel if sensitivity == "full" else panel[panel.game_id.ne(drop_game)]
        periods = [(str(y), p[p.year.eq(y)]) for y in sorted(p.year.unique())]
        periods += [("all", p), ("2024-26", p[p.year.between(2024, 2026)])]
        for period, frame in periods:
            if frame.empty:
                continue
            games = frame[["game_id", "year"]].drop_duplicates().sort_values(["year", "game_id"])
            weights = _weights(games, repeats, seed)
            common = dict(sensitivity=sensitivity, period=period)
            views = []
            for source, f in frame.groupby("source"):
                views.append((source, "all", f))
                if source != "observed" and f.stream.nunique() > 1:
                    views.extend((source, stream, part) for stream, part in f.groupby("stream"))
            for source, stream, f in views:
                coverage.append(dict(common, source=source, stream=stream, games=len(games),
                                     draws=f.draw.nunique(), game_draws=len(f),
                                     zero_reply=int(f.reply.eq(0).sum())))
            for mode, x in samples(anchors[anchors.game_id.isin(games.game_id)]):
                control = list(_estimate(x[x.source.eq("observed")], games, weights, 1))
                for source, stream, f in views:
                    info = dict(common, mode=mode, source=source, stream=stream)
                    y = x[x.source.eq(source)]
                    if stream != "all":
                        y = y[y.stream.eq(stream)]
                    estimates = (control if source == "observed" else
                                 _estimate(y, games, weights, f.draw.nunique()))
                    for (ref, lo, hi), (row, low, high) in zip(control, estimates):
                        result = dict(row, **info)
                        _interval(result, "lower", low)
                        _interval(result, "upper", high)
                        rates.append(result)
                        if source != "observed":
                            delta = {k: row[k] for k in ("s", "entry", "departure", "conflicts")}
                            delta.update(info, lower=low[0]-hi[0], upper=high[0]-lo[0],
                                         full_delta=row["full_rate"]-ref["full_rate"])
                            _interval(delta, "lower", low-hi)
                            _interval(delta, "upper", high-lo)
                            paired.append(delta)
    return tuple(pd.DataFrame(rows) for rows in (rates, paired, coverage))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows")
    parser.add_argument("fixtures")
    parser.add_argument("output", type=Path)
    parser.add_argument("--evidence")
    parser.add_argument("--drop-game", type=int)
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=270037)
    args = parser.parse_args()
    evidence = pd.read_csv(args.evidence) if args.evidence else None
    a, p = prepare(pd.read_csv(args.rows), pd.read_csv(args.fixtures), evidence)
    tables = summarize(a, p, repeats=args.repeats, seed=args.seed, drop_game=args.drop_game)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, table in zip(["rates", "differences", "coverage"], tables):
        table.to_csv(args.output / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
