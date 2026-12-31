"""Paired comparisons and aggregate-only CLI for the #27 destination audit."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .reply_destinations import CONTEXT, ORIGINS, destinations, prepare, samples


def _weights(games, repeats, seed):
    rng = np.random.default_rng(seed)
    w = np.ones((repeats + 1, len(games)), dtype=np.int32)
    for year in np.unique(games.year):
        idx = np.flatnonzero(games.year.eq(year))
        w[1:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), repeats)
    return w


def _matrix(x, size, outcomes):
    return csr_matrix((np.ones(len(x)), (x.game, x.outcome)), shape=(size, outcomes))


def _divide(a, b):
    return np.divide(a, b, where=b > 0, out=np.full(np.broadcast(a, b).shape, np.nan))


def _rates(obs, model, weights, k):
    """Re-estimate shared support and observed mix inside every paired resample."""
    n = weights.shape[1]
    om, mm = _matrix(obs, n, k), _matrix(model, n, k)
    oc, mc = weights @ om, weights @ mm
    on, mn = oc.sum(axis=1), mc.sum(axis=1)
    raw = _divide(mc, mn[:, None]) - _divide(oc, on[:, None])
    shared = np.intersect1d(obs.cell, model.cell)
    o = obs[obs.cell.isin(shared)]
    m = model[model.cell.isin(shared)]
    so, sm = np.zeros_like(oc), np.zeros_like(mc)
    if len(shared):
        # Sparse game by cell matrices keep zero-reply games in the resampling frame.
        def design(x):
            cells = np.searchsorted(shared, x.cell)
            return csr_matrix((np.ones(len(x)), (x.game, cells)), shape=(n, len(shared)))

        od, md = design(o), design(m)
        # Cache repeated game/context/destination patterns across model draws.
        patterns = []
        for x in (o, m):
            counts = x.groupby(["outcome", "game", "cell"]).size().reset_index(name="n")
            patterns.append([(outcome, part.game.to_numpy(), np.searchsorted(shared, part.cell),
                              part.n.to_numpy()) for outcome, part in counts.groupby("outcome")])
        for start in range(0, len(weights), 64):
            block = slice(start, start + 64)
            w = weights[block]
            a, b = w @ od, w @ md
            ratio = np.divide(a, b, where=b > 0, out=np.zeros_like(a))
            for parts, scale, result in zip(patterns, (b > 0, ratio), (so, sm)):
                for outcome, games, cells, count in parts:
                    values = w[:, games] * scale[:, cells]
                    result[block, outcome] = (values * count).sum(axis=1)
    standardized = _divide(sm, sm.sum(axis=1)[:, None]) - _divide(so, so.sum(axis=1)[:, None])
    return oc[0], mc[0], so[0], sm[0], len(m), raw, standardized


def _interval(values):
    valid = values[1:][np.isfinite(values[1:])]
    limits = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
    return values[0], *limits, len(valid)


def compare(anchors, panel, repeats=2000, seed=270037):
    """Annual and pooled paired estimates. Stream breakdowns give point estimates."""
    if repeats < 0:
        raise ValueError("Invalid bootstrap count")
    rows = []
    games = panel[["game_id", "year"]].drop_duplicates().sort_values(["year", "game_id"])
    for year in [*sorted(games.year.unique()), "all"]:
        g = games if year == "all" else games[games.year.eq(year)]
        weights = _weights(g, repeats, seed)
        a = anchors[anchors.year.isin(g.year)].copy()
        a["game"] = pd.Index(g.game_id).get_indexer(a.game_id)
        a["cell"] = a.groupby(CONTEXT).ngroup()
        for mode, sample, x in samples(a):
            for origin in ORIGINS:
                subset = x[x.s.eq(origin)].copy()
                target = "state_19" if origin == 17 else "state_23"
                labels = sorted(set(subset.destination) | {target})
                subset["outcome"] = pd.Index(labels).get_indexer(subset.destination)
                for band in ["all", "0", "1", "2+", "scoring"]:
                    if band == "all":
                        z = subset
                    elif band == "scoring":
                        z = subset[subset.run_band.gt(0)]
                    else:
                        z = subset[subset.run_band.eq(int(band[0]))]
                    obs = z[z.source.eq("observed")]
                    for source, manifest in panel[panel.source.ne("observed")].groupby("source"):
                        streams = sorted(manifest.stream.unique())
                        for stream in ["all"] + (streams if len(streams) > 1 else []):
                            m = z[z.source.eq(source)]
                            draws = manifest.draw.nunique()
                            w = weights
                            if stream != "all":
                                m = m[m.stream.eq(stream)]
                                draws = manifest[manifest.stream.eq(stream)].draw.nunique()
                                w = weights[:1]
                            if m.empty or obs.empty:
                                w = w[:1]
                            oc, mc, so, sm, kept, raw, std = _rates(obs, m, w, len(labels))
                            for i, label in enumerate(labels):
                                item = dict(year=year, source=source, stream=stream, draws=draws,
                                            mode=mode, sample=sample, s=origin, runs=band,
                                            destination=label, games=len(g), observed_n=len(obs),
                                            model_n=len(m)/draws, observed_lost=len(obs)-so.sum(),
                                            model_lost=(len(m)-kept)/draws)
                                for name, left, right, diff in [("raw", oc, mc, raw),
                                                               ("std", so, sm, std)]:
                                    for key, counts in [("observed", left), ("model", right)]:
                                        item[name+"_"+key] = (counts[i] / counts.sum()
                                                              if counts.sum() else np.nan)
                                    for key, value in zip(["delta", "low", "high", "valid"],
                                                          _interval(diff[:, i])):
                                        item[name+"_"+key] = value
                                rows.append(item)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows")
    parser.add_argument("fixtures")
    parser.add_argument("output", type=Path)
    parser.add_argument("--drop-game", type=int)
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=270037)
    args = parser.parse_args()
    data, fixtures = pd.read_csv(args.rows), pd.read_csv(args.fixtures)
    reports = []
    for label, drop in [("full", None)] + ([("excluded", args.drop_game)]
                                           if args.drop_game is not None else []):
        a, panel = prepare(data, fixtures, drop)
        frames = (*destinations(a, panel), compare(a, panel, args.repeats, args.seed))
        reports.append([f.assign(sensitivity=label) for f in frames])
    args.output.mkdir(parents=True, exist_ok=False)
    for name, frames in zip(["destinations", "coverage", "comparisons"], zip(*reports)):
        pd.concat(frames, ignore_index=True).to_csv(args.output / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
