"""Check replay clocks and compare matched regulation, probability and stake results."""
import numpy as np
import pandas as pd
from bayespesissim.config import MODEL
from .inning_report import compare
from .joker_remaining_report import counts, rates
from .joint_matches import ROOT, completed
from .order_clock import MODELS, replay, CLOCK, SEEDS
from .common import Snapshot
from .fourth_order_report import evaluation, validate_structure


def clean_comparison():
    """Keep the censored transition fit separate from the shared original fit."""
    out = Snapshot("CleanClockComparison")

    def read(key, folder):
        return pd.read_csv(out.source(folder / (key + ".csv")))

    def save(name, table):
        out.write(name, pd.DataFrame(table).round(8))

    models = ["FourthOpen", "PairClock", "CleanClock"]
    pairs = [("CleanClock", name) for name in models[:-1]]
    sim = completed(ROOT, "CleanClockSim0")
    audit = completed(ROOT, "CleanClockAudit0")
    g = read("forecasts", sim)
    if len(g) != 900 or not g.game_id.is_unique:
        raise ValueError("Unexpected coverage")
    validate_structure(out, read, save, g, audit, ["CleanClock"], ["CleanClock"])
    keys, join, evaluate, finish = evaluation(out, read, save, g, sim, ["CleanClock"],
                                             lambda _: pairs)
    draws, clocks = [], []
    for seed in (0, *SEEDS):
        frame = g[keys].copy()
        for label, name in zip(["FourthOrder", "OrderClock", "CleanClock"], models):
            join(frame, completed(ROOT, f"{label}Sim{seed}"), [name], seed)
        evaluate(seed, frame, models)
        if seed:
            draws.append(frame[models].to_numpy())
        folder = completed(ROOT, f"CleanClockAudit{seed}")
        z = read("clock", folder)
        clocks.append(z.groupby(["year", "model"])[CLOCK].sum().reset_index().assign(seed=seed))
    avg = g[keys].copy()
    avg[models] = np.mean(draws, axis=0)
    evaluate("mean", avg, models)
    finish()
    save("repeats", pd.concat(clocks))
    save("turns", rates(counts(read("availability", audit)), ["inning", "appearance"]))
    out.finish("Censored kernel sensitivity. Matched prices, seed ranges and fixtures.")


def diagnostics(read, save, audit):
    fixtures = read("forecasts", completed(ROOT, "OrderClockSim0"))
    ids = fixtures.loc[~fixtures.game_id.isin([76284, 76412]), "game_id"]
    states = pd.read_parquet(MODEL / "states.parquet")
    d = replay(states[states.game_id.isin(ids) & (states.period < 2)])
    a = counts(read("availability", audit))
    excluded = read("exclusions", audit)
    if len(d) != excluded.rows.sum() or len(ids) != 898:
        raise ValueError("Unexpected replay sample")
    clean = d[d.clean == 1].copy()
    if (clean.before < 0).any() or (clean.after < 0).any():
        raise ValueError("Negative allowance")
    if ((clean.before == 0) & (clean.joker == 0)).any():
        raise ValueError("Regular after exhaustion")
    d["turns"] = 1
    d["opening"] = d.appearance.eq(1)
    columns = [c for c in d if c not in {"year", "inning", "appearance", "before", "after", "clean"}]
    save("replay", d.groupby(["year", "clean"])[columns].sum().reset_index())
    depth = clean.groupby(["inning", "appearance", "before", "extended"]).agg(
        turns=("joker", "size"), jokers=("joker", "sum"), skips=("skipped_slots", "sum"),
        pairs=("pairs", "sum"), exhausted=("exhausted", "sum")).reset_index()
    save("positions", depth)
    save("exclusions", excluded)
    save("turns", rates(a, ["inning", "appearance"]))
    frames = []
    for i in [0, *SEEDS]:
        folder = completed(ROOT, f"OrderClockAudit{i}")
        clock = read("clock", folder)
        events = counts(read("availability", folder))
        if i:
            pd.testing.assert_frame_equal(a[a.model == "observed"].reset_index(drop=True),
                                          events[events.model == "observed"].reset_index(drop=True))
        events = events[events.model.isin(MODELS[1:])].copy()
        events["turn_band"] = events.appearance.clip(upper=12)
        keys = ["model", "year", "inning", "turn_band"]
        z = events.groupby(keys)[["n", "calls"]].sum().reindex(
            pd.MultiIndex.from_frame(clock[keys]), fill_value=0)
        np.testing.assert_allclose(clock.turns, z.n)
        if (clock.joker_only.to_numpy() > z.calls.to_numpy()+1e-8).any():
            raise ValueError("Missing compulsory joker")
        if clock[clock.model != "PairClock"].extended_stops.sum():
            raise ValueError("Unexpected post-pair limit")
        frames.append(clock.assign(seed=i))
    table = pd.concat(frames)
    save("clock", table[table.seed == 0].groupby(
        ["model", "inning", "turn_band"])[CLOCK].sum().reset_index())
    save("repeats", table.groupby(["seed", "year", "model"])[CLOCK].sum().reset_index())


if __name__ == "__main__":
    pairs = list(zip(MODELS[1:], MODELS[:-1])) + [(m, MODELS[0]) for m in MODELS[2:]]
    compare("OrderClock", "ClockComparison", MODELS, pairs, diagnostics, MODELS[1:])
    clean_comparison()
