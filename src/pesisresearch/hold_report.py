"""Check historical and simulated regulation frequencies and publish aggregate results."""
import json
import numpy as np
import pandas as pd
from bayespesissim.betting.bankroll import settle
from .common import Snapshot
from .first_holds import ROOT, completed, MODELS, CLASSES, COUNTERS, classify, joint, REPLAY
from .metrics import paired, binary
from .runner_seeds import SEEDS


def repeats(out, read, save, prices, grid, study="FirstHolds", challenger="HoldBatter"):
    """Use archived paired streams; average forecasts before any pooled settlement."""
    models = ["TrackRun2", "Runner1", challenger]
    fields = ["game_id", "year", "day", "result"]
    markets = ["game_id", "day", "result", "odds_home", "odds_away"]
    frames, scores, pairs, policies = [], [], [], []
    prices = prices.sort_values(["day", "game_id"]).set_index("game_id")
    for seed in SEEDS:
        controls = completed(ROOT, f"RunnerSeedSim{seed}")
        candidate = completed(ROOT, f"{study}Sim{seed}")
        for folder in (controls, candidate):
            cfg = json.loads(out.source(folder / "manifest.json").read_text(encoding="utf-8"))
            if cfg["config"]["research"]["match_offset"] != 40_000_000 * seed:
                raise ValueError("Mismatched offset")
            check = read("prices", folder)
            check.day = pd.to_datetime(check.day)
            pd.testing.assert_frame_equal(check[markets], prices.reset_index()[markets])
        a = read("forecasts", controls)
        b = read("forecasts", candidate)
        pd.testing.assert_frame_equal(a[fields], b[fields])
        if frames:
            pd.testing.assert_frame_equal(a[fields], frames[0][fields])
        a[challenger] = b[challenger]
        if len(a) != 900 or a.game_id.duplicated().any() or a[models].isna().any().any():
            raise ValueError("Invalid replication data")
        frames.append(a)
    mean = frames[0][fields].copy()
    mean[models] = np.mean([d[models].to_numpy() for d in frames], axis=0)
    for seed, f in zip([*SEEDS, "mean"], [*frames, mean]):
        for year, part in [("all", f), *f.groupby("year")]:
            for name in models:
                scores.append(dict(seed=seed, year=year, model=name,
                                   **binary(part.result, part[name])[0]))
        for ref in models[:2]:
            pairs.append(dict(seed=seed, reference=ref,
                              **paired(f, challenger, ref, out.config["research"])))
        for year, fraction, edge, cap in grid.index:
            d = prices if year == "all" else prices[prices.year == int(year)]
            row = dict(seed=seed, year=year, fraction=fraction, edge=edge, cap=cap)
            for name in models:
                home = f.set_index("game_id").loc[d.index, name]
                bets, path = settle(d, home, 1-home, edge, cap, fraction, 1000)
                if not np.isclose(1000 + bets.profit.sum(), path.iloc[-1]):
                    raise ValueError("Ledger mismatch")
                row[name] = round(path.iloc[-1], 2)
            policies.append(row)
    save("repeat_metrics", scores)
    save("repeat_pairs", pairs)
    save("repeat_grid", policies)


def summarize(freq):
    """Compare ratios of counts. Do not average sparse slot percentages."""
    output = []
    for cols in [[], ["year"], ["outs"], ["slot"], ["strength"], ["outs", "slot"]]:
        keys = ["model", "source", *cols]
        t = freq.groupby(keys)[COUNTERS].sum(min_count=1).reset_index()
        denom = t.starts.replace(0, np.nan)
        confirmed = t.failure + t.success
        t["attempt_rate"] = confirmed / denom
        t["conditional_success"] = t.success / confirmed.replace(0, np.nan)
        t["proposal_success_rate"] = t.proposed_success / t.proposed_attempt
        for key in COUNTERS:
            if key != "starts":
                t[key] = t[key] / denom
        t["slice"] = "_".join(cols) or "all"
        output.append(t)
    return pd.concat(output, ignore_index=True)


def main():
    out = Snapshot("HoldComparison")
    sim = completed(ROOT, "FirstHoldsSim0")
    audit = completed(ROOT, "FirstHoldsAudit0")
    archive = completed(ROOT, "JointMatchSim")

    def read(name, folder=sim):
        return pd.read_csv(out.source(folder / (name + ".csv")))

    def save(name, table):
        out.write(name, pd.DataFrame(table).round(8))

    for year in range(2023, 2027):
        for model in MODELS[:2]:
            file = f"{year}_{model}.csv"
            if out.source(sim / file).read_bytes() != out.source(archive / file).read_bytes():
                raise ValueError(f"{file} changed")
    g = read("forecasts")
    if len(g) != 900 or g.game_id.duplicated().any() or g[MODELS].isna().any().any():
        raise ValueError("Check match coverage")
    pairs = []
    for name, prev in zip(MODELS[1:], MODELS):
        if g[name].equals(g[prev]):
            raise ValueError("Inactive " + name)
        for ref in dict.fromkeys([prev, *MODELS[:2]]):
            if name != ref:
                pairs.append(dict(model=name, reference=ref, adjacent=ref == prev,
                                  **paired(g, name, ref, out.config["research"])))
    save("pairs", pairs)
    save("metrics", read("metrics").query("segment == 'all'"))
    labels = read("hold_labels", audit)
    # Keep missing point tags separate from a genuinely unknown runner fate.
    # This second pass also verifies the labels against the current replay.
    a = pd.read_parquet(out.source(completed(ROOT, "opportunity") / "opportunities.parquet"))
    records = pd.read_parquet(out.source(completed(ROOT, "RunnerOutcomes") / "outcomes.parquet"))
    plays = pd.concat([pd.read_parquet(out.source(f), columns=joint.KEYS + ["actions", "actors"])
                       for f in sorted((REPLAY / "plays").glob("*.parquet"))])
    d = classify(a[a.period.lt(2)], records, plays)
    pd.testing.assert_frame_equal(
        labels, d.groupby(["year", "category", "label", "pickoff"]).size().rename("n").reset_index(),
        check_dtype=False)
    d["class_name"] = d.category.map(dict(enumerate(CLASSES)))
    save("evidence", d.groupby(["class_name", "resolution", "missing", "pickoff", "third_out"],
                               dropna=False).size().rename("n").reset_index())
    save("labels", labels)
    save("effects", read("effects", audit))
    f = read("frequencies", audit)
    np.testing.assert_allclose(f.starts, f[CLASSES].sum(axis=1), atol=1e-8)
    for name in MODELS:
        obs = f[(f.source == "observed") & (f.model == name)]
        target = labels[labels.year >= 2023].groupby(["year", "category"]).n.sum().unstack()
        np.testing.assert_allclose(obs.groupby("year")[CLASSES].sum(), target)
        sim_rows = f[(f.source == "simulated") & (f.model == name)]
        check = read("coverage", audit).query("model == @name and base == 1")
        np.testing.assert_allclose(sim_rows.groupby("year").starts.sum(), check.lone)
    rates = summarize(f)
    save("frequencies", rates[(rates.source == "simulated") | (rates.model == MODELS[0])])
    # Descriptive standardization only. Observed exposure never enters a forecast.
    checks = []
    for (name, level), group in rates.groupby(["model", "slice"]):
        indexes = [k for k in ["year", "strength", "slot", "outs"] if group[k].notna().any()]
        if not indexes:
            continue
        obs = group[group.source == "observed"].set_index(indexes)
        sim_rates = group[group.source == "simulated"].set_index(indexes).loc[obs.index]
        for field in ["attempt_rate", "success", "higher", "pickoff", "possible_hold"]:
            raw = np.average(sim_rates[field], weights=sim_rates.starts)
            actual = np.average(obs[field], weights=obs.starts)
            standardized = np.average(sim_rates[field], weights=obs.starts)
            checks.append(dict(model=name, stratify=level, rate=field, observed=actual,
                               simulated=raw, standardized=standardized,
                               mix_gap=raw-standardized, within_gap=standardized-actual))
    save("mix", checks)
    data = read("prices")
    pd.testing.assert_frame_equal(data[["game_id", "day", "result", "odds_home", "odds_away"]],
                                  read("prices", archive)[["game_id", "day", "result", "odds_home", "odds_away"]])
    data.day = pd.to_datetime(data.day)
    clean = data[data.payout <= 1].sort_values(["day", "game_id"]).set_index("game_id")
    filtered = []
    for year, part in [("all", clean), *clean.groupby("year")]:
        for model in MODELS:
            _, path = settle(part, part[model], 1-part[model], .1, .05, .25, 1000)
            filtered.append(dict(model=model, year=str(year), filtered=path.iloc[-1]))
    policy = read("reference_strategy")
    save("policy", policy.merge(pd.DataFrame(filtered), on=["year", "model"], validate="1:1"))
    grid = read("bankroll").pivot(index=["year", "fraction", "edge", "cap"],
                                  columns="model", values="final")[MODELS]
    if grid.shape != (90, len(MODELS)) or not np.isfinite(grid.to_numpy()).all():
        raise ValueError("Incomplete betting grid")
    save("grid", grid.round(2).reset_index())
    repeats(out, read, save, data, grid)
    out.finish("Two archived controls reproduced in all four folds. Frequency totals reconcile.")


if __name__ == "__main__":
    main()
