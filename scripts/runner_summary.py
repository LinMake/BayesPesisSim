"""Report issue 30 aggregate forecasts and price sensitivity on the common sample."""
import pandas as pd
import numpy as np
from bayespesissim.betting.bankroll import settle
from bayespesissim.config import OUTPUT
from pesisresearch.archive import completed
from pesisresearch.comparison_inputs import manifest, verified
from argparse import ArgumentParser
from pesisresearch.bankroll import describe

root = OUTPUT / "research"
parser = ArgumentParser()
parser.add_argument("--comparison", help="Completed RunnerComparison directory name")
args = parser.parse_args()
d = root / args.comparison if args.comparison else completed(root, "RunnerComparison")
if d.parent != root or not d.name.startswith("RunnerComparison_"):
    parser.error("Expected a RunnerComparison snapshot name")
meta = manifest(d)
if "stream_structure.csv" not in meta["outputs"]:
    raise ValueError("Rebuild this legacy comparison with compare_batter.py --runners")
for name in (
    "stream_structure",
    "metrics",
    "comparisons",
    "all_strategies",
    "flat",
    "prices",
    "coverage",
):
    verified(d, meta, name + ".csv")
initial = meta["config"]["betting"]["initial_bankroll"]
target = OUTPUT / "runner_review" / d.name
target.mkdir(parents=True, exist_ok=True)
models = ["TrackRun2", "FinishContext", "FinishBatter", "FinishRunner", "FinishBoth"]
metrics = pd.read_csv(d / "metrics.csv")
print(d.name)
print(
    metrics[metrics.segment.eq("all")][
        ["year", "model", "n", "log_loss", "brier", "auc", "accuracy", "ece", "slope"]
    ]
    .round(6)
    .to_string(index=False)
)
pairs = pd.read_csv(d / "comparisons.csv")
pairs = pairs[pairs.model.isin(models[-2:]) & pairs.year.eq("all")]
print(pairs[pairs.stream.eq("mean")].round(7).to_string(index=False))
print(
    pairs.pivot(index=["model", "ref"], columns="stream", values="log_loss_delta")
    .round(7)
    .to_string()
)
ledger = pd.read_csv(d / "all_strategies.csv")
quarter = ledger[(ledger.year != "all") & ledger.fraction.eq(0.25)]
ref = quarter[quarter.edge.eq(0.10) & quarter.cap.eq(0.05)]
cols = [
    "year",
    "model",
    "bets",
    "turnover",
    "profit",
    "final",
    "roi",
    "drawdown",
    "profit_without_top5_fixed_stakes",
]
print(ref[ref.stream.eq("mean")][cols].round(3).to_string(index=False))
print(ref.groupby(["stream", "model"]).profit.sum().unstack().round(2).to_string())
sub = quarter[
    quarter.stream.eq("mean")
    & ((quarter.edge.eq(0.1) & quarter.cap.eq(0.05)) | quarter.edge.eq(0.15))
]
print(sub.groupby(["model", "edge", "cap"]).profit.sum().unstack([1, 2]).round(2).to_string())
flat = pd.read_csv(d / "flat.csv")
print(
    flat[flat.edge.isin([0.1, 0.15])]
    .pivot(index=["model", "year"], columns="edge", values="profit")
    .to_string()
)
prices = pd.read_csv(d / "prices.csv", parse_dates=["day"]).set_index("game_id")
sensitivity = []
for _, row in sub.iterrows():
    f = prices[prices.year.eq(int(row.year))]
    for filtered in [False, True]:
        x = f[f.payout.le(1)] if filtered else f
        bets, w = settle(x, x[row.model], 1 - x[row.model], row.edge, row.cap, 0.25, initial)
        if not filtered:
            if not np.isclose(row.final, w.iloc[-1]):
                raise ValueError("Settlement does not match the saved ledger")
        sensitivity.append(
            dict(
                model=row.model,
                year=row.year,
                edge=row.edge,
                cap=row.cap,
                filtered=filtered,
                **describe(bets, w, initial),
            )
        )
s = pd.DataFrame(sensitivity)
s.to_csv(target / "price_sensitivity.csv", index=False)
print(s[s.edge.eq(0.1)].groupby(["model", "filtered"]).profit.sum().unstack().round(2))
for edge in (0.1, 0.15):
    masks = {}
    for m in models:
        home = prices.odds_home * prices[m]
        away = prices.odds_away * (1 - prices[m])
        idx = prices.index[np.maximum(home, away) - 1 >= edge]
        masks[m] = set(zip(idx, (home >= away).loc[idx]))
    for m, parent in [(models[3], models[1]), (models[4], models[2]), (models[4], models[3])]:
        print(
            edge,
            m,
            parent,
            "added",
            len(masks[m] - masks[parent]),
            "dropped",
            len(masks[parent] - masks[m]),
        )
sim = pd.read_csv(d / "stream_structure.csv")
stats = ["starts", "attempts", "scores", "fallback", "runs"]
detail = sim.groupby(["model", "year", "inning", "outs"])[stats].sum() / 4
detail.to_csv(target / "structural.csv")
print(detail.groupby("model").sum().round(3).to_string())
print(detail.xs(3, level="inning").groupby("model").sum().round(3).to_string())
print(pd.read_csv(d / "coverage.csv").to_string(index=False))
