"""Join the primary screen and exploratory third-only refinement on verified controls."""
import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot
from .joker_decisions import MODELS
from .metrics import paired


def main():
    out = Snapshot("JokerResults")
    root = OUTPUT / "research"
    first = completed(root, "JokerDecisions")
    follow = completed(root, "JokerLone")
    check = completed(root, "JokerScore")
    prior = completed(root, "Matched")

    def read(folder, key):
        return pd.read_csv(out.source(folder / (key + ".csv")))

    def save(name, t):
        out.write("joker-study-" + name, t.round(7))

    for k in ["audit", "decisions", "identities", "contrasts"]:
        save(k, read(check, k))
    for folder in (first, follow):
        for y in range(2023, 2027):
            key = str(y) + "_HB3.csv"
            if out.source(folder / key).read_bytes() != out.source(prior / key).read_bytes():
                raise ValueError("HB3 control mismatch")
        e = pd.read_parquet(out.source(folder / "event_predictions.parquet"))
        for model in set(MODELS).intersection(e):
            if not e.HB3.equals(e[model]):
                raise ValueError("Scoring forecasts changed")
    for k in ["metrics", "bankroll", "reference_strategy"]:
        a = read(first, k)
        b = read(follow, k)
        t = pd.concat([a, b[b.model == "Lone"]], ignore_index=True)
        if k == "metrics":
            t = t[t.segment == "all"]
            print(
                t[t.year == "all"][
                    ["model", "log_loss", "brier", "auc", "ece", "accuracy"]
                ].to_string(index=False)
            )
        if k == "bankroll":
            t = t.pivot(index=["year", "fraction", "edge", "cap"], columns="model", values="final")[
                MODELS
            ].reset_index()
            if len(t) != 90 or t.isna().any().any():
                raise ValueError("Incomplete strategy grid")
        if k == "reference_strategy":
            print(t.pivot(index="model", columns="year", values="final").round(2))
        save(k, t)
    g = read(first, "forecasts")
    more = read(follow, "forecasts")
    pd.testing.assert_frame_equal(
        g[["game_id", "result", "HB3"]], more[["game_id", "result", "HB3"]]
    )
    g["Lone"] = more.Lone
    rows = []
    for i, m in enumerate(MODELS[1:]):
        for ref in dict.fromkeys(["HB3", MODELS[i]]):
            rows.append(dict(model=m, ref=ref, **paired(g, m, ref, out.config["research"])))
    save("paired", pd.DataFrame(rows))
    byrole = []
    for m in MODELS:
        for y in range(2023, 2027):
            folder = follow if m == "Lone" else first
            f = pd.read_parquet(out.source(folder / f"slots_{y}_{m}.parquet"))
            for name, suffix in [(m, "_expected"), ("Observed", "")]:
                if name == "Observed" and m != "HB3":
                    continue
                row = dict(year=y, model=name)
                for key in ["exposure", "attempts", "successes"]:
                    row[key] = f[key + suffix].sum()
                    row["joker_" + key] = f.loc[f.slot >= 10, key + suffix].sum()
                byrole.append(row)
    roles = pd.DataFrame(byrole)
    save("roles", roles)
    print(
        roles.groupby("model")[["attempts", "joker_attempts", "successes", "joker_successes"]]
        .sum()
        .round(1)
    )
    out.finish("Verified all annual HB3 controls and equal conditional third-base event forecasts.")


if __name__ == "__main__":
    main()
