"""Compare remaining-slot distributions and forecasts against archived controls."""
import numpy as np
import pandas as pd
from bayespesissim.config import MODEL, OUTPUT
from .archive import completed
from .common import Snapshot
from .metrics import paired
from .rotation import MODELS as PRIMARY, replay

from .structure_report import summarize

MODELS = [*PRIMARY, "Opening", "Anchor"]


def actual(a):
    # A recorded third out and a rule-based exhaustion can coincide. Keep
    # diagnostic labels distinct from the reconstructed counter itself.
    last = a.t.eq(24)
    regular = a[a.slot <= 9]
    previous = regular.groupby(["game_id", "period", "turn"]).slot.shift()
    opens = (regular.appearance == 1) & (regular.inning > 0) & previous.notna()
    return dict(
        known_previous=opens.sum(),
        same_slot=(opens & (regular.slot == previous)).sum(),
        next_slot=(opens & (regular.slot == previous % 9 + 1)).sum(),
        appearances=len(a),
        halves=last.sum(),
        candidates=(last & a.end.eq("rotation_candidate")).sum(),
        matched=(last & a.end.eq("rotation_candidate") & a.stop).sum(),
        third_on_limit=(last & a.end.eq("three_outs") & a.stop).sum(),
        continued=(~last & a.stop).sum(),
        invalid=(~a.left.between(1, 12)).sum(),
        skips=a.skip.sum(),
        skips_on_occupied=((a.skip > 0) & (a["mask"] > 0)).sum(),
    )


def main():
    out = Snapshot("RotationResults")
    root = OUTPUT / "research"
    folder = completed(root, "RotationSim")
    audit = completed(root, "RotationAudit")
    follow = completed(root, "OpeningSim")
    follow_audit = completed(root, "OpeningAudit")
    anchor = completed(root, "AnchorSim")
    anchor_audit = completed(root, "AnchorAudit")
    control = completed(root, "PlayoffSim")
    archive = completed(root, "StoppingSim")

    def read(key, path=folder):
        return pd.read_csv(out.source(path / (key + ".csv")))

    def save(key, t):
        out.write("rotation-" + key, pd.DataFrame(t).round(7))

    g = read("forecasts")
    extra = read("forecasts", follow)
    pd.testing.assert_frame_equal(g[["game_id", "result"]], extra[["game_id", "result"]])
    pd.testing.assert_frame_equal(read("offsets", audit), read("offsets", follow_audit))
    g["Opening"] = extra.Opening
    anchored = read("forecasts", anchor)
    pd.testing.assert_frame_equal(g[["game_id", "result"]], anchored[["game_id", "result"]])
    pd.testing.assert_frame_equal(read("offsets", audit), read("offsets", anchor_audit))
    g["Anchor"] = anchored.Anchor
    old = read("forecasts", archive)
    pd.testing.assert_frame_equal(g[["game_id", "result"]], old[["game_id", "result"]])
    if len(g) != 900 or g.game_id.duplicated().any():
        raise ValueError("Unexpected fixtures")
    g["Player"] = old.Player
    pairs = []
    for i, name in enumerate(MODELS):
        parent = "Scoring" if name == "Anchor" else MODELS[max(0, i - 1)]
        for ref in dict.fromkeys(["Player", "Playoff", parent]):
            if ref != name:
                pairs.append(
                    dict(model=name, reference=ref, **paired(g, name, ref, out.config["research"]))
                )
    save("pairs", pairs)
    save("offsets", read("offsets", audit))
    names = ["Player", *MODELS]
    for key in ["metrics", "reference_strategy", "bankroll"]:
        t = pd.concat(
            [
                read(key, archive).query("model=='Player'"),
                read(key),
                read(key, follow),
                read(key, anchor),
            ],
            ignore_index=True,
        )
        if key == "metrics":
            t = t[t.segment == "all"]
        if key == "bankroll":
            grid = t.pivot(
                index=["year", "fraction", "edge", "cap"], columns="model", values="final"
            )[names]
            if grid.shape != (90, len(names)) or grid.isna().any().any():
                raise ValueError("Missing balance")
            t = grid.round(2).reset_index()
        save(key, t)
    obs = read("structure", completed(root, "StructureReport"))
    a = pd.read_parquet(out.source(MODEL / "states.parquet"))
    a = replay(a[(a.period < 2) & a.game_id.isin(g.game_id) & ~a.game_id.isin([76284, 76412])])
    a["risk"] = a.made.gt(0)
    a["matched_risk"] = a.groupby(["s", "slot"]).risk.transform("mean")
    rows = []
    checks = []
    depth = []
    for year, batch in g.groupby("year"):
        filename = f"{year}_Playoff.csv"
        if (
            out.source(folder / filename).read_bytes()
            != out.source(control / filename).read_bytes()
        ):
            raise ValueError("Control mismatch")
        keep = ~batch.game_id.isin([76284, 76412]).to_numpy()
        b = a[a.year == year]
        np.testing.assert_array_equal(
            np.sort(b.game_id.unique()), np.sort(batch.game_id.to_numpy()[keep])
        )
        checks.append(dict(year=year, **actual(b)))
        for left, d in b[b.left.between(1, 12)].groupby("left"):
            depth.append(
                dict(
                    year=year,
                    left=left,
                    model="Observed",
                    n=len(d),
                    outs=d.risk.sum(),
                    scores=d.runs.gt(0).sum(),
                    third=(d.outs + d.made >= 3).sum(),
                    matched=d.matched_risk.sum(),
                )
            )
        series = {
            "Observed": obs[obs.year == str(year)].set_index(["metric", "bin"]).Observed.to_dict()
        }
        for name in MODELS:
            path = follow_audit if name == "Opening" else audit
            if name == "Anchor":
                path = anchor_audit
            with np.load(out.source(path / f"{year}_{name}.npz")) as data:
                np.testing.assert_array_equal(data["ids"], batch.game_id)
                z = data["counts"][keep].sum(axis=(0, 1))
            np.testing.assert_allclose(z[0, 90:114].sum(), keep.sum())
            np.testing.assert_allclose(z[:, 33:57].sum(), z[:, 73].sum())
            np.testing.assert_allclose(z[:, 116].sum(), z[:, 9:33].sum())
            for left, (n, outs, scores, third) in enumerate(z[:, 116:120], 1):
                depth.append(
                    dict(
                        year=year, left=left, model=name, n=n, outs=outs, scores=scores, third=third
                    )
                )
            table = summarize(z)
            table["chase_stops", 0] = z[:, 114].sum()
            table["extra_rotation_stops", 0] = z[:, 115].sum()
            # Attempts and successes are upstream proposal probabilities.
            # They are not adjusted for acceptance, so omit them here.
            series[name] = table
        for key in series["Playoff"]:
            if key[0] not in ("attempts", "successes"):
                rows.append(
                    dict(
                        year=year,
                        metric=key[0],
                        bin=key[1],
                        **{m: x.get(key, np.nan) for m, x in series.items()},
                    )
                )
    for label, records, keys in [
        ("structure", rows, ["metric", "bin"]),
        ("depth", depth, ["model", "left"]),
    ]:
        df = pd.DataFrame(records)
        total = df.drop(columns="year").groupby(keys).sum(min_count=1).reset_index()
        save(label, pd.concat([df, total.assign(year="all")]))
    save("replay", checks)
    out.finish("Control and structural checks passed. Depth counts refer to regulation only.")


if __name__ == "__main__":
    main()
