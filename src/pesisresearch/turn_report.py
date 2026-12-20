"""Compare remaining-slot distributions and forecasts against archived controls."""
import numpy as np
import pandas as pd
from bayespesissim.config import MODEL, OUTPUT
from .archive import completed
from .common import Snapshot
from .metrics import paired
from .rotation import replay
from .turns import annotate, MODELS
from .structure_report import summarize


def actual(a):
    for x, y in [("pairs", "pair"), ("raw_outs", "made"), ("raw_runs", "runs")]:
        np.testing.assert_array_equal(a[x], a[y])
    b = a[a.eligible]
    return dict(
        appearances=len(a),
        runs=a.runs.sum(),
        outs=a.made.sum(),
        pairs=a.pair.sum(),
        pair_plays=(a.pair > 0).sum(),
        pair_on_third=((a.pair > 0) & a.third).sum(),
        joker_pairs=a.loc[a.slot > 9, "pair"].sum(),
        eligible=len(b),
        returned=b.returned.sum(),
        possible=b.interrupted.sum(),
        possible_return=(b.interrupted & b.returned).sum(),
        two_out_starts=a.outs.eq(2).sum(),
        third_from_two=(a.outs.eq(2) & a.third).sum(),
    )


def main(removals=False, early=False):
    if early:
        from .early import MODELS as models, positions
        from .removals import tag
    elif removals:
        from .removals import MODELS as models, tag
    else:
        models = MODELS
    prefix = "Early" if early else "Removal" if removals else "Turn"
    out = Snapshot(prefix + "Results")
    root = OUTPUT / "research"
    folder = completed(root, prefix + "Sim")
    audit = completed(root, prefix + "Audit")
    control = completed(root, "RemovalSim" if early else "TurnSim" if removals else "RotationSim")
    archive = completed(root, "StoppingSim")

    def read(key, path=folder):
        return pd.read_csv(out.source(path / (key + ".csv")))

    def save(key, t):
        out.write(prefix.lower() + "-" + key, pd.DataFrame(t).round(7))

    g = read("forecasts")
    if removals:
        single = completed(root, "SinglePlaySim")
        branch = completed(root, "SinglePlayAudit")
        extra = read("forecasts", single)
        pd.testing.assert_frame_equal(g[["game_id", "result"]], extra[["game_id", "result"]])
        g["SinglePlay"] = extra.SinglePlay
        models = [*models, "SinglePlay"]
        save("single", read("params", branch))
    old = read("forecasts", archive)
    pd.testing.assert_frame_equal(g[["game_id", "result"]], old[["game_id", "result"]])
    if len(g) != 900 or g.game_id.duplicated().any():
        raise ValueError("Unexpected fixtures")
    g["Player"] = old.Player
    pairs = []
    for i, name in enumerate(models):
        parent = models[0] if name == "SinglePlay" else models[max(0, i - 1)]
        for ref in dict.fromkeys(["Player", models[0], parent]):
            if ref != name:
                pairs.append(
                    dict(model=name, reference=ref, **paired(g, name, ref, out.config["research"]))
                )
    save("pairs", pairs)
    save("params", read("params", audit))
    names = ["Player", *models]
    for key in ["metrics", "reference_strategy", "bankroll"]:
        t = pd.concat(
            [
                read(key, archive).query("model=='Player'"),
                read(key),
                *([read(key, single)] if removals else []),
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
    a = annotate(out, a)
    if early or removals:
        a = tag(out, a)
    opening = []
    fields = [
        "n",
        "outs_before",
        "none_before",
        "first_out",
        "batter_wound",
        "eligible",
        "skips",
        "positions_skipped",
    ]
    rows = []
    checks = []
    depth = []
    for year, batch in g.groupby("year"):
        filename = f"{year}_{models[0]}.csv"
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
        if early:
            regular = positions(b)
            for rank, d in regular[regular.order < 3].groupby("order"):
                eligible = d[d.known]
                counts = [
                    len(d),
                    d.outs.sum(),
                    d.outs.eq(0).sum(),
                    (d.outs.eq(0) & d.risk).sum(),
                    d.batter_wound.gt(0).sum(),
                    len(eligible),
                    eligible.skip.gt(0).sum(),
                    eligible.skip.sum(),
                ]
                opening.append(
                    dict(year=year, model="Observed", rank=rank + 1, **dict(zip(fields, counts)))
                )
        if early or removals:
            checks[-1].update(
                multi=b.multi.sum(),
                triple=b.added.eq(3).sum(),
                multi_play=b.max_play.ge(2).sum(),
                runner_wounds=b.runner.sum(),
                batter_wounds=b.batter_wound.sum(),
                unknown=b.ambiguous.sum(),
                runner_plays=b.wound.sum(),
                both=(b.wound & b.risk).sum(),
            )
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
                    two=d.outs.eq(2).sum(),
                    third_two=(d.outs.eq(2) & d.third).sum(),
                    pair_plays=(d.pair > 0).sum(),
                )
            )
            if early or removals:
                depth[-1].update(
                    multi=d.multi.sum(),
                    triple=d.added.eq(3).sum(),
                    added=d.added.sum(),
                    wound=d.wound.sum(),
                    both=(d.wound & d.risk).sum(),
                    zero=d.outs.eq(0).sum(),
                    one=d.outs.eq(1).sum(),
                )
        series = {
            "Observed": obs[obs.year == str(year)].set_index(["metric", "bin"]).Observed.to_dict()
        }
        for name in models:
            path = branch if name == "SinglePlay" else audit
            with np.load(out.source(path / f"{year}_{name}.npz")) as data:
                np.testing.assert_array_equal(data["ids"], batch.game_id)
                z = data["counts"][keep].sum(axis=(0, 1))
            np.testing.assert_allclose(z[0, 90:114].sum(), keep.sum())
            np.testing.assert_allclose(z[:, 33:57].sum(), z[:, 73].sum())
            np.testing.assert_allclose(z[:, 116].sum(), z[:, 9:33].sum())
            if early:
                if not (z[0, 132] >= z[1, 132] >= z[2, 132] > 0):
                    raise ValueError("Invalid regular appearance counts")
                for rank, counts in enumerate(z[:3, 132:140], 1):
                    opening.append(
                        dict(year=year, model=name, rank=rank, **dict(zip(fields, counts)))
                    )
            for left, (n, outs, scores, third, pair, two, third_two) in enumerate(z[:, 116:123], 1):
                depth.append(
                    dict(
                        year=year,
                        left=left,
                        model=name,
                        n=n,
                        outs=outs,
                        scores=scores,
                        third=third,
                        pair_plays=pair,
                        two=two,
                        third_two=third_two,
                    )
                )
                if early or removals:
                    multi, triple, added, wound, both, zero, one, check = z[left - 1, 124:132]
                    np.testing.assert_allclose(check, two)
                    np.testing.assert_allclose(outs + multi + triple, added)
                    depth[-1].update(
                        multi=multi,
                        triple=triple,
                        added=added,
                        wound=wound,
                        both=both,
                        zero=zero,
                        one=one,
                    )
            table = summarize(z)
            if (z[:, 123].sum() > 0) != (early or removals or name in models[2:]):
                raise ValueError(f"Inactive or unexpected returns for {year} {name}")
            table["assigned_returns", 0] = z[:, 123].sum()
            table["pair_plays", 0] = z[:, 120].sum()
            series["Observed"]["pair_plays", 0] = (b.pair > 0).sum()
            table["chase_stops", 0] = z[:, 114].sum()
            table["extra_rotation_stops", 0] = z[:, 115].sum()
            # Attempts and successes are upstream proposal probabilities.
            # They are not adjusted for acceptance, so omit them here.
            series[name] = table
        for key in series[models[0]]:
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
        *([("regular", opening, ["model", "rank"])] if early else []),
    ]:
        df = pd.DataFrame(records)
        total = df.drop(columns="year").groupby(keys).sum(min_count=1).reset_index()
        save(label, pd.concat([df, total.assign(year="all")]))
    save("replay", checks)
    out.finish("Control and structural checks passed. Depth counts refer to regulation only.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--removals", action="store_true")
    group.add_argument("--early", action="store_true")
    main(**vars(parser.parse_args()))
