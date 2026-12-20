"""Independent decision scoring, including player identity and date-paired uncertainty."""
import numpy as np
import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot
from .joker_decisions import Decisions, MODELS, SLOTS


def detail(rows, joint):
    joker = rows.choice.to_numpy(int)
    call = joint.sum(1)
    if np.any(joint < 0) or np.any(call > 1) or np.any(call <= 0):
        raise ValueError("Invalid joker distribution")
    available = (rows.used.to_numpy(int)[:, None] & (1 << np.arange(3))) == 0
    if np.any(joint[~available] != 0):
        raise ValueError("Assigned used joker")
    conditional = joint / call[:, None]
    chosen = conditional.argmax(1)
    ix = np.arange(len(rows))
    effects = pd.DataFrame(
        dict(
            day=rows.date,
            year=rows.year,
            when=-np.log(np.where(joker > 0, call, 1 - call).clip(1e-12)),
            which=np.where(
                (joker > 0) & (available.sum(1) > 1),
                -np.log(conditional[ix, joker - 1].clip(1e-12)),
                np.nan,
            ),
            hit=rows[SLOTS].to_numpy()[ix, chosen] == rows.batter.to_numpy(),
            attempt=call,
            actual=joker > 0,
            third=rows["mask"].eq(4),
        )
    )
    effects["joint"] = effects.when + effects.which.fillna(0)
    return effects.reset_index(drop=True)


def interval(delta, day, cfg):
    grouped = delta.groupby(day).agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(cfg["seed"])
    samples = rng.integers(len(grouped), size=(cfg["paired_samples"], len(grouped)))
    totals = grouped[samples].sum(1)
    return np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975])


def main():
    d = Decisions("JokerScore")
    data = pd.read_csv(d.out.source(completed(OUTPUT / "research", "Matched") / "forecasts.csv"))
    d.order = {y: t.game_id.to_numpy() for y, t in data.groupby("year")}
    for y in d.order:
        d.build(y)
    summaries = []
    contrasts = []
    previous = None
    for name in MODELS:
        e = pd.concat([detail(a, p) for m, a, p in d.direct if m == name], ignore_index=True)
        for group, g in [("all", e), ("third_only", e[e.third]), *e.groupby("year")]:
            summaries.append(
                dict(
                    model=name,
                    group=group,
                    n=len(g),
                    observed=g.actual.mean(),
                    predicted=g.attempt.mean(),
                    player_accuracy=g[g.which.notna()].hit.mean(),
                    joint_loss=g.joint.mean(),
                )
            )
        if previous is not None:
            pd.testing.assert_frame_equal(e[["day", "actual"]], previous[["day", "actual"]])
            for metric in ("when", "which", "joint"):
                delta = (e[metric] - previous[metric]).dropna()
                low, high = interval(delta, e.day, d.out.config["research"])
                contrasts.append(
                    dict(model=name, metric=metric, delta=delta.mean(), low=low, high=high)
                )
        previous = e
    d.out.write("identities", summaries)
    d.out.write("contrasts", contrasts)
    d.finish()


if __name__ == "__main__":
    main()
