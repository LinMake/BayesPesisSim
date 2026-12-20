"""Check point advances from first to second before choosing a probability model."""
import numpy as np
import pandas as pd

from bayespesissim.config import AUDIT, REPLAY, MODEL
from bayespesissim.data.appearances import HALF_KEYS
from .common import Snapshot


def labels(out, base=1):
    """Match the credited runner to the player on the selected base at the start."""
    before = {1: "first_before", 2: "second_before", 3: "third_before"}[base]
    keys = HALF_KEYS + ["appearance"]
    s = pd.read_parquet(out.source(MODEL / "states.parquet"))
    s = s[s.usable & s["mask"].eq(1 << (base - 1))].copy()
    s = s.drop(columns="success")
    paths = sorted((REPLAY / "plays").glob("*.parquet"))
    plays = pd.concat(
        [
            pd.read_parquet(
                out.source(p),
                columns=keys
                + ["sequence", before, "second_after", "third_after", "batter", "kind"],
            )
            for p in paths
        ],
        ignore_index=True,
    )
    plays = plays[plays.period < 3].copy()
    if plays.duplicated(["game_id", "sequence"]).any():
        raise ValueError("Nonunique event groups")
    events = pd.read_parquet(out.source(AUDIT / "events.parquet")).rename(
        columns={"gid": "game_id", "seq": "sequence"}
    )
    events = events[(events.point == base) & (events.period < 3) & (events.action != "osc")].copy()
    if not (events.success + events.fail == 1).all():
        raise ValueError("Ambiguous advance coding")
    # Use the first snapshot, including empty bases. groupby.first would skip missing IDs.
    initial = plays.drop_duplicates(keys)[keys + [before]].rename(columns={before: "runner"})
    s = s.merge(initial, on=keys, validate="1:1", how="left")
    if s.runner.isna().any():
        raise ValueError("Unidentified starting runner")
    joined = plays.merge(
        events[["game_id", "sequence", "action", "success", "actor", "b", "run"]],
        on=["game_id", "sequence"],
        how="left",
        validate="1:m",
    )
    joined = joined.merge(s[keys + ["runner"]], on=keys, how="inner", validate="m:1")
    if joined.loc[joined.b.notna()].eval("b!=batter").any():
        raise ValueError("Batter mismatch at event join")
    joined["identity_error"] = joined.success.notna() & joined.actor.ne(joined.runner)
    joined["advanced"] = ((base == 1) & joined.runner.eq(joined.second_after)) | joined.runner.eq(
        joined.third_after
    )
    if base == 3:
        joined["advanced"] = joined.runner.eq(joined.actor) & joined.run.eq(1)
    joined["pickoff"] = joined.action.eq("paloi kärpäsenä")
    grouped = joined.groupby(keys).agg(
        tags=("success", "count"),
        credit=("success", "max"),
        identity_error=("identity_error", "max"),
        advanced=("advanced", "max"),
        pickoff=("pickoff", "max"),
    )
    s = s.merge(grouped, on=keys, how="left", validate="1:1")
    s["proxy"] = (s.runs > 0) | ((s.t & (6 if base == 1 else 4)) > 0)
    if base == 3:
        s["proxy"] = s.runs > 0
    # Never label an unrecorded attempt as a failure. Preserve this third category
    # when conditioning the existing transition simulator on the recorded outcome.
    s["confirmed"] = (s.tags == 1) & ~s.identity_error & ~s.pickoff
    s["label"] = np.where(s.confirmed, s.credit, 2).astype(int)
    s["proxy_disagreement"] = s.confirmed & (s.credit != s.proxy)
    s["multiple"] = s.tags > 1
    s["missing"] = s.tags == 0
    return s


def main():
    out = Snapshot("opportunity")
    s = labels(out)
    s.to_parquet(out.folder / "opportunities.parquet", index=False)
    for name in ["year", "outs", "slot"]:
        report = s.groupby(name).agg(
            appearances=("game_id", "size"),
            games=("game_id", "nunique"),
            confirmed=("confirmed", "sum"),
            missing=("missing", "sum"),
            multiple=("multiple", "sum"),
            runner_mismatch=("identity_error", "sum"),
            pickoff=("pickoff", "sum"),
            proxy_disagreement=("proxy_disagreement", "sum"),
        )
        report["success_rate"] = s[s.confirmed].groupby(name).credit.mean()
        out.write(name, report.reset_index())
    out.write(
        "review",
        s.loc[
            ~s.confirmed | s.proxy_disagreement,
            HALF_KEYS
            + [
                "appearance",
                "runner",
                "tags",
                "credit",
                "identity_error",
                "advanced",
                "proxy",
                "pickoff",
            ],
        ],
    )
    out.finish(
        f"""# First-to-second opportunity audit

{len(s)} usable appearances starting with only first occupied.
{s.confirmed.sum()} had one tagged outcome with the original runner and no pickoff.
{s.proxy_disagreement.sum()} of those disagree with a proxy based on scoring or leaving second or third occupied.
Only confirmed cases enter conditional skill estimation. Preserve the rest in the simulation.
No inference of unrecorded intent. Inspect the distribution by outs and year before fitting.
"""
    )


if __name__ == "__main__":
    main()
