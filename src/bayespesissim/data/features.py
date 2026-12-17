"""Data utilities for features."""
import pandas as pd
import numpy as np
from bayespesissim.config import matches, FEATURES as FEATURE_DIR, REPLAY as REPLAY_DIR
from bayespesissim.data.appearances import HALF_KEYS


def build():
    """Derive the next analysis table while retaining source identifiers."""
    fixtures_by_id = matches()
    q = pd.read_csv(REPLAY_DIR / "quality.csv").query("year>=2021 and period<3")
    pa = pd.read_csv(FEATURE_DIR / "pa.csv").merge(
        q[HALF_KEYS + ["movement_screen", "strict_screen", "end"]], on=HALF_KEYS, validate="m:1"
    )
    pa = pa[pa.ann & (pa.outs < 3)].copy()
    pa["state"] = 4 * pa.outs + pa.occ
    pa["next"] = pa.groupby(HALF_KEYS).state.shift(-1).fillna(12).astype(int)
    # Winning turns are right censored. Do not treat a walkoff as an ordinary end.
    pa["usable"] = ~((pa.next == 12) & (pa.end == "winning_turn"))
    pa["year"] = pa.game_id.map(fixtures_by_id.year)
    pa["home"] = pa.offense.eq(pa.game_id.map(fixtures_by_id.raw_home))
    pa["team"] = np.where(
        pa.home, pa.game_id.map(fixtures_by_id.home), pa.game_id.map(fixtures_by_id.away)
    )
    pa["opp"] = np.where(
        pa.home, pa.game_id.map(fixtures_by_id.away), pa.game_id.map(fixtures_by_id.home)
    )
    pa["success"] = (
        (pa.runs > 0) | ((pa.next < 12) & (pa.next % 4 > pa.occ) & (pa.made == 0))
    ).astype(int)
    pa["outcome"] = pa.runs * 13 + pa.next
    pa.to_parquet(FEATURE_DIR / "train.parquet")
    b = pd.read_csv(FEATURE_DIR / "slot_changes.csv").query("within").copy()
    c = pd.read_csv(REPLAY_DIR / "changes.csv")
    changes = {k: g.sequence.values for k, g in c.groupby(["game_id", "team"])}
    b["sub"] = [
        any(a.prev_seq < s <= a.sequence for s in changes.get((a.game_id, a.offense), []))
        for a in b.itertuples()
    ]
    b["occupied"] = b[["first_before", "second_before", "third_before"]].notna().any(axis=1)
    b.groupby(["sub", "occupied", "gap"]).size().to_csv(FEATURE_DIR / "order_causes.csv")
    print(b.groupby(["sub", "occupied"]).size())
    print(pa.groupby("year").success.agg(["size", "mean"]))
    return pa
