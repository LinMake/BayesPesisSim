"""Explain the contribution of rare, previously unseen transitions to event loss."""
import numpy as np
import pandas as pd
from bayespesissim.config import OUTPUT
from .archive import completed
from .common import Snapshot
from .horizon import YEARS, distribution, extended, groups


def main():
    out = Snapshot("support")
    a = extended(out, completed(OUTPUT / "research", "appearances"))
    a = a[a.usable]
    rows = []
    for year in out.config["research"]["evaluation_years"]:
        test = a[a.year == year]
        train = a[a.year < year]
        recent = train[train.year >= 2021]
        control = distribution(recent, recent)
        label = (groups(test), test.s, test.runs, test.t)
        h = control[label]
        for branch in ["population", "roles"]:
            for first in YEARS:
                longer = train[train.year >= first]
                new = (
                    distribution(longer, recent)
                    if branch == "population"
                    else distribution(recent, longer)
                )
                q = new[label]
                for part, take in [("all", h >= 0), ("known", h > 0), ("unseen", h == 0)]:
                    for floor in [1e-10, 1e-6, 1e-4]:
                        gain = np.log(np.maximum(q[take], floor)) - np.log(
                            np.maximum(h[take], floor)
                        )
                        rows.append(
                            dict(
                                year=year,
                                branch=branch,
                                first=first,
                                part=part,
                                floor=floor,
                                n=take.sum(),
                                impossible=(q[take] == 0).sum(),
                                gain=gain.sum(),
                            )
                        )
    raw = pd.DataFrame(rows)
    out.write("breakdown", raw)
    total = (
        raw.groupby(["branch", "first", "floor", "part"])[["n", "impossible", "gain"]]
        .sum()
        .reset_index()
    )
    total["per_event"] = total.gain / total.n
    out.write("support", total)
    out.finish(
        "Positive gain means lower event log loss than H00. Floors are diagnostic sensitivity calculations on assigned probabilities, without renormalization. No fixtures or forecasts changed."
    )


if __name__ == "__main__":
    main()
