"""Mass accounting for a supplied joint (runs, destination) kernel per origin."""
import argparse

import numpy as np
import pandas as pd

from .reply_destinations import _integers

STAGES = ("empirical", "pooled", "contextual", "sampled")
ITEMS = np.arange(125)
DEST = ITEMS % 25
RUNS = ITEMS // 25


def reweight(probability, factors):
    """Normalize once after multiplying by caller-supplied nonnegative factors."""
    p, w = np.asarray(probability, float), np.asarray(factors, float)
    for v in (p, w):
        if v.shape != (125,) or not np.isfinite(v).all() or (v < 0).any():
            raise ValueError("Invalid 125-bin vector")
    if abs(p.sum() - 1) > 1e-12:
        raise ValueError("Unnormalized proposal")
    mass = p * w
    if not np.isfinite(mass.sum()) or mass.sum() <= 0:
        raise ValueError("No finite accepted mass")
    return mass / mass.sum()


def attribute(weights):
    """Report each stage and successive changes without imputing missing stages."""
    d = weights.copy()
    for col in ["s", "item", "allowed"]:
        d[col] = _integers(d[col], 0)
    if d.empty or not d.s.isin([17, 23]).all() or not d.allowed.isin([0, 1]).all():
        raise ValueError("Invalid origin or support")
    rows = []
    for s, group in d.groupby("s"):
        g = group.sort_values("item")
        if not np.array_equal(g["item"].to_numpy(), ITEMS):
            raise ValueError("Require one row per item 0..124")
        allowed = g.allowed.to_numpy(bool)
        if (allowed & (DEST < 16)).any():
            raise ValueError("Support permits outs to decrease")
        previous = None
        for stage in STAGES:
            p = None
            status, total = "missing", np.nan
            if stage in g and g[stage].notna().any():
                v = pd.to_numeric(g[stage], errors="raise").to_numpy(float)
                if not np.isfinite(v).all() or (v < 0).any() or v[~allowed].any():
                    raise ValueError(f"Invalid or unsupported mass in {stage}")
                total = v.sum()
                if not np.isfinite(total):
                    raise ValueError("Nonfinite total")
                if stage in ("empirical", "sampled"):
                    if not np.array_equal(v, v.round()):
                        raise ValueError("Expected integer counts")
                    status = "zero_support"
                    if total:
                        p = v / total
                elif abs(total - 1) <= 1e-12:
                    p = v
                else:
                    raise ValueError("Unnormalized probability stage")
            if p is not None:
                if previous is not None and stage in ("contextual", "sampled"):
                    if (p[previous == 0] > 0).any():
                        raise ValueError("New mass outside proposal support")
                status = "available"
            for band, mask in [("all", RUNS >= 0), ("scoreless", RUNS == 0), ("scoring", RUNS > 0)]:
                row = dict(s=s, stage=stage, band=band, status=status, total=total)
                for name, select in [("mass", mask), ("empty", mask & (DEST == 16)),
                                     ("other_live", mask & (DEST != 16) & (DEST != 24)),
                                     ("terminal", mask & (DEST == 24))]:
                    row[name] = p[select].sum() if p is not None else np.nan
                if p is not None and abs(row["empty"] + row["other_live"] +
                                         row["terminal"] - row["mass"]) > 1e-12:
                    raise ArithmeticError("Lost probability")
                live = row["empty"] + row["other_live"]
                row["empty_given_live"] = row["empty"]/live if live > 0 else np.nan
                row["empty_given_band"] = row["empty"]/row["mass"] if row["mass"] > 0 else np.nan
                row["delta_empty"] = (row["empty"] - previous[mask & (DEST == 16)].sum()
                                      if previous is not None else np.nan)
                rows.append(row)
            previous = p
    return pd.DataFrame(rows)


def walkthrough():
    """Use the repository kernel on synthetic observations with all states supported."""
    from bayespesissim.simulation.transitions import kernel

    train = pd.DataFrame(dict(s=list(range(24)) + [17, 17, 17, 23],
                              runs=[0]*27 + [1], t=[24]*24 + [16, 19, 19, 16]))
    matrix = kernel(train)
    parts = []
    for s in [17, 23]:
        counts = np.bincount((train.runs*25 + train.t)[train.s == s], minlength=125)
        common = matrix[s].ravel()
        # A synthetic role with one extra terminal count, then a toy acceptance tilt.
        pooled = (120*common + (ITEMS == 24))/121
        adjusted = reweight(pooled, np.where(DEST == 16, .5, 1.))
        cdf = adjusted.cumsum()
        cdf[-1] = 1.
        samples = np.searchsorted(cdf, (np.arange(1000)+.5)/1000, side="right")
        parts.append(pd.DataFrame(dict(s=s, item=ITEMS, allowed=(common > 0).astype(int),
                                       empirical=counts, pooled=pooled, contextual=adjusted,
                                       sampled=np.bincount(samples, minlength=125))))
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights")
    source.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    print(attribute(walkthrough() if args.demo else pd.read_csv(args.weights))
          .to_csv(index=False), end="")
