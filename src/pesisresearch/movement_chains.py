"""Feed runner identity estimates forward through each half-inning and score the drift.

Rows are regulation appearances keyed by game_id, period, inning, turn and appearance with
year, s, item, src1-3 and valid (the movement rows export). State s = 8 * outs + occupancy
mask, item = 25 * runs + t and t=24 ends the half. Source codes per destination base are
0 empty, 1-3 the pre-play base, 4 the batter and -1 unresolved.

Batters are identified by their appearance number, unique within a half. Three paths run
side by side and every one clears at the half boundary:

* truth applies the observed source labels of valid rows only;
* sampled sees only the accepted (s, item) sequence and its own previous estimates. It draws a
  complete joint assignment from the lookup with a half-specific seed and falls back to
  conservative next_owners for a missing key;
* next_owners is conservative tracking throughout.

Scoring conditions on the accepted items, so it is diagnostic only: see
docs/studies/runner-chains.md.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

HALF = ["game_id", "period", "inning", "turn"]
KEYS = HALF + ["appearance"]
SOURCES = ["src1", "src2", "src3"]
COLUMNS = KEYS + ["year", "s", "item", *SOURCES, "valid"]
METHODS = ["sampled", "next_owners"]
YEARS = (2023, 2024, 2025, 2026)
SEED = 42
MIN_SUPPORT = 5
DEPTH_CAP = 5
UNKNOWN, EMPTY = -1, -2
KNOWN = np.array([1, 2, 3], np.int64)
RECORDS = KEYS + ["year", "s", "item", "base", "depth", "truth", *METHODS, "covered"]
EXCLUSIONS = KEYS + ["year", "base", "reason"]
STEPS = KEYS + ["year", "s", "item", "covered", "status"]


def order(rows):
    """Sort by the appearance keys. Missing, non-integer, negative or duplicate keys raise."""
    missing = set(COLUMNS) - set(rows.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}")
    raw = rows[KEYS]
    if raw.isna().any(axis=None):
        raise ValueError("Missing appearance keys")
    keys = raw.astype(np.int64)
    if (keys.to_numpy() != raw.to_numpy(np.float64)).any() or (keys < 0).any(axis=None):
        raise ValueError("Appearance keys must be non-negative integers")
    dup = keys.duplicated(keep=False)
    if dup.any():
        raise ValueError(f"Duplicate appearance keys in {int(dup.sum())} rows")
    out = rows.assign(**{k: keys[k] for k in KEYS})
    return out.sort_values(KEYS, kind="mergesort").reset_index(drop=True)


def half_seed(seed, game_id, period, inning, turn):
    """Deterministic per-half generator, independent of which other halves are present."""
    return np.random.default_rng(np.random.SeedSequence([seed, game_id, period, inning, turn]))


def problem(s, item, codes):
    """Why source codes cannot describe (s, item), or an empty string."""
    mask, t = s % 8, item % 25
    if t == 24:
        return "" if not any(codes) else "terminal"
    for b, c in enumerate(codes):
        if c < -1 or c > 4:
            return "code"
        if bool(t & (1 << b)) != (c != 0):
            return "occupancy"
        if 1 <= c <= 3 and not mask & (1 << (c - 1)):
            return "empty source"
    known = [c for c in codes if c > 0]
    return "duplicate" if len(set(known)) < len(known) else ""


def conservative(s, item, owners_fn):
    """next_owners as source codes: 12 on an occupied destination becomes -1."""
    result = owners_fn(s % 8, item, 4, KNOWN, np.empty(3, np.int64))
    t = item % 25
    return [
        0 if t == 24 or not t & (1 << b) else (-1 if result[b] == 12 else int(result[b]))
        for b in range(3)
    ]


def draw(entry, u):
    """Right-sided inverse CDF over complete joint assignments."""
    sources, cdf = entry
    k = min(int(np.searchsorted(cdf, u, side="right")), len(cdf) - 1)
    return [int(c) for c in sources[k]]


def move(owners, codes, batter):
    return [
        EMPTY if c == 0 else batter if c == 4 else UNKNOWN if c < 0 else owners[c - 1]
        for c in codes
    ]


def occupied(item):
    t = int(item) % 25
    return [b for b in range(3) if t < 24 and t & (1 << b)]


def half(group, lookup, seed, owners_fn):
    """Track one half. Returns record, exclusion and step dicts."""
    key = [int(group[k].iloc[0]) for k in HALF]
    years = group.year.unique()
    if len(years) != 1:
        raise ValueError(f"Half {key} spans years {sorted(years)}")
    year = int(years[0])
    rng = half_seed(seed, *key)
    truth, why = [EMPTY] * 3, [""] * 3
    est, cons = [EMPTY] * 3, [EMPTY] * 3
    previous, last, broken = 0, None, ""
    records, exclusions, steps = [], [], []
    has_reason = "reason" in group
    for row in group.itertuples(index=False):
        # One draw per appearance keeps every later draw aligned whatever happens before.
        u = rng.random()
        ids = dict(zip(HALF, key), appearance=int(row.appearance), year=year)
        s, item = row.s, row.item
        usable = pd.notna(s) and pd.notna(item) and float(s) == int(s) and float(item) == int(item)
        if usable:
            s, item = int(s), int(item)
            usable = 0 <= s < 24 and 0 <= item < 125 and item % 25 <= 24
        if not broken:
            if not usable:
                broken = "bad_state"
            elif last is not None and row.appearance != last + 1:
                broken = "gap"
            elif previous == 24:
                broken = "after_terminal"
            elif s != previous:
                broken = "start" if last is None else "discontinuity"
        if broken:
            # Censor the rest of the half. The next half is the documented reset.
            for b in occupied(item) if usable else [-1]:
                exclusions.append(dict(ids, base=b + 1, reason=broken))
            steps.append(dict(ids, s=s, item=item, covered=False, status=broken))
            continue
        batter = int(row.appearance)
        entry = lookup.get((s, item))
        if entry is not None:
            codes = draw(entry, u)
            bad = problem(s, item, codes)
            if bad:
                raise ValueError(f"Lookup assignment {codes} for {(s, item)}: {bad}")
        else:
            codes = conservative(s, item, owners_fn)
        est = move(est, codes, batter)
        cons = move(cons, conservative(s, item, owners_fn), batter)
        origin = ""
        if bool(row.valid):
            labels = [getattr(row, c) for c in SOURCES]
            if any(pd.isna(c) for c in labels):
                raise ValueError(f"Missing labels in valid row {ids}")
            labels = [int(c) for c in labels]
            bad = problem(s, item, labels)
            origin = f"malformed:{bad}" if bad else ""
        else:
            origin = f"invalid:{row.reason}" if has_reason else "invalid"
        if origin:
            truth = [UNKNOWN if b in occupied(item) else EMPTY for b in range(3)]
            why = [origin] * 3
        else:
            why = [why[c - 1] if 1 <= c <= 3 else ("unresolved" if c < 0 else "") for c in labels]
            truth = move(truth, labels, batter)
        for b in occupied(item):
            if truth[b] == UNKNOWN:
                exclusions.append(dict(ids, base=b + 1, reason=why[b]))
                continue
            records.append(
                dict(
                    ids,
                    s=s,
                    item=item,
                    base=b + 1,
                    depth=batter - truth[b],
                    truth=truth[b],
                    sampled=est[b],
                    next_owners=cons[b],
                    covered=entry is not None,
                )
            )
        steps.append(dict(ids, s=s, item=item, covered=entry is not None, status="tracked"))
        previous, last = item % 25, batter
    return records, exclusions, steps


def track(rows, lookup, seed=SEED, owners_fn=None):
    """Run the three paths over every half.

    Returns records (one per occupied destination with traceable truth; tokens are
    appearance numbers, -1 unknown; depth is appearances since the true runner batted),
    exclusions (keys, year, base, reason; base 0 when the row has no usable state) and
    steps (one per row: covered by the lookup and status tracked or the break reason).
    """
    if owners_fn is None:
        from .conditional import next_owners as owners_fn
    rows = order(rows)
    records, exclusions, steps = [], [], []
    for _, group in rows.groupby(HALF, sort=True):
        r, e, s = half(group, lookup, seed, owners_fn)
        records += r
        exclusions += e
        steps += s
    return (
        pd.DataFrame(records, columns=RECORDS),
        pd.DataFrame(exclusions, columns=EXCLUSIONS),
        pd.DataFrame(steps, columns=STEPS),
    )


def summarize(records):
    """Known, correct, confidently wrong and unknown by year, method, base and depth.

    Margins use base or depth "all". Depth f"{DEPTH_CAP}+" pools longer chains. The eligible
    denominator only holds traceable truth, so unknown truth is never scored, and an unknown
    estimate is never correct.
    """
    columns = ["year", "method", "base", "depth", "eligible", "known", "correct", "wrong"]
    parts = []
    depth = np.where(
        records.depth >= DEPTH_CAP, f"{DEPTH_CAP}+", records.depth.astype(str)
    )
    for method in METHODS:
        pred = records[method].to_numpy()
        known = pred >= 0
        frame = pd.DataFrame(
            dict(
                year=records.year.to_numpy(),
                method=method,
                base=records.base.astype(str).to_numpy(),
                depth=depth,
                known=known,
                correct=known & (pred == records.truth.to_numpy()),
            )
        )
        frame["wrong"] = frame.known & ~frame.correct
        for b in (False, True):
            for d in (False, True):
                g = frame.assign(**{k: "all" for k, on in (("base", b), ("depth", d)) if on})
                parts.append(
                    g.groupby(["year", "method", "base", "depth"])
                    .agg(
                        eligible=("known", "size"),
                        known=("known", "sum"),
                        correct=("correct", "sum"),
                        wrong=("wrong", "sum"),
                    )
                    .reset_index()
                )
    table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    table = table.reindex(columns=columns)
    n = table.eligible.astype(np.float64)
    table["unknown"] = table.eligible - table.known
    table["coverage"] = table.known / n
    table["correct_rate"] = table.correct / n
    table["wrong_rate"] = table.wrong / n
    table["accuracy"] = table.correct / table.known.astype(np.float64).where(table.known > 0)
    return table.sort_values(["year", "method", "base", "depth"]).reset_index(drop=True)


def evaluate(rows, years=YEARS, seed=SEED, min_support=MIN_SUPPORT, fit=None, owners_fn=None):
    """Fit a lookup strictly before each year and track that year's halves."""
    if fit is None:
        # Sibling estimate module, imported only when the CLI runs.
        from .movement_model import fit_lookup as fit
    summary, exclusions, steps = [], [], []
    for year in years:
        lookup = fit(rows, year, min_support)
        rec, exc, st = track(rows[rows.year == year], lookup, seed, owners_fn)
        summary.append(summarize(rec).assign(keys=len(lookup)))
        exclusions.append(exc.groupby(["year", "base", "reason"]).size().rename("n"))
        steps.append(
            st.assign(halves=st[HALF].apply(tuple, axis=1))
            .groupby(["year", "status"])
            .agg(rows=("covered", "size"), covered=("covered", "sum"), halves=("halves", "nunique"))
        )
    return (
        pd.concat(summary, ignore_index=True),
        pd.concat(exclusions).reset_index(),
        pd.concat(steps).reset_index(),
    )


def read(path):
    path = Path(path)
    rows = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = set(COLUMNS) - set(rows.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}")
    return rows.reset_index(drop=True)


def main(argv=None):
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rows", help="Exported movement rows (.parquet or .csv)")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--min-support", type=int, default=MIN_SUPPORT)
    parser.add_argument("--years", type=int, nargs="+", default=list(YEARS))
    args = parser.parse_args(argv)
    rows = read(args.rows)
    summary, exclusions, steps = evaluate(rows, args.years, args.seed, args.min_support)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "chains.csv", index=False)
    exclusions.to_csv(out / "exclusions.csv", index=False)
    steps.to_csv(out / "steps.csv", index=False)
    print(f"Conditioned on accepted items (diagnostic only). seed={args.seed}")
    cols = ["year", "method", "base", "eligible", "known", "correct", "wrong", "unknown"]
    print(summary[summary.depth.eq("all")][cols + ["accuracy"]].round(4).to_string(index=False))
    print(exclusions.groupby(["year", "reason"]).n.sum().to_string())
    print(steps.to_string(index=False))


if __name__ == "__main__":
    main()
