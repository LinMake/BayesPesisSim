"""Empirical joint runner assignments and their chronological validation.

A transition is a regulation appearance (s, item). State s = 8 * outs + occupancy mask
(first=1, second=2, third=4). Item = 25 * runs + t, where t=24 ends the half. For each
destination base 1-3 the source code is 0 empty, 1-3 the pre-play base, 4 the batter and
-1 unresolved. The lookup counts complete joint assignments in valid rows strictly before
the forecast year. A key needs MIN_SUPPORT such rows, otherwise it is left out and the engine
keeps the conservative conditional.next_owners fallback. There is no smoothing: only observed
legal assignments receive mass.

A verified kunnari (optional int column `kunnari`, 0 or 1, missing column => 0) lets the batter
score and stay on third, so that run needs no departed participant. Evidence is checked per
row before any deduplication and never enters the (s, item) key.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

MIN_SUPPORT = 5
YEARS = (2023, 2024, 2025, 2026)
SOURCES = ["src1", "src2", "src3"]
COLUMNS = ["year", "game_id", "s", "item", *SOURCES, "valid"]
DISPUTED = ("unaligned", "contradicted")
EVALUATION = "oracle pre-play identities, one appearance at a time (not whole-half tracking)"


def reason(s, item, sources, kunnari=0):
    """Return why a labelled transition is impossible, or an empty string.

    Unresolved sources (-1) must sit on an occupied destination and are otherwise unchecked.
    kunnari is the number of verified batter kunnari runs (0 or 1). It is allowed only on a
    non-terminal play with the batter on third (src3 == 4) and runs >= 1, where the batter is
    a survivor who also scored. Accounting: survivors + runs + added outs <= participants +
    kunnari. A row failing only for want of that evidence is "unverified kunnari".
    """
    s, item = int(s), int(item)
    codes = [int(c) for c in sources]
    if not 0 <= s < 24 or not 0 <= item < 125:
        return "state"
    if any(c < -1 or c > 4 for c in codes):
        return "code"
    if kunnari not in (0, 1):
        return "kunnari"
    kunnari = int(kunnari)
    mask, t, runs = s % 8, item % 25, item // 25
    batter_scores = t != 24 and codes[2] == 4 and runs >= 1
    if kunnari and not batter_scores:
        return "kunnari"
    participants = 1 + bin(mask).count("1")
    if t == 24:
        if any(codes):
            return "terminal"
        return "runs" if runs > participants else ""
    if t // 8 < s // 8:
        return "outs"
    for b, c in enumerate(codes):
        if bool(t & (1 << b)) != (c != 0):
            return "occupancy"
        if 1 <= c <= 3 and not mask & (1 << (c - 1)):
            return "empty source"
        if 1 <= c <= 3 and c > b + 1:
            return "backwards"
    known = [c for c in codes if c > 0]
    if len(set(known)) < len(known):
        return "duplicate"
    # The batter is behind every runner. Survivors keep their order.
    rank = [0 if c == 4 else c for c in codes if c > 0]
    if rank != sorted(rank):
        return "passing"
    excess = bin(t & 7).count("1") + runs + t // 8 - s // 8 - participants
    if excess > kunnari:
        return "unverified kunnari" if excess == 1 and batter_scores else "conservation"
    return ""


def kunnari_runs(rows):
    """Verified kunnari count per row as float (NaN kept). Missing column => 0."""
    if "kunnari" not in rows.columns:
        return pd.Series(0.0, index=rows.index)
    return rows.kunnari.astype(np.float64)


def evidence(rows):
    """Evidence label per row: the `evidence` column, else kunnari/none from `kunnari`."""
    if "evidence" in rows.columns:
        return rows.evidence.fillna("none").astype(str)
    return pd.Series(np.where(kunnari_runs(rows).eq(1), "kunnari", "none"), index=rows.index)


def audit(rows):
    """Label each row: invalid, unresolved, malformed:<reason> or complete.

    Each valid row is checked with its own kunnari evidence before identical labels are
    pooled. When the `evidence` column exists, kunnari == 1 must coincide with
    evidence == "kunnari", otherwise the row is malformed:kunnari.
    """
    missing = set(COLUMNS) - set(rows.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}")
    valid = rows.valid.astype(bool).to_numpy()
    keys = rows[["s", "item", *SOURCES]][valid]
    counted = kunnari_runs(rows)[valid]
    if keys.isna().any(axis=None) or counted.isna().any():
        raise ValueError("Missing labels in valid rows")
    agree = np.ones(len(keys), bool)
    if "evidence" in rows.columns:
        agree = (evidence(rows)[valid].eq("kunnari") == counted.eq(1)).to_numpy()
    labels = list(keys.astype(np.int64).itertuples(index=False, name=None))
    checked = list(zip(labels, counted.tolist(), agree.tolist()))
    why = {
        c: reason(c[0][0], c[0][1], c[0][2:], c[1]) if c[2] else "kunnari" for c in set(checked)
    }
    status = np.full(len(rows), "invalid", dtype=object)
    status[valid] = [
        f"malformed:{why[c]}" if why[c] else ("unresolved" if -1 in c[0][2:] else "complete")
        for c in checked
    ]
    return pd.Series(status, index=rows.index)


def training(rows, year):
    """Valid complete rows strictly before year. Malformed valid training rows raise.

    Rows are audited one by one with their own evidence; callers group the result by
    (s, item, src1..src3) only afterwards.
    """
    past = rows[rows.year < year]
    status = audit(past)
    bad = status.str.startswith("malformed")
    if bad.any():
        raise ValueError(f"Malformed valid rows: {status[bad].value_counts().to_dict()}")
    return past[status.eq("complete")]


def fit_lookup(rows, year, min_support=MIN_SUPPORT):
    """Map (s, item) to (sources (K,3) int8, cdf (K,) float64) from rows before year.

    Assignments are ordered by descending count, then lexicographically by source codes.
    """
    if min_support < 1:
        raise ValueError("min_support must be positive")
    past = training(rows, year)
    counts = past.groupby(["s", "item", *SOURCES]).size().rename("n").reset_index()
    counts = counts.sort_values(
        ["s", "item", "n", *SOURCES], ascending=[True, True, False, True, True, True]
    )
    lookup = {}
    for (s, item), group in counts.groupby(["s", "item"], sort=True):
        n = group.n.to_numpy(np.float64)
        if n.sum() < min_support:
            continue
        cdf = np.cumsum(n) / n.sum()
        cdf[-1] = 1.0
        lookup[(int(s), int(item))] = (group[SOURCES].to_numpy(np.int8), cdf)
    return lookup


def diagnostics(rows, year, min_support=MIN_SUPPORT):
    """Training and held-out support for every key that occurs in any row.

    Status is supported, sparse (fewer than min_support complete training rows) or unseen.
    Under-support is separate from evidence: train_kunnari counts complete training rows with
    a verified kunnari, train_evidence invalid training rows whose evidence is unaligned or
    contradicted.
    """
    status = audit(rows)
    frame = rows[["year", "s", "item"]].assign(
        status=status.to_numpy(),
        kunnari=kunnari_runs(rows).eq(1).to_numpy(),
        disputed=evidence(rows).isin(DISPUTED).to_numpy(),
    )
    past = frame[frame.year < year]
    future = frame[(frame.year == year) & frame.status.eq("complete")]
    keys = ["s", "item"]
    table = (
        past.groupby(keys).status.value_counts().unstack(fill_value=0)
        .reindex(columns=["complete", "unresolved", "invalid"], fill_value=0)
    )
    counted = training(rows, year)[keys + SOURCES].drop_duplicates().groupby(keys).size()
    table["assignments"] = counted.reindex(table.index, fill_value=0)
    table = table.rename(columns=dict(complete="train", unresolved="train_unresolved"))
    table = table.rename(columns=dict(invalid="train_invalid"))
    complete = past[past.status.eq("complete")].groupby(keys).kunnari.sum()
    table["train_kunnari"] = complete.reindex(table.index, fill_value=0)
    disputed = past[past.status.eq("invalid")].groupby(keys).disputed.sum()
    table["train_evidence"] = disputed.reindex(table.index, fill_value=0)
    every = frame[keys].drop_duplicates().set_index(keys).index
    table = table.reindex(every.union(table.index), fill_value=0).fillna(0).astype(np.int64)
    table["test"] = future.groupby(keys).size().reindex(table.index, fill_value=0)
    table.columns.name = None
    table["status"] = np.where(
        table.train >= min_support, "supported", np.where(table.train > 0, "sparse", "unseen")
    )
    return table.reset_index().sort_values(keys).reset_index(drop=True).assign(year=year)


def score(lookup, frame):
    """Score each observed joint assignment against the lookup.

    Brier sums squared errors over the whole outcome space, so an observed assignment
    outside the support (supported=False) contributes 1 for itself. Missing keys are
    abstentions with covered=False and NaN scores. Per-base Brier uses the marginal code
    distribution at that destination. pred1-3 is the most frequent joint assignment.
    """
    out = []
    for s, item, *obs in frame[["s", "item", *SOURCES]].itertuples(index=False):
        entry = lookup.get((int(s), int(item)))
        row = dict(covered=entry is not None)
        if entry is None:
            row.update(p_joint=np.nan, brier_joint=np.nan, supported=False)
            for b in range(3):
                row.update({f"pred{b + 1}": -1, f"p{b + 1}": np.nan, f"brier{b + 1}": np.nan})
            out.append(row)
            continue
        sources, cdf = entry
        p = np.diff(cdf, prepend=0.0)
        hit = (sources == np.array(obs, np.int8)).all(axis=1)
        row.update(
            p_joint=p[hit].sum(),
            brier_joint=((p - hit) ** 2).sum() + (not hit.any()),
            supported=bool(hit.any()),
        )
        for b in range(3):
            codes = np.arange(-1, 5)
            marginal = np.array([p[sources[:, b] == c].sum() for c in codes])
            y = codes == obs[b]
            row.update(
                {
                    f"pred{b + 1}": int(sources[0, b]),
                    f"p{b + 1}": marginal[y].sum(),
                    f"brier{b + 1}": ((marginal - y) ** 2).sum(),
                }
            )
        out.append(row)
    columns = ["covered", "p_joint", "brier_joint", "supported"]
    columns += [f"{k}{b}" for b in (1, 2, 3) for k in ("pred", "p", "brier")]
    return pd.DataFrame(out, index=frame.index, columns=columns)


def conservative(frame, owners_fn=None):
    """Translate next_owners into source codes with oracle pre-play identities.

    Pre-play runners carry their base number and the batter slot 4. Unknown (12) on an
    occupied destination becomes -1 (abstain). Empty destinations are 0 by construction.
    """
    if owners_fn is None:
        from .conditional import next_owners as owners_fn
    known = np.array([1, 2, 3], np.int64)
    result = np.empty(3, np.int64)
    preds = []
    for s, item in frame[["s", "item"]].itertuples(index=False):
        codes = owners_fn(int(s) % 8, int(item), 4, known, result).copy()
        t = int(item) % 25
        occupied = np.array([t < 24 and bool(t & (1 << b)) for b in range(3)])
        preds.append(np.where(occupied, np.where(codes == 12, -1, codes), 0))
    preds = np.array(preds, np.int64).reshape(-1, 3)
    return pd.DataFrame(preds, columns=["pred1", "pred2", "pred3"], index=frame.index)


def summarize(frame, preds, scores=None):
    """Counts by destination base and joint. Abstentions are never counted as wrong.

    Eligible bases are occupied destinations. Joint rows have at least one occupied
    destination. Brier needs a distribution: lookup scores where covered, otherwise a point
    mass on a fully identified prediction (0 if right, 2 if wrong).
    """
    obs = frame[SOURCES].to_numpy()
    pred = preds[["pred1", "pred2", "pred3"]].to_numpy()
    eligible = obs > 0
    out = []
    for b in range(4):
        if b < 3:
            elig = eligible[:, b]
            ident = elig & (pred[:, b] >= 0)
            right = ident & (pred[:, b] == obs[:, b])
            point = np.where(right, 0.0, 2.0)
            column = f"brier{b + 1}"
        else:
            elig = eligible.any(axis=1)
            ident = elig & ~((pred < 0) & eligible).any(axis=1)
            right = ident & (pred == obs).all(axis=1)
            point = np.where(right, 0.0, 2.0)
            column = "brier_joint"
        brier = np.where(ident, point, np.nan)
        if scores is not None:
            covered = scores.covered.to_numpy(bool) & elig
            brier = np.where(covered, scores[column].to_numpy(np.float64), brier)
        brier = brier[elig].astype(np.float64)
        n, k, c = int(elig.sum()), int(ident.sum()), int(right.sum())
        out.append(
            dict(
                base=str(b + 1) if b < 3 else "joint",
                eligible=n,
                identified=k,
                abstained=n - k,
                correct=c,
                wrong=k - c,
                coverage=k / n if n else np.nan,
                accuracy=c / k if k else np.nan,
                correct_rate=c / n if n else np.nan,
                brier_n=int(np.isfinite(brier).sum()),
                brier=np.nanmean(brier) if np.isfinite(brier).any() else np.nan,
            )
        )
    return pd.DataFrame(out)


def evaluate(rows, year, min_support=MIN_SUPPORT, owners_fn=None):
    """Compare lookup, next_owners and lookup with fallback on identical held-out rows."""
    lookup = fit_lookup(rows, year, min_support)
    complete = audit(rows).eq("complete").to_numpy()
    held = (rows.year == year).to_numpy()
    test = rows[held & complete]
    base = conservative(test, owners_fn)
    scores = score(lookup, test)
    combined = scores[["pred1", "pred2", "pred3"]].where(scores.covered.astype(bool), base)
    tables = [
        summarize(test, base).assign(method="next_owners"),
        summarize(test, scores, scores).assign(method="lookup"),
        summarize(test, combined, scores).assign(method="lookup+fallback"),
    ]
    table = pd.concat(tables, ignore_index=True).assign(
        year=year,
        transitions=len(test),
        excluded=int((held & ~complete).sum()),
        keys=len(lookup),
    )
    first = ["year", "method", "base", "transitions", "excluded", "keys"]
    return table[first + [c for c in table.columns if c not in first]]


def read(path):
    path = Path(path)
    rows = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = set(COLUMNS) - set(rows.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}")
    return rows.reset_index(drop=True)


def main(argv=None):
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rows", help="Exported training frame (.parquet or .csv)")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--min-support", type=int, default=MIN_SUPPORT)
    parser.add_argument("--years", type=int, nargs="+", default=list(YEARS))
    args = parser.parse_args(argv)
    rows = read(args.rows)
    status = audit(rows)
    bad = status.str.startswith("malformed")
    if bad.any():
        raise ValueError(f"Malformed valid rows: {status[bad].value_counts().to_dict()}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    folds = pd.concat([evaluate(rows, y, args.min_support) for y in args.years])
    folds = folds.assign(evaluation=EVALUATION)
    support = pd.concat([diagnostics(rows, y, args.min_support) for y in args.years])
    technical = rows.technical.fillna(False).astype(bool) if "technical" in rows else False
    labelled = rows.assign(status=status, evidence=evidence(rows), technical=technical)
    audit_counts = labelled.groupby(["year", "status", "evidence", "technical"]).size()
    folds.to_csv(out / "folds.csv", index=False)
    support.to_csv(out / "transitions.csv", index=False)
    audit_counts.rename("rows").reset_index().to_csv(out / "audit.csv", index=False)
    print(f"Evaluation: {EVALUATION}. min_support={args.min_support}")
    cols = ["year", "method", "base", "eligible", "abstained", "wrong", "correct_rate", "brier"]
    print(folds[cols].round(4).to_string(index=False))
    keys = support.groupby(["year", "status"]).test.agg(keys="size", test_rows="sum")
    print(keys.to_string())


if __name__ == "__main__":
    main()
