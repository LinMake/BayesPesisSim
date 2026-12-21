"""Separate within-season updating from offseason regression for one runner skill.

Each resolved opportunity has a frozen context probability c. The runner effect theta shifts it:
P(success) = expit(logit(c) + theta), theta ~ Normal(0, PRIOR_SD^2) on a fixed logit grid.
Memory is evidence discounting: the accumulated log likelihood is multiplied by a weight in
(0, 1], the prior never is. Forecasts are posterior predictive means. No match-level claims.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp
from .metrics import binary, paired

COLUMNS = ["game_id", "date", "year", "origin", "runner", "success", "context"]
KEYS = ["game_id", "period", "inning", "turn", "appearance", "origin"]
GRID = np.linspace(-2, 2, 161)
PRIOR_SD = 0.3
# Predeclared arms. Each comparison below changes exactly one component.
ARMS = {
    "Frozen": dict(daily=False, half_life=np.inf, retention=1.0),
    "Daily": dict(daily=True, half_life=np.inf, retention=1.0),
    "Day30": dict(daily=True, half_life=30.0, retention=1.0),
    "Day90": dict(daily=True, half_life=90.0, retention=1.0),
    "Keep25": dict(daily=True, half_life=np.inf, retention=0.25),
    "Keep50": dict(daily=True, half_life=np.inf, retention=0.5),
    "Keep75": dict(daily=True, half_life=np.inf, retention=0.75),
}
COMPARISONS = [
    ("Frozen", "Context", "preseason runner evidence"),
    ("Daily", "Frozen", "within-season updating"),
    ("Day30", "Daily", "within-season decay"),
    ("Day90", "Daily", "within-season decay"),
    ("Keep25", "Daily", "offseason retention"),
    ("Keep50", "Daily", "offseason retention"),
    ("Keep75", "Daily", "offseason retention"),
]
SETTINGS = dict(cutoff="07-01", burn_in=1, bins=10, seed=42, paired_samples=2000)


def prior(grid=GRID, sd=PRIOR_SD):
    """Discretized normal log prior, normalized on the grid."""
    log = -0.5 * (grid / sd) ** 2
    return log - logsumexp(log)


def loglik(y, c, grid=GRID):
    """Bernoulli log likelihood of each row at each grid node, shape (n, G)."""
    eta = logit(np.asarray(c, float))[:, None] + grid
    return np.asarray(y, float)[:, None] * eta - np.logaddexp(0, eta)


def posterior(ll, grid=GRID, sd=PRIOR_SD):
    """Normalized grid posterior from accumulated (possibly discounted) log likelihoods."""
    log = np.atleast_2d(ll) + prior(grid, sd)
    log = log - log.max(axis=1, keepdims=True)
    return np.exp(log - logsumexp(log, axis=1, keepdims=True))


def predictive(post, c, grid=GRID):
    """Posterior predictive success probability for rows with posterior post (n, G)."""
    eta = logit(np.asarray(c, float))[:, None] + grid
    return (post * expit(eta)).sum(axis=1)


def validate(frame):
    missing = set(COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}")
    date = pd.to_datetime(frame.date)
    if (
        frame[COLUMNS].isna().any().any()
        or not frame.success.isin([0, 1]).all()
        or not ((frame.context > 0) & (frame.context < 1)).all()
        or (date.dt.year != frame.year).any()
        or (date != date.dt.normalize()).any()
    ):
        raise ValueError("Invalid opportunities")
    return frame.assign(date=date)


def adapt(opportunities, forecasts, keys=KEYS):
    """Attach frozen context forecasts. Each needs as_of strictly before the match date."""
    keys = list(keys)
    f = forecasts[keys + ["context", "as_of"]]
    if f.duplicated(keys).any():
        raise ValueError("Duplicate context forecasts")
    frame = opportunities.drop(columns=["context", "as_of"], errors="ignore").merge(
        f, on=keys, how="left", validate="m:1"
    )
    as_of = pd.to_datetime(frame.as_of)
    if as_of.isna().any() or (as_of >= pd.to_datetime(frame.date).dt.normalize()).any():
        raise ValueError("Every context forecast needs an as-of time before the match date")
    return validate(frame.drop(columns="as_of"))


def simulate(frame, daily=True, half_life=np.inf, retention=1.0, grid=GRID, sd=PRIOR_SD):
    """Forecast every row using only outcomes from earlier calendar dates.

    Elapsed time is calendar days between consecutive match dates of one season, on a global
    clock, so breaks inside a season decay once by their length. The day clock stops at the
    final match date of a season. Each season boundary crossed, including seasons without any
    match, multiplies the evidence by retention once. The offseason has no day decay.
    """
    if not daily and (half_life != np.inf or retention != 1):
        raise ValueError("The frozen arm has no decay")
    frame = validate(frame).reset_index(drop=True)
    runners, ix = np.unique(frame.runner.to_numpy(), return_inverse=True)
    ll = np.zeros((len(runners), len(grid)))
    rows = loglik(frame.success, frame.context, grid)
    out = np.empty(len(frame))
    pending = []
    previous = None
    context = frame.context.to_numpy(float)
    for date, idx in frame.groupby("date", sort=True).indices.items():
        date = pd.Timestamp(date)
        if previous is not None:
            if date.year == previous.year:
                ll *= np.exp2(-(date - previous).days / half_life)
            else:
                for r in pending:
                    np.add.at(ll, ix[r], rows[r])
                pending = []
                ll *= retention ** (date.year - previous.year)
            ll -= ll.max(axis=1, keepdims=True)
        out[idx] = predictive(posterior(ll[ix[idx]], grid, sd), context[idx], grid)
        if daily:
            np.add.at(ll, ix[idx], rows[idx])
        else:
            pending.append(idx)
        previous = date
    return out


def batch(frame, grid=GRID, sd=PRIOR_SD):
    """Undiscounted posterior per runner from every row, for checks against simulate."""
    runners, ix = np.unique(frame.runner.to_numpy(), return_inverse=True)
    ll = np.zeros((len(runners), len(grid)))
    np.add.at(ll, ix, loglik(frame.success, frame.context, grid))
    return pd.Index(runners), posterior(ll, grid, sd)


def forecasts(frame, arms=ARMS):
    frame = validate(frame).reset_index(drop=True)
    out = frame.assign(Context=frame.context)
    for name, arm in arms.items():
        out[name] = simulate(frame, **arm)
    return out


def phases(frame, cutoff=SETTINGS["cutoff"]):
    """Early is strictly before the predeclared month-day cutoff of the same year."""
    start = pd.to_datetime(frame.year.astype(str) + "-" + cutoff)
    return np.where(frame.date < start, "early", "late")


def diagnostics(out, comparisons=COMPARISONS, settings=SETTINGS):
    """Annual and pooled early/late counts, scores and date-clustered paired differences."""
    first = out.year.min() + settings["burn_in"]
    g = out[out.year >= first].assign(
        phase=lambda d: phases(d, settings["cutoff"]),
        result=lambda d: d.success,
        day=lambda d: d.date,
    )
    seen = out.groupby("runner").date.transform("min") < out.date
    g = g.assign(seen=seen[g.index])
    models = list(dict.fromkeys(m for pair in comparisons for m in pair[:2]))
    counts, scores, pairs = [], [], []
    batches = [(y, p, b) for (y, p), b in g.groupby(["year", "phase"])]
    batches += [(y, "all", b) for y, b in g.groupby("year")]
    batches += [("all", p, b) for p, b in g.groupby("phase")] + [("all", "all", g)]
    for year, phase, b in batches:
        counts.append(
            dict(
                year=year,
                phase=phase,
                n=len(b),
                successes=int(b.success.sum()),
                dates=b.date.nunique(),
                runners=b.runner.nunique(),
                unseen=int((~b.seen).sum()),
            )
        )
        for m in models:
            row = binary(b.success, b[m], settings["bins"])[0]
            scores.append(dict(year=year, phase=phase, model=m, **row))
        for model, ref, component in comparisons:
            pairs.append(
                dict(
                    year=year,
                    phase=phase,
                    model=model,
                    reference=ref,
                    component=component,
                    **paired(b, model, ref, settings),
                )
            )
    return pd.DataFrame(counts), pd.DataFrame(scores), pd.DataFrame(pairs)


def read(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def main(argv=None):
    """python -m pesisresearch.runner_memory OPPORTUNITIES CONTEXT_FORECASTS"""
    from .common import Snapshot

    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        raise SystemExit(main.__doc__)
    out = Snapshot("RunnerMemory")
    frame = adapt(read(out.source(Path(argv[0]))), read(out.source(Path(argv[1]))))
    result = forecasts(frame)
    counts, scores, pairs = diagnostics(result)
    out.write("settings", [dict(arm=k, prior_sd=PRIOR_SD, **v) for k, v in ARMS.items()])
    out.write("forecasts", result[COLUMNS + ["Context", *ARMS]])
    out.write("counts", counts)
    out.write("scores", scores)
    out.write("paired", pairs)
    out.finish("Runner memory: opportunity-level scores only, no match-level claims.")


if __name__ == "__main__":
    main()
