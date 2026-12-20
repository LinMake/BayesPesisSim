"""H experiments. Change one historical input while keeping the forecast calendar fixed."""
from argparse import ArgumentParser
from unittest.mock import patch
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from bayespesissim.bayesian import posterior
from bayespesissim.config import MODEL, OUTPUT, matches, settings
from bayespesissim.simulation import batting_roles as simulator
from bayespesissim.simulation.transitions import kernel, expectancy
from .archive import completed
from .common import Snapshot
from .metrics import binary, evaluate, counts
from .validation import load_forecasts
from .bankroll import evaluate_bankroll


YEARS = [2021, 2019, 2017, 2015, 2010, 2005]
BRANCHES = ("population", "roles", "joker", "skip", "expectancy", "abilities", "combined")


def extended(out, folder):
    """Keep 2021+ rows exactly as trained. Only prepend audited appearance tables."""
    current = pd.read_parquet(out.source(MODEL / "states.parquet"))
    paths = sorted(folder.glob("*.parquet"))
    if not paths:
        raise ValueError("No archived appearances")
    hist = pd.concat([pd.read_parquet(out.source(p)) for p in paths], ignore_index=True)
    if hist.year.max() >= current.year.min() or set(hist.game_id) & set(current.game_id):
        raise ValueError("Historical events overlap baseline")
    return pd.concat([hist, current], ignore_index=True)


def groups(a):
    return np.select([a.slot <= 3, a.slot <= 6, a.slot <= 9], [0, 1, 2], 3)


def distribution(pop, role, weights=None):
    """Role-specific observed counts and the pooled prior are independent interventions."""
    sel = groups(role)
    prior = kernel(pop)
    table = np.repeat(prior[None, ...] * 120, 4, axis=0)
    np.add.at(table, (sel, role.s, role.runs, role.t), 1 if weights is None else weights)
    table /= table.sum((2, 3), keepdims=True)
    return table


def cumulative(table, base):
    """Identical value tilt and numerical integration grid to batting_roles.kernels."""
    ev, _ = expectancy(base)
    z = np.arange(5)[None, :, None] + ev[None, None, :] - ev[:24, None, None]
    factor = np.exp(z[None, ...] * simulator.grid[:, None, None, None])
    mass = []
    for group in table:
        p = (group[None, ...] * factor).reshape(len(factor), 24, -1).cumsum(axis=2)
        mass.append(p / p[:, :, -1:])
    return np.ascontiguousarray(mass)


def tables(a, year, first, branch):
    before = a[a.year < year]
    latest = before[before.year >= 2021]
    longer = before[before.year >= first]
    if before.date.max() >= pd.Timestamp(year, 1, 1):
        raise ValueError("Unexpected event calendar")
    base = latest[latest.usable]
    history = longer[longer.usable]
    population = history if branch in ("population", "combined") else base
    role = history if branch in ("roles", "combined") else base
    table = distribution(population, role)
    # Changing the data behind the population prior must not also change run values.
    values = kernel(history if branch in ("expectancy", "combined") else base)
    joker, skip = simulator.policy(latest)
    if branch in ("joker", "skip", "combined"):
        j, s = simulator.policy(longer)
        if branch != "skip":
            joker = j
        if branch != "joker":
            skip = s
    return (joker, skip, None, cumulative(table, values)), table


def target_values(a, first, change_recent):
    """Earlier seasons define the reward function. Only the initial burn-in uses itself."""
    b = a[(a.year >= first) & a.usable].copy()
    for year in sorted(b.year.unique()):
        if year >= 2021 and not change_recent:
            continue
        training = b[b.year < year]
        if training.empty:
            training = b[b.year == year]
        ev, v = expectancy(kernel(training))
        rows = b.year == year
        z = b[rows]
        b.loc[rows, "value"] = z.runs + ev[z.t] - ev[z.s]
        b.loc[rows, "var"] = v[z.s]
    return b


def estimates(a, first, branch):
    if branch not in ("abilities", "expectancy", "combined"):
        return None, None
    config = settings("model")
    b = target_values(a, first, branch != "abilities")
    if branch == "expectancy":
        b = b[b.year >= 2021].copy()
    b["home"] = b.home.astype(float) - 0.5
    b["season"] = b.year
    # Historical rows represent one appearance each. Only forecast rows use
    # lineup exposure weights from posterior.panel.
    b["w"] = 1.0
    b["venue"] = b["global"] = 1
    b["park"] = np.where(b.home > 0, b.team, b.opp)
    _, line = posterior.panel()
    # Extend the origin by whole update blocks. Posterior.fit otherwise discards
    # negative day indices. All existing forecast block boundaries remain identical.
    interval = config["update_days"]
    origin = matches().day.min()
    offset = max(0, int(np.ceil((origin - b.date.min()).days / interval))) * interval
    anchor = pd.DataFrame({"day": [origin - pd.Timedelta(days=offset)]})
    players = []
    with patch.object(posterior, "matches", return_value=anchor), threadpool_limits(1):
        fit = posterior.fit(
            b, line, config["precision"], config["half_life_days"], interval, players
        )
    fit.cutoff -= offset
    ref = pd.read_csv(MODEL / "joint_season.csv").set_index("game_id")
    if not fit.cutoff.equals(ref.loc[fit.index, "cutoff"]):
        raise ValueError("Mismatched calendar blocks")
    individuals = pd.DataFrame(players, columns=["game_id", "side"] + list(range(1, 13))).set_index(
        ["game_id", "side"]
    )
    return fit, individuals


def event_score(part, table):
    """Score the conditional tables before ability tilt on held-out actual appearances."""
    p = table[groups(part), part.s].reshape(len(part), 125)
    y = (part.runs * 25 + part.t).to_numpy()
    observed = p[np.arange(len(y)), y]
    metrics = dict(
        n=len(y),
        unseen=int((observed == 0).sum()),
        joint_ll=-np.log(observed.clip(1e-10)).mean(),
        joint_brier=((p ** 2).sum(axis=1) - 2 * observed + 1).mean(),
    )
    for name, label, prob in [
        ("runs", part.runs > 0, p[:, 25:].sum(axis=1)),
        ("end", part.t == 24, p[:, 24::25].sum(axis=1)),
    ]:
        for k, v in binary(label, prob.clip(0, 1))[0].items():
            metrics[name + "_" + k] = v
    return metrics


def structure(frame):
    """Separate simulated complete-turn scoring from actual censored final totals."""
    games = matches().loc[frame.index]
    rows = []
    for side, cols in [("home", ["h1", "h2", "hs"]), ("away", ["a1", "a2", "asup"])]:
        rows.append(
            pd.DataFrame(
                dict(stat=side, observed=games[cols].fillna(0).sum(axis=1), expected=frame[side])
            )
        )
    return counts(pd.concat(rows))


def simulate(year, fixtures, trials, seed, inputs, fit, players):
    # Scoped injection avoids editing the frozen simulator or invalidating step 06.
    with patch.object(simulator, "tables", return_value=inputs):
        return simulator.run(year, fixtures, trials, seed, fit, players, True).loc["roles"]


def finish_study(out, g, names, events, structures):
    cfg = out.config["research"]
    out.write("forecasts", g.reset_index())
    out.write("events", events)
    out.write("structure", pd.concat(structures))
    results = evaluate(out, g, names, cfg)
    # Give every candidate exactly the same unfiltered grid. Bootstrap draws are
    # specific to the original model and cannot be reused under a different fit.
    out.config["betting"]["support"] = [0]
    note = evaluate_bankroll(out, g, names)
    table = results[(results.year == "all") & (results.segment == "all")]
    measured = (
        "Conditional advancement is scored on observed tags. Slot totals merge substitutes with starting positions."
        if (out.folder / "event_predictions.parquet").exists()
        else "Joint event diagnostics condition on realized states and roles. Player totals not predicted."
    )
    if cfg["experiment"] == "Attempts":
        measured = "Recorded attempt presence is scored on all lone-third starts. Slot totals include substitutes."
    out.finish(
        f"""# {cfg['experiment']}

{cfg['change']}
Reference {cfg['reference']}. {note}

```
{table[['model','log_loss','brier','auc','ece','accuracy']].round(6).to_string(index=False)}
```

All changes are exploratory. {measured}
Structure errors include uncensored simulated turns versus observed scoring.
"""
    )


def run(branches, trials, seed, starts, resume=None):
    out = Snapshot("horizons")
    cfg = out.config["research"]
    cfg.update(
        experiment="H",
        change="Vary one history source per branch and compare to matched H00.",
        branches=branches,
        starts=starts,
        simulation_seed=seed,
        trials=trials,
        reference="H00",
    )
    g, _ = load_baseline(out)
    games = matches().loc[g.index]
    a = extended(out, completed(OUTPUT / "research", "appearances"))
    if resume:
        if (seed, trials) != (42, 1000):
            raise ValueError("Only a baseline screen can resume")
        previous = OUTPUT / "research" / resume
        ref = pd.read_csv(out.source(previous / "H00.csv")).set_index("game_id")
        np.testing.assert_allclose(ref.prob, g.roles, rtol=0, atol=1e-12)
        old_scores = pd.read_csv(out.source(previous / "events.csv"))
        old_structure = pd.read_csv(out.source(previous / "structure.csv"))
    frames = []
    scores = []
    names = []
    for first, branch in [(2021, "base")] + [(y, k) for k in branches for y in starts]:
        start = perf_counter()
        name = "H00" if first == 2021 else f"H{YEARS.index(first):02d}_{branch}"
        if (
            resume
            and branch in ("base", "population", "roles", "skip", "joker")
            and (previous / f"{name}.csv").exists()
        ):
            saved = pd.read_csv(out.source(previous / f"{name}.csv")).set_index(
                "game_id", verify_integrity=True
            )
            saved_scores = old_scores[old_scores.model == name]
            saved_structure = old_structure[old_structure.model == name]
            if saved.index.equals(g.index) and len(saved_scores) == 4 and len(saved_structure) == 8:
                g[name] = saved.prob
                saved.to_csv(out.folder / f"{name}.csv")
                names.append(name)
                frames.append(saved_structure)
                scores.extend(saved_scores.to_dict("records"))
                print("Verified fixture order, reused", name, flush=True)
                continue
        print(name, flush=True)
        fit, players = estimates(a, first, branch)
        season = []
        for year, f in games.groupby("year"):
            inputs, table = tables(a, year, first, branch)
            pred = simulate(year, f, trials, seed + int(year), inputs, fit, players)
            scores.append(
                dict(model=name, year=year, **event_score(a[(a.year == year) & a.usable], table))
            )
            frames.append(structure(pred).assign(model=name, year=year))
            season.append(pred)
            del inputs
        p = pd.concat(season)
        p.to_csv(out.folder / (name + ".csv"))
        out.write("events", scores)
        out.write("structure", pd.concat(frames))
        if first == 2021 and seed == 42 and trials == 1000:
            np.testing.assert_allclose(p.prob, g.roles, rtol=0, atol=1e-12)
        g[name] = p.prob
        names.append(name)
        print(
            name,
            round(perf_counter() - start, 1),
            binary(g.result, g[name])[0]["log_loss"],
            flush=True,
        )
    finish_study(out, g, names, scores, frames)


def load_baseline(out):
    cfg = out.config["research"]
    ref = cfg["reference"]
    cfg["reference"] = "roles"
    g, models = load_forecasts(out)
    cfg["reference"] = ref
    return g, models


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--branches", nargs="+", choices=BRANCHES, default=list(BRANCHES))
    parser.add_argument("--starts", nargs="+", type=int, choices=YEARS[1:], default=YEARS[1:])
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume")
    args = parser.parse_args()
    run(args.branches, args.trials, args.seed, args.starts, args.resume)
