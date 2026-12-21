"""Run one targeted event intervention at a time with the frozen match engine."""
from argparse import ArgumentParser
from unittest.mock import patch
import numpy as np
import pandas as pd
from bayespesissim.config import MODEL, matches, settings, OUTPUT
from bayespesissim.simulation import batting_roles as engine
from .conditional import credit_tables, games as conditional_games
from .common import Snapshot
from .horizon import finish_study, load_baseline, structure
from .rates import sources, frequencies, query_frame, development, player_rate
from .metrics import binary, counts
from .archive import completed


def template(out, methods, history, q):
    """Build the forecast grid without conditioning on actual inning outcomes."""
    predictions = {}
    for name in methods:
        if name == "H00":
            predictions[name] = np.full(len(q), -1.0)
        elif name.startswith("recent"):
            predictions[name] = frequencies(history[history.year >= 2021], q, int(name[6:]))
        elif name.startswith("E"):
            level = int(name[1:])
            predictions[name] = frequencies(history, q, level)
        elif name.startswith("T"):
            level, half = map(int, name[1:].split("_"))
            predictions[name] = frequencies(history, q, level, half or None)
        elif name.startswith("B"):
            level, pop_half, half, strength = map(int, name[1:].split("_"))
            prior = frequencies(history, q, level, pop_half or None)
            predictions[name] = player_rate(history, q, prior, half or None, strength)
        else:
            raise ValueError(f"Unknown specification {name}")
    return predictions


def score_slots(q, obs, players, output, year, name):
    """Forecast pregame slots. A substitute's observed production belongs to that slot."""
    keys = ["game_id", "home", "slot"]
    index = pd.MultiIndex.from_frame(q.iloc[::3][keys])
    actual = (
        obs.groupby(keys)
        .agg(
            exposure=("label", "size"),
            attempts=("confirmed", "sum"),
            successes=("label", lambda z: z.eq(1).sum()),
        )
        .reindex(index, fill_value=0)
    )
    actual = actual.reset_index()
    actual["starter"] = q.batter.to_numpy()[::3]
    for j, key in enumerate(["exposure", "attempts", "successes"]):
        actual[key + "_expected"] = players.reshape(-1, 3)[:, j]
    metrics = counts(
        pd.concat(
            [
                pd.DataFrame(dict(observed=actual[k], expected=actual[k + "_expected"], stat=k))
                for k in ["exposure", "attempts", "successes"]
            ]
        )
    )
    actual.to_parquet(output / f"slots_{year}_{name}.parquet", index=False)
    return metrics.assign(model=name, year=year)


def point_rate(weights, theta, extra):
    """For the original system only, evaluate conditional probabilities at mean effects."""
    _, _, _, rate = extra
    slots = np.arange(12) // 3
    k = np.clip(np.rint((theta[:, :, :12] + 0.65) * 200), 0, 260).astype(int)
    return rate[slots, k][..., -3:] if np.all(weights[..., -3:] == -1) else weights[..., -3:]


def simulations(year, fixtures, trials, seed, inputs, extra, weights):
    result = {}

    def intervention(n, seed, base, joker, skip, theta, factor, mode, shoot, player):
        result["q"] = point_rate(weights, theta, extra)
        vals, slots = conditional_games(
            n, seed, base, joker, skip, theta, factor, mode, shoot, extra, weights
        )
        result["slots"] = slots
        return vals

    with patch.object(engine, "tables", return_value=inputs), patch.object(
        engine, "games", side_effect=intervention
    ):
        outcome = engine.run(year, fixtures, trials, seed, only_roles=True).loc["roles"]
    return outcome, result["slots"], result["q"]


def run(
    methods,
    trials,
    seed,
    label="E",
    forecast=template,
    first=2021,
    target_base=1,
    policy=None,
    attempt=False,
    exclude_rotation=False,
    separate_first=False,
):
    out = Snapshot(label)
    cfg = out.config["research"]
    cfg.update(
        experiment=label,
        change="Replace only recorded first-to-second success conditional on a lone runner on first.",
        methods=methods,
        simulation_seed=seed,
        trials=trials,
        reference="H00",
        first=first,
    )
    g, _ = load_baseline(out)
    games = matches().loc[g.index]
    s = pd.read_parquet(out.source(MODEL / "states.parquet"))
    tagged, data = sources(out)
    q = query_frame(out, games)
    if target_base > 1:
        from .second import second_sources, first_forecast

        cfg.update(
            reference="HB3",
            change=f"Only conditional success from base {target_base}, with HB3 on first.",
        )
        first_tags = tagged
        first_rates = first_forecast(data, q)
        tagged, data = second_sources(out, target_base)
    weights = forecast(out, methods, data[data.year >= first], q)
    if list(weights) != list(methods):
        raise ValueError("Unexpected model list")
    for name, w in weights.items():
        if policy is not None and np.all(w == -1):
            continue  # Policy-only contrasts retain the frozen conditional CDF.
        if name != cfg["reference"] and not np.all((w >= 0) & (w <= 1)):
            raise ValueError(f"Invalid rates for {name}")
    events = []
    structures = []
    slot_metrics = []
    observations = []
    for year, fixtures in games.groupby("year"):
        inputs = engine.tables(year)
        train = s[(s.year < year) & s.usable]

        def historical(rows):
            past = rows[rows.year < year]
            if exclude_rotation:
                # Only the last transition is censored, not the whole half.
                past = past[~((past.t == 24) & (past.end == "rotation_candidate"))]
            return past

        if exclude_rotation:
            train = historical(train)
            inputs = (*inputs[:3], engine.kernels(train, True))
        extra = credit_tables(
            historical(tagged),
            train,
            inputs[3],
            1 << (target_base - 1),
            attempt=attempt,
        )
        if target_base > 1:
            a = credit_tables(historical(first_tags), train, inputs[3])
            extra = tuple(np.concatenate([x, y], axis=2) for x, y in zip(a, extra))
            if separate_first:
                # Slots 6:9 of the intercept table hold the unconfirmed CDF.
                other = credit_tables(historical(first_tags), train, inputs[3], attempt=True)[0]
                extra = (np.concatenate([extra[0], other], axis=2), *extra[1:])
        obs = tagged[tagged.year == year].copy()
        idx = q.year.eq(year).to_numpy()
        batch = q[idx].copy()
        keys = ["game_id", "home", "slot", "outs"]
        if attempt:
            seen = obs.copy()
            seen["label"] = seen.confirmed.astype(int)
        else:
            seen = obs[obs.confirmed].copy()
        join = pd.MultiIndex.from_frame(batch[keys]).get_indexer(
            pd.MultiIndex.from_frame(seen[keys])
        )
        if (join < 0).any():
            raise ValueError("No matching pregame forecast")
        seen["starter"] = batch.batter.to_numpy()[join]
        print(year, len(fixtures), len(seen), flush=True)
        previous = None
        for name, val in weights.items():
            w = np.ascontiguousarray(val[idx].reshape(-1, 2, 12, 3))
            if target_base > 1:
                w = np.concatenate([first_rates[idx].reshape(w.shape), w], axis=-1)
            # Equal weighting can win the population screen and duplicate context.
            if policy is not None:
                with patch("pesisresearch.event_study.conditional_games", policy(name)):
                    result, slots, rates = simulations(
                        year, fixtures, trials, seed + int(year), inputs, extra, w
                    )
            elif previous is None or not np.array_equal(previous, w):
                result, slots, rates = simulations(
                    year, fixtures, trials, seed + int(year), inputs, extra, w
                )
                previous = w
            if name == "H00" and trials == 1000 and seed == 42:
                np.testing.assert_allclose(
                    result.prob, g.loc[fixtures.index, "roles"], atol=1e-12, rtol=0
                )
            g.loc[fixtures.index, name] = result.prob
            result.to_csv(out.folder / f"{year}_{name}.csv")
            seen[name] = rates.ravel()[join]
            score = binary(seen.label, seen[name])[0]
            print(year, name, round(score["log_loss"], 6), flush=True)
            events.append(dict(year=year, model=name, **score))
            slot_metrics.append(score_slots(batch, obs, slots, out.folder, year, name))
            structures.append(structure(result).assign(model=name, year=year))
        observations.append(seen)
        del extra, inputs
        engine.tables.cache_clear()
    observed = pd.concat(observations)
    observed.to_parquet(out.folder / "event_predictions.parquet", index=False)
    for name in methods:
        events.append(dict(year="all", model=name, **binary(observed.label, observed[name])[0]))
    out.write("slot_metrics", pd.concat(slot_metrics))
    finish_study(out, g, methods, events, structures)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["H00", "E00", "E01", "E03", "E04", "E05"])
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--first", type=int, default=2021)
    parser.add_argument("--label", default="E")
    args = parser.parse_args()
    run(args.methods, args.trials, args.seed, args.label, first=args.first)
