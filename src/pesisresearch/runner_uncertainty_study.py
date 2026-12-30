"""Private-data CLI: compare M3a and opt-in M3a-U on one pinned stream."""
from argparse import ArgumentParser
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import finish_study as study
from . import runner_uncertainty as uncertainty
from .comparison_inputs import check_ledger, dependencies, manifest, verified
from .common import Snapshot, digest
from .metrics import paired
from bayespesissim.config import ROOT


def pinned_input(out, meta, name, prefix):
    candidates = [(folder, h) for folder, h in dependencies(meta, name)
                  if folder.startswith(prefix + "_")]
    if len(candidates) != 1:
        raise ValueError(f"Missing/ambiguous pinned {prefix}/{name}")
    folder, fingerprint = candidates[0]
    path = study.ROOT / folder / name
    if digest(path) != fingerprint:
        raise ValueError(f"Changed pinned source {path}")
    return out.source(path)


def _prices(required):
    odds = ROOT / "data/odds.csv"
    if required and not odds.is_file():
        raise ValueError("Missing data/odds.csv for priced validation")
    return odds


def _comparison(out, name):
    folder = study.ROOT / name
    if folder.parent != study.ROOT or not folder.name.startswith("RunnerComparison_"):
        raise ValueError("Expected an explicit frozen RunnerComparison snapshot")
    out.source(folder / "manifest.json")
    cfg = manifest(folder)["config"]["research"]
    if cfg["experiment"] != "RunnerComparison":
        raise ValueError("Wrong comparison experiment")
    out.config["research"]["comparison"] = folder.name
    return cfg["snapshots"]


def _parent(out, pins, stream, name, child=None):
    labels = [n for n in pins if n.startswith(f"RunnerFinish{stream}_")]
    if labels != [name] or pins[name]["stream"] != stream:
        raise ValueError("Unexpected frozen parent or stream")
    folder = study.ROOT / name
    if folder.parent != study.ROOT:
        raise ValueError("Invalid parent path")
    path = folder / "manifest.json"
    expected = pins[name]["manifest_sha256"]
    if digest(path) != expected:
        raise ValueError("Changed frozen parent manifest")
    if child is not None:
        recorded = [(n, h) for n, h in dependencies(child, "manifest.json")
                    if n.startswith("RunnerFinish")]
        if recorded != [(name, expected)]:
            raise ValueError("Missing or mismatched recorded parent hash")
    out.source(path)
    return folder


def _code(meta):
    files = {path.replace(chr(92), "/"): h for path, h in meta["code"].items()}
    required = ("scoring_uncertainty", "runner_uncertainty", "runner_uncertainty_study",
                "conditional", "second", "finish_study")
    for module in required:
        key = f"src/pesisresearch/{module}.py"
        if files.get(key) != digest(ROOT / key):
            raise ValueError(f"Missing or incompatible code fingerprint for {module}")
    return {k: v for k, v in files.items() if k.startswith("src/")}


def run(parent_name, stream, outer=100, inner=100, uncertainty_seed=842, *,
        comparison=None, require_odds=False):
    """Run one frozen M3a stream, keeping all outputs and private inputs local."""
    if outer * inner != study.TRIALS:
        raise ValueError("outer * inner must equal the frozen 10,000 trials")
    parent = study.ROOT / parent_name
    if parent.parent != study.ROOT or not parent.name.startswith(f"RunnerFinish{stream}_"):
        raise ValueError("Specify a completed RunnerFinish snapshot for this stream")
    meta = manifest(parent)
    cfg = meta["config"]["research"]
    if (cfg["trials"] != study.TRIALS or cfg["match_offset"] != stream * 40_000_000
            or cfg["simulation_seed"] != 42 or cfg["evaluation_years"] != list(study.YEARS)):
        raise ValueError("Parent simulation configuration mismatch")
    out = Snapshot(f"RunnerUncertainty{stream}")
    if comparison:
        _parent(out, _comparison(out, comparison), stream, parent.name)
    odds = _prices(require_odds)
    out.config["betting"]["support"] = [0]
    if odds.is_file():
        check_ledger(meta, out.config, digest(odds))
    out.source(parent / "manifest.json")
    arms = [study.RUNNER, "FinishRunnerU05", "FinishRunnerU1"]
    models = [study.CONTROL, *arms]
    cfg = out.config["research"]
    cfg.update(experiment="RunnerUncertainty", reference=study.RUNNER, methods=models,
               trials=study.TRIALS, match_offset=stream * 40_000_000, simulation_seed=42,
               evaluation_years=list(study.YEARS), outer=outer, inner=inner,
               uncertainty_seed=uncertainty_seed, parent=parent.name)
    tags = pd.read_parquet(pinned_input(out, meta, "opportunities.parquet", "third"))
    records = pd.read_parquet(pinned_input(out, meta, "outcomes.parquet", "RunnerOutcomes"))
    if not records.normalized.any():
        raise ValueError("Expected normalized RunnerOutcomes")
    d = study.classify(tags, records)
    g, _ = study.load_baseline(out)
    games = study.matches().loc[g.index]
    if set(games.year) != set(study.YEARS) or len(games) != 900:
        raise ValueError("Expected frozen 900 fixtures")
    for path in [study.MODEL / "players.csv", study.REPLAY / "halves.csv"]:
        out.source(path)
    q = study.query_frame(out, games)
    # The existing helper selects the latest completed source. Require its
    # selections to be the archived parent's exact source hashes.
    first_path = pinned_input(out, meta, "opportunities.parquet", "opportunity")
    history_path = pinned_input(out, meta, "prior.parquet", "tags")
    for path, prefix in ((first_path, "opportunity"), (history_path, "tags")):
        if study.completed(study.ROOT, prefix) != path.parent:
            raise ValueError(f"Latest {prefix} differs from pinned parent; use a pinned local checkout")
    first, history = study.sources(out)
    first_p = study.first_forecast(history, q)
    movements = pinned_input(out, meta, "rows.csv", "RunnerMovements")
    tracker = study.RunnerTracking(study.read_rows(movements), "UncertaintyTracking")
    tracker.rates(tracker.out, models, history, q)
    # The old tracker has its own manifest. Check every source it records
    # (including the reconstructed plays and lineup tables) by archive hash.
    old_tracking = study.ROOT / meta["config"]["research"]["tracking"]
    out.source(old_tracking / "manifest.json")
    expected = manifest(old_tracking)["inputs"]
    def fingerprints(inputs):
        return sorted((str(path).replace(chr(92), "/").split("/")[-1], h)
                      for path, h in inputs.items())
    cfg["tracking"] = tracker.out.folder.name
    saved_forecasts = pd.read_csv(out.source(verified(parent, meta, "forecasts.csv")),
                                  float_precision="round_trip").set_index("game_id")
    if (not saved_forecasts.index.equals(g.index)
            or not pd.to_datetime(saved_forecasts.day).equals(pd.to_datetime(g.day))
            or not saved_forecasts.result.eq(g.result).all()
            or not saved_forecasts.year.eq(g.year).all()):
        raise ValueError("Parent forecasts fixture order mismatch")
    g[study.CONTROL] = saved_forecasts[study.CONTROL]
    if not g[study.CONTROL].between(0, 1).all():
        raise ValueError("Invalid archived TrackRun2 probabilities")
    checks, structures, draws, summaries = [], [], [], []
    for year, fixtures in games.groupby("year"):
        past, rates, _ = study.fold(d, year)
        train = tracker.raw[tracker.raw.year.lt(year) & tracker.raw.usable]
        if train.year.min() != 2021 or set(train.game_id).intersection(fixtures.index):
            raise ValueError("Unexpected transition training calendar")
        shares = study.partition(past, train)
        inputs = study.engine.tables(year)
        one = study.credit_tables(first[first.year.lt(year)], train, inputs[3])
        third = study.credit_tables(past, train, inputs[3], mask=4)
        extra = tuple(np.concatenate([a, b], axis=2) for a, b in zip(one, third))
        p = first_p[q.year.eq(year).to_numpy()].reshape(-1, 2, 12, 3)
        weights = np.concatenate([p, np.full_like(p, -1.0)], axis=-1)
        tracker.prepare(year)
        if not fixtures.index.equals(pd.Index(tracker.order[year])):
            raise ValueError("Lineup order mismatch")
        fitted = study.runner_models(past, int(year))[study.RUNNER]
        effects = study.runner.effects(fitted)
        old_effects = pd.read_csv(out.source(verified(
            parent, meta, f"{study.RUNNER}_effects_{year}.csv")), float_precision="round_trip")
        pd.testing.assert_frame_equal(effects.reset_index(drop=True), old_effects,
                                      check_exact=True, check_dtype=False)
        map_odds = np.exp(-study.runner.owner_offsets(fitted, tracker.ids))
        grid = np.broadcast_to(rates, (*tracker.ids.shape, 3)).copy()
        archive = out.source(verified(parent, meta, f"{year}_{study.RUNNER}.csv"))
        for name, scale in zip(arms, (0.0, .5, 1.0)):
            print("Starting", stream, year, name, flush=True)
            plan = uncertainty.prepare(effects, fixtures.index, tracker.ids, outer=outer,
                                       inner=inner, stream=stream, seed=uncertainty_seed,
                                       enabled=scale != 0, scale=scale)
            captured = []

            def hook(*args, **kwargs):
                scores, slots, prob = uncertainty.simulate(
                    plan, *args, **kwargs, map_diagnostics=scale == 0)
                captured.append(prob)
                return scores, slots

            # Only the existing study's synchronized entry point is overridden;
            # underlying conditional.games, turn and all default models are untouched.
            with patch.object(study, "synchronized", side_effect=hook):
                result, counters = study.simulate(
                    year, fixtures, stream, tracker, inputs, extra, weights, shares, rates,
                    batter_rates=grid, runner_odds=map_odds)
            if name == study.RUNNER:
                study.verify_control(result, archive)
                np.testing.assert_array_equal(result.prob, saved_forecasts.loc[fixtures.index, name])
            if len(captured) != 1:
                raise ValueError("Expected exactly one paired engine call")
            prob = captured[0]
            np.testing.assert_allclose(result.prob, prob.mean(1), atol=1e-14, rtol=0)
            print("Completed", stream, year, name, flush=True)
            result.to_csv(out.folder / f"{year}_{name}.csv")
            g.loc[fixtures.index, name] = result.prob
            checks.append(counters.assign(year=year, model=name, inning=counters.index // 3,
                                          outs=counters.index % 3))
            structures.append(study.structure(result).assign(model=name, year=year))
            summaries.append(uncertainty.conditional_summary(prob, inner).assign(
                game_id=fixtures.index, year=year, model=name,
                known_home_slots=plan.known_slots[:, 0], known_away_slots=plan.known_slots[:, 1]))
            draws.append(pd.DataFrame(dict(
                game_id=np.repeat(fixtures.index.to_numpy(), outer),
                year=year, model=name, draw_id=np.tile(plan.draw_ids, len(fixtures)),
                wins=np.rint(prob.ravel() * inner).astype(int), trials=inner)))
        study.engine.tables.cache_clear()
    if fingerprints(tracker.out.inputs) != fingerprints(expected):
        raise ValueError("Tracking inputs differ from pinned parent")
    tracker.out.write("lookups", tracker.keys)
    tracker.out.finish("M3a-U tracking inputs")
    out.write("forecasts", g.reset_index())
    out.write("structure", pd.concat(structures))
    out.write("simulated", pd.concat(checks))
    out.write("observed", study.observed_counts(d, games.index))
    out.write("conditional", pd.concat(summaries))
    out.write("draw_counts", pd.concat(draws))
    study.evaluate(out, g, models, cfg)
    out.config["betting"]["support"] = [0]
    odds = ROOT / "data/odds.csv"
    if odds.is_file():
        check_ledger(meta, out.config, digest(odds))
    note = study.evaluate_bankroll(out, g, models)
    out.finish("Exploratory M3a runner-only diagonal uncertainty, one stream. "
               "Conditional row-mean quantiles include Monte Carlo noise. " + note)


def compare(stream_names, comparison, *, require_odds=False):
    """Average probabilities only after verifying all four immutable stream outputs."""
    models = [study.CONTROL, study.RUNNER, "FinishRunnerU05", "FinishRunnerU1"]
    out = Snapshot("RunnerUncertaintyComparison")
    cfg = out.config["research"]
    cfg.update(experiment="RunnerUncertaintyComparison", reference=study.RUNNER, methods=models)
    out.config["betting"]["support"] = [0]
    runs, differences, metrics, ledgers = [], [], [], []
    odds = _prices(require_odds)
    pins = _comparison(out, comparison)
    schedule = code = None
    for k, name in enumerate(stream_names):
        folder = study.ROOT / name
        if folder.parent != study.ROOT or not folder.name.startswith(f"RunnerUncertainty{k}_"):
            raise ValueError("Provide four completed stream snapshots in order 0,1,2,3")
        meta = manifest(folder)
        out.source(folder / "manifest.json")
        settings = meta["config"]["research"]
        parent = _parent(out, pins, k, settings["parent"], meta)
        current = _code(meta)
        if code is not None and current != code:
            raise ValueError("Different simulation code across streams")
        code = current
        if settings.get("comparison") is not None:
            recorded = [(n, h) for n, h in dependencies(meta, "manifest.json")
                        if n.startswith("RunnerComparison_")]
            if (settings["comparison"] != comparison or
                    recorded != [(comparison, digest(study.ROOT / comparison / "manifest.json"))]):
                raise ValueError("Different frozen comparison")
        signature = tuple(settings[key] for key in ("outer", "inner", "uncertainty_seed"))
        if schedule is None:
            schedule = signature
        if (signature != schedule or settings["trials"] != 10000
                or settings["outer"] * settings["inner"] != settings["trials"]
                or settings["experiment"] != "RunnerUncertainty"
                or settings["reference"] != study.RUNNER
                or settings["match_offset"] != k * 40_000_000
                or settings["simulation_seed"] != 42
                or settings["evaluation_years"] != list(study.YEARS)
                or settings["methods"] != models):
            raise ValueError("Incompatible uncertainty schedules")
        f = pd.read_csv(out.source(verified(folder, meta, "forecasts.csv")),
                        parse_dates=["day"], float_precision="round_trip").set_index(
                            "game_id", verify_integrity=True)
        if len(f) != 900 or not f[models].apply(lambda x: x.between(0, 1).all()).all():
            raise ValueError("Invalid uncertainty forecasts")
        baseline = pd.read_csv(out.source(verified(parent, manifest(parent), "forecasts.csv")),
                               parse_dates=["day"], float_precision="round_trip").set_index(
                                   "game_id", verify_integrity=True)
        cols = ["day", "year", "result", study.CONTROL, study.RUNNER]
        pd.testing.assert_frame_equal(f[cols], baseline[cols], check_exact=True)
        if runs:
            pd.testing.assert_frame_equal(f.drop(columns=models), runs[0].drop(columns=models))
        runs.append(f)
        metrics.append(pd.read_csv(out.source(verified(folder, meta, "metrics.csv"))).assign(stream=k))
        if odds.is_file():
            check_ledger(meta, out.config, digest(odds))
            ledgers.append(pd.read_csv(out.source(verified(folder, meta, "bankroll.csv"))).assign(stream=k))
    if len(runs) != 4:
        raise ValueError("Exactly four streams are required")
    avg = runs[0].copy()
    avg[models] = np.mean([f[models].values for f in runs], axis=0)
    out.write("forecasts", avg.reset_index())
    cfg.update(outer=schedule[0], inner=schedule[1], uncertainty_seed=schedule[2])
    metrics.append(study.evaluate(out, avg, models, cfg).assign(stream="mean"))
    out.write("stream_metrics", pd.concat(metrics))
    for k, f in enumerate(runs + [avg]):
        for year, group in [("all", f), *f.groupby("year")]:
            for model in models[2:]:
                for reference in (study.CONTROL, study.RUNNER):
                    differences.append(dict(stream=k if k < 4 else "mean", year=year, model=model,
                                            reference=reference, **paired(group, model, reference, cfg)))
    out.write("comparisons", differences)
    note = study.evaluate_bankroll(out, avg, models)
    if ledgers:
        ledgers.append(pd.read_csv(out.folder / "bankroll.csv").assign(stream="mean"))
        out.write("all_strategies", pd.concat(ledgers))
    out.finish("Four-stream averaged M3a-U comparison. " + note)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", help="Frozen RunnerComparison snapshot, required for pooling")
    parser.add_argument("--require-odds", action="store_true", help="Fail early without prices")
    parser.add_argument("--parent", help="Pinned RunnerFinishN snapshot directory name")
    parser.add_argument("--stream", type=int, choices=range(4))
    parser.add_argument("--compare", nargs=4, metavar="SNAPSHOT",
                        help="Average four completed uncertainty streams, in stream order")
    parser.add_argument("--outer", type=int, default=100)
    parser.add_argument("--inner", type=int, default=100)
    parser.add_argument("--uncertainty-seed", type=int, default=842)
    args = parser.parse_args()
    if args.compare:
        if args.parent is not None or args.stream is not None:
            parser.error("--compare is separate from --parent/--stream")
        if not args.comparison:
            parser.error("--compare requires --comparison")
        compare(args.compare, args.comparison, require_odds=args.require_odds)
    else:
        if args.parent is None or args.stream is None:
            parser.error("Provide --parent and --stream, or --compare")
        run(args.parent, args.stream, args.outer, args.inner, args.uncertainty_seed,
            comparison=args.comparison, require_odds=args.require_odds)


if __name__ == "__main__":
    main()
