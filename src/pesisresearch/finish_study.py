"""Issue #30, TrackRun2 and opt-in scoring arms. Offline conditional scoring on the frozen TrackRun2 engine."""

from argparse import ArgumentParser
from unittest.mock import patch

import numpy as np
import pandas as pd

from bayespesissim.config import MODEL, OUTPUT, REPLAY, matches
from bayespesissim.rules.periods import CONTINUATIONS
from bayespesissim.simulation import batting_roles as engine

from . import scoring_finish as finish, scoring_batter as batter
from . import scoring_runner as runner
from .archive import completed
from .bankroll import evaluate_bankroll
from .common import Snapshot
from .comparison_inputs import manifest, parent as archived_parent
from .conditional import credit_tables
from .hitter import factors
from .horizon import groups, load_baseline, structure
from .metrics import binary, evaluate
from .rates import query_frame, sources
from .runner_outcomes import PICKOFF
from .runner_tracking import RunnerTracking, read_rows
from .second import first_forecast, synchronized

ROOT = OUTPUT / "research"
YEARS = (2023, 2024, 2025, 2026)
TRIALS = 10_000
CONTROL, SUCCESS = "TrackRun2", "FinishContext"
KEY = finish.KEYS
COUNTERS = ["starts", "attempts", "scores", "changed", "fallback", "runs", "terminal"]


def classify(tagged, records):
    """Retain every frozen third-base transition. Only corroborated regulation tags can move."""
    if tagged[KEY].isna().any().any() or tagged.duplicated(KEY).any():
        raise ValueError("Missing or repeated opportunity key")
    for col, low, high in [
        ("slot", 1, 12),
        ("outs", 0, 2),
        ("runs", 0, 4),
        ("t", 0, 24),
    ]:
        if not tagged[col].isin(range(low, high + 1)).all():
            raise ValueError(f"Invalid opportunity {col}")
    if (
        not (
            tagged["mask"].eq(4)
            & tagged.s.eq(8 * tagged.outs + 4)
            & tagged.usable.eq(True)
            & tagged.label.isin([0, 1, 2])
            & tagged.confirmed.eq(tagged.label.lt(2))
        )
        .fillna(False)
        .all()
    ):
        raise ValueError("Inconsistent third-base opportunities")
    if not tagged.year.eq(pd.to_datetime(tagged.date).dt.year).all():
        raise ValueError("Inconsistent opportunity calendar")
    cols = [
        "year",
        "runner",
        "batter",
        "state_batter",
        "outs_start",
        "start_mask",
        "isolated",
        "linked",
        "usable",
        "quarantined",
        "unaligned",
        "evidence",
        "attempt",
        "resolution",
        "labels",
        "slot",
        "s",
        "reason",
        "runs",
        "t",
    ]
    r = records.loc[records.origin.eq(3), KEY + cols]
    d = tagged.merge(r, on=KEY, how="left", suffixes=("", "_record"), validate="1:1")
    regulation = (
        d.period.isin([0, 1])
        & d.inning.isin(range(4))
        & d.appearance.ge(1)
        & ~d.game_id.isin(CONTINUATIONS)
    )

    def valid_id(values):
        numeric = pd.to_numeric(values, errors="coerce")
        return numeric.between(1, 2**53 - 1) & numeric.mod(1).eq(0)

    consistent = (
        d.year.eq(d.year_record)
        & d.runner.eq(d.runner_record)
        & d.batter.eq(d.batter_record)
        & d.batter.eq(d.state_batter)
        & d.runner.ne(d.batter)
        & valid_id(d.runner)
        & valid_id(d.batter)
        & d.runs.eq(d.runs_record)
        & d.t.eq(d.t_record)
        & d.outs.eq(d.outs_start)
        & d.slot.eq(d.slot_record)
        & d.s.eq(d.s_record)
        & d.start_mask.eq(4)
        & d.isolated.eq(True)
    )
    evidence = (
        d.usable_record.eq(True)
        & d.quarantined.eq(False)
        & d.unaligned.eq(False)
        & d.evidence.isin(["none", "kunnari"])
        & d.reason.eq("")
        & d.labels.notna()
    )
    pickoff = d.labels.astype("string").str.contains(PICKOFF, regex=False, na=False)
    y = d.resolution.map({"score": 1, "out": 0, "wound": 0})
    actor_checks = [
        ("missing_link", d.linked.eq(True)),
        ("actor_or_state_conflict", consistent),
        ("unsafe_evidence", evidence),
        ("pickoff", ~pickoff),
        ("unknown_resolution", d.attempt.eq("confirmed") & y.notna()),
    ]
    d["actor_confirmed"] = regulation
    for _, ok in actor_checks:
        d["actor_confirmed"] &= ok.fillna(False)
    checks = [
        ("outside_regulation", regulation),
        ("unconfirmed_tag", d.confirmed.eq(True)),
        *actor_checks,
        ("tag_disagreement", d.label.eq(y)),
    ]
    failed = [~ok.fillna(False).to_numpy(bool) for _, ok in checks]
    d["status"] = np.select(failed, [name for name, _ in checks], "confirmed")
    d["origin"] = 3
    d["attempt_y"] = np.where(d.status.eq("confirmed"), 1.0, np.nan)
    d["success_y"] = y.where(d.status.eq("confirmed"))
    return d


def partition(train, states):
    """P(eligible failure, eligible score | role, outs, item) before the common item tilt.

    Match every kernel row by key and outcome, including unchanged extra-inning history.
    Divide the model's smoothed class counts by the corresponding total count per item.
    """
    fields = KEY + ["year", "slot", "s", "outs", "runs", "t"]
    actual = states.loc[states.usable & states["mask"].eq(4), fields]
    joined = actual.merge(
        train[fields + ["success_y"]], on=fields, how="outer", indicator=True, validate="1:1"
    )
    if not joined._merge.eq("both").all():
        raise ValueError("Opportunity rows do not reproduce the frozen transition sample")
    counts = np.zeros((4, 3, 125, 3))
    np.add.at(
        counts,
        (
            groups(joined),
            joined.outs.to_numpy(int),
            (25 * joined.runs + joined.t).to_numpy(int),
            joined.success_y.fillna(2).astype(int),
        ),
        1,
    )
    pool = counts.sum(axis=0)
    counts += 120 * pool / np.maximum(1, pool.sum((1, 2), keepdims=True))
    total = counts.sum(axis=-1, keepdims=True)
    return np.ascontiguousarray(counts[..., :2] / np.where(total > 0, total, 1))


def fold(d, year):
    """Return a strictly preseason success grid and the training origins used to build it."""
    past = d[d.year.between(2021, year - 1)]
    test = d[d.year.eq(year)]
    if set(past.game_id).intersection(test.game_id):
        raise ValueError("Training overlap")
    model = finish.fit(past[past.status.eq("confirmed")], year)
    query = pd.DataFrame(
        {"slot": np.repeat(np.arange(1, 13), 3), "outs": np.tile(np.arange(3), 12)}
    )
    grid = finish.explain(model, query)
    grid = pd.concat([query, grid], axis=1).assign(year=year)
    # A missing posterior leaves the individual TrackRun2 transition intact.
    rates = grid["mean"].fillna(-1).to_numpy().reshape(12, 3)
    return past, rates, grid


def coverage(d):
    """Separate disagreement from missing evidence within usable regulation starts."""
    z = d[d.status.ne("outside_regulation")]
    actor, tag = z.actor_confirmed, z.confirmed
    return (
        z.assign(
            actor_only=actor & ~tag,
            tag_only=tag & ~actor,
            neither=~actor & ~tag,
            disagreement=z.status.eq("tag_disagreement"),
        )
        .groupby("year")
        .agg(
            starts=("label", "size"),
            tag_confirmed=("confirmed", "sum"),
            actor_confirmed=("actor_confirmed", "sum"),
            actor_only=("actor_only", "sum"),
            tag_only=("tag_only", "sum"),
            neither=("neither", "sum"),
            disagree=("disagreement", "sum"),
            eligible=("attempt_y", "count"),
            quarantined=("quarantined", "sum"),
        )
        .reset_index()
    )


def observed_counts(d, fixtures):
    """Preserve empty inning/outs cells and align observed starts to the match sample."""
    keys = ["year", "inning", "outs"]
    cells = pd.MultiIndex.from_product([YEARS, range(4), range(3)], names=keys)
    z = d[d.game_id.isin(fixtures) & d.status.ne("outside_regulation")]
    counts = (
        z.groupby(keys)
        .agg(
            starts=("label", "size"),
            attempts=("attempt_y", "count"),
            scores=("success_y", "sum"),
            runs=("runs", "sum"),
            terminal=("t", lambda x: x.eq(24).sum()),
            quarantined=("quarantined", "sum"),
        )
        .reindex(cells, fill_value=0)
    )
    return counts.assign(missing=counts.starts.eq(0)).reset_index()


def event_report(out, d, folds):
    """Score only the intersection of actor and point evidence. Unknowns have no target."""
    out.write("coverage", coverage(d))
    out.write("eligibility", d.groupby(["year", "outs", "status"]).size().rename("n").reset_index())
    out.write("estimates", pd.concat([folds[y][2] for y in YEARS]))
    held = []
    for year in YEARS:
        test = d[d.year.eq(year) & d.status.eq("confirmed")]
        rates = folds[year][1]
        held.append(
            test[KEY + ["year", "success_y"]].assign(
                probability=rates[test.slot.to_numpy(int) - 1, test.outs.to_numpy(int)]
            )
        )
    rows = pd.concat(held, ignore_index=True)
    rows["probability"] = rows.probability.where(rows.probability.ge(0))
    scores = []
    for year in (*YEARS, "all"):
        batch = rows if year == "all" else rows[rows.year.eq(year)]
        pred = batch[batch.probability.ge(0)]
        result = binary(pred.success_y, pred.probability)[0] if len(pred) else {"n": 0}
        scores.append(dict(year=year, eligible=len(batch), **result))
    out.write("events", scores)
    out.write("event_predictions", rows)
    return pd.DataFrame(scores)


def verify_control(result, path):
    """Require the same ordered fixtures and every archived score, including tie breaks."""
    old = pd.read_csv(path, index_col="game_id", float_precision="round_trip")
    if (
        not old.index.is_unique
        or not old.index.equals(result.index)
        or not old.columns.equals(result.columns)
        or not np.array_equal(old.to_numpy(), result.to_numpy())
    ):
        raise ValueError("TrackRun2 failed archived control check")


BATTER = "FinishBatter"


def batter_grid(past, year, ids, rates):
    """Fit one residual against chronological M1 offsets. Cold-start 2021 at 0.5."""
    train = past.loc[past.status.eq("confirmed") & past.year.lt(year)].copy()
    train["baseline_p"] = 0.5
    for season in sorted(train.year.unique()):
        if season == 2021:
            continue
        prior = fold(past, season)[1]
        rows = train.loc[train.year.eq(season)]
        train.loc[rows.index, "baseline_p"] = prior[rows.slot.to_numpy(int)-1, rows.outs.to_numpy(int)]
    model = batter.fit(train, year)
    delta = batter.increments(model, ids)
    return np.ascontiguousarray(batter.shift(rates, delta[..., None])), model


RUNNER = "FinishRunner"
BOTH = "FinishBoth"


def runner_models(past, year):
    """Fit #25 twice, with rolling M1 and M2 offsets respectively."""
    train = past.loc[past.status.eq("confirmed") & past.year.lt(year)].copy()
    train["baseline_p"] = 0.5
    with_batter = train.baseline_p.copy()
    for season in sorted(train.year.unique()):
        if season == 2021:
            continue
        rows = train.loc[train.year.eq(season)]
        rates = fold(past, season)[1]
        base = rates[rows.slot.to_numpy(int)-1, rows.outs.to_numpy(int)]
        train.loc[rows.index, "baseline_p"] = base
        # The batter fit itself only sees rows earlier than this historical season.
        bat = batter.fit(train, int(season))
        with_batter.loc[rows.index] = batter.shift(base, batter.increments(bat, rows.batter.to_numpy()))
    return {RUNNER: runner.fit(train, year),
            BOTH: runner.fit(train.assign(baseline_p=with_batter), year)}


def simulate(year, fixtures, stream, tracker, inputs, extra, weights, shares, rates,
             batter_rates=None, runner_odds=None):
    """Use TrackRun2's original lineups, HB3 on first, skills, Run2 tilt and identity stream."""
    choices = tracker.tables["Player"].cumsum(-1).reshape(-1, 2, 192, 9, 3)
    skills = factors(
        tracker.ids, tracker.players, tracker.rates_by_player, tracker.bg, tracker.mix, 1
    )
    counters = []

    def intervene(n, seed, base, joker, skip, theta, factor, mode, shoot, player):
        scores, slots = synchronized(
            n,
            seed,
            base,
            joker,
            skip,
            theta,
            factor,
            mode,
            shoot,
            extra,
            weights,
            target=4,
            choices=choices,
            audit=2,
            offset=stream * 40_000_000,
            skills=skills,
            matchups=tracker.tilt("Run2"),
            tracking=tracker.lookup(year),
            finish=(shares, rates),
            batter_rates=batter_rates,
            runner_odds=runner_odds,
        )
        np.testing.assert_allclose(slots[..., 33:57].sum((2, 3)), scores[:, 1:3])
        np.testing.assert_allclose(slots[..., 133].sum(2), slots[..., 120].sum(2))
        counters.append(slots[..., 133:140].sum((0, 1)))
        return scores

    with (
        patch.object(engine, "tables", return_value=inputs),
        patch.object(engine, "games", side_effect=intervene),
    ):
        result = engine.run(year, fixtures, TRIALS, 42 + year, only_roles=True).loc["roles"]
    return result, pd.DataFrame(counters[0], columns=COUNTERS)


def finish_parent(root, stream):
    """Select the latest completed M1 run, ignoring event-only and control-only runs."""
    for folder in sorted(root.glob(f"FinishStudy{stream}_*"), reverse=True):
        if all((folder / name).is_file() for name in
               ("manifest.json", "forecasts.csv", "2026_FinishContext.csv")):
            return folder
    raise ValueError(f"Run --matches --enable-success --stream {stream} first")


def match_report(out, d, folds, stream, enabled, m2=False, m3=False):
    """Reproduce the archived control for each fold before allowing its challenger."""
    models = [CONTROL, SUCCESS] if enabled else [CONTROL]
    if m2:
        if not enabled:
            raise ValueError("Batter requires M1")
        models.append(BATTER)
        if not m3:
            parents = finish_parent(ROOT, stream)
    if m3:
        if not m2:
            raise ValueError("Runner comparison needs M1 and M2")
        models.extend([RUNNER, BOTH])
        batter_archive = completed(ROOT, f"BatterStudy{stream}")
        parents = archived_parent(ROOT, manifest(batter_archive), f"FinishStudy{stream}", SUCCESS)
    cfg = out.config["research"]
    cfg.update(
        reference=CONTROL,
        methods=models,
        trials=TRIALS,
        simulation_seed=42,
        match_offset=stream * 40_000_000,
        evaluation_years=list(YEARS),
    )
    archive = completed(ROOT, f"RunnerSeedSim{stream}" if stream else "RunnerTrackSim")
    g, _ = load_baseline(out)
    games = matches().loc[g.index]
    if set(games.year) != set(YEARS) or len(games) != 900:
        raise ValueError("Expected the frozen 900 fixtures across 2023–26")
    for path in [MODEL / "players.csv", REPLAY / "halves.csv"]:
        out.source(path)
    q = query_frame(out, games)
    first, history = sources(out)
    first_p = first_forecast(history, q)
    movements = out.source(completed(ROOT, "RunnerMovements") / "rows.csv")
    tracker = RunnerTracking(read_rows(movements), "FinishTracking")
    tracker.rates(tracker.out, models, history, q)
    out.config["research"]["tracking"] = tracker.out.folder.name
    checks, structures = [], []
    for year, fixtures in games.groupby("year"):
        past, rates, _ = folds[year]
        train = tracker.raw[tracker.raw.year.lt(year) & tracker.raw.usable]
        if train.year.min() != 2021 or set(train.game_id).intersection(fixtures.index):
            raise ValueError("Unexpected transition training calendar")
        shares = partition(past, train)
        inputs = engine.tables(year)
        one = credit_tables(first[first.year.lt(year)], train, inputs[3])
        third = credit_tables(past, train, inputs[3], mask=4)
        extra = tuple(np.concatenate([a, b], axis=2) for a, b in zip(one, third))
        p = first_p[q.year.eq(year).to_numpy()].reshape(-1, 2, 12, 3)
        weights = np.concatenate([p, np.full_like(p, -1.0)], axis=-1)
        tracker.prepare(year)
        if m2:
            if not fixtures.index.equals(pd.Index(tracker.order[year])):
                raise ValueError("Lineup order mismatch")
            grid, model = batter_grid(past, year, tracker.ids, rates)
            out.write(f"batter_effects_{year}", batter.effects(model))
            for parent in ([CONTROL, SUCCESS, BATTER] if m3 else [CONTROL, SUCCESS]):
                path = out.source((batter_archive if parent == BATTER else parents) / f"{year}_{parent}.csv")
                saved = pd.read_csv(path, index_col="game_id", float_precision="round_trip")
                if not saved.index.equals(fixtures.index):
                    raise ValueError("Parent fixtures changed")
                if parent == CONTROL:
                    verify_control(saved, out.source(archive / f"{year}_{CONTROL}.csv"))
                g.loc[fixtures.index, parent] = saved.prob
        if m3:
            fitted = runner_models(past, int(year))
            for arm, fit in fitted.items():
                out.write(f"{arm}_effects_{year}", runner.effects(fit))
        arms = [RUNNER, BOTH] if m3 else ([BATTER] if m2 else models)
        for name in arms:
            options = {}
            if m2:
                options["batter_rates"] = grid if name != RUNNER else np.broadcast_to(
                    rates, grid.shape).copy()
            if m3:
                delta = runner.owner_offsets(fitted[name], tracker.ids)
                options["runner_odds"] = np.exp(-delta)

            result, counters = simulate(
                year,
                fixtures,
                stream,
                tracker,
                inputs,
                extra,
                weights,
                shares,
                rates if name != CONTROL else np.full_like(rates, -1),
                **options,
            )
            if name == CONTROL:
                verify_control(result, out.source(archive / f"{year}_{CONTROL}.csv"))
            result.to_csv(out.folder / f"{year}_{name}.csv")
            g.loc[fixtures.index, name] = result.prob
            checks.append(
                counters.assign(
                    year=year, model=name, inning=counters.index // 3, outs=counters.index % 3
                )
            )
            structures.append(structure(result).assign(model=name, year=year))
        engine.tables.cache_clear()
    tracker.out.write("lookups", tracker.keys)
    tracker.out.finish("TrackRun2 identity and batting inputs for conditional scoring.")
    out.write("forecasts", g.reset_index())
    out.write("structure", pd.concat(structures))
    out.write("simulated", pd.concat(checks))
    out.write("observed", observed_counts(d, games.index))
    evaluate(out, g, models, cfg)
    out.config["betting"]["support"] = [0]
    note = evaluate_bankroll(out, g, models)
    if (out.folder / "prices.csv").is_file():
        prices = pd.read_csv(out.folder / "prices.csv")
        totals = g[g.year.isin(cfg["priced_years"])].groupby("year").size()
        matched = prices.groupby("year").size().reindex(totals.index, fill_value=0)
        out.write(
            "price_coverage",
            pd.DataFrame(
                {
                    "fixtures": totals,
                    "matched": matched,
                    "excluded": totals - matched,
                }
            ).reset_index(),
        )
    return note


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--matches", action="store_true", help="also reproduce the frozen control")
    parser.add_argument("--enable-success", action="store_true", help="add the M1 match arm")
    parser.add_argument("--stream", type=int, choices=range(4), default=0)
    parser.add_argument("--batter", action="store_true")
    parser.add_argument("--runners", action="store_true", help="compare M3a and M3b with archived parents")
    args = parser.parse_args()
    if args.runners and not args.batter:
        parser.error("--runners requires --batter")
    if args.batter and not (args.matches and args.enable_success):
        parser.error("--batter requires --matches --enable-success")
    if not args.matches and (args.enable_success or args.stream):
        parser.error("--enable-success and --stream require --matches")
    label = "RunnerFinish" if args.runners else ("BatterStudy" if args.batter else "FinishStudy")
    out = Snapshot(f"{label}{args.stream}")
    out.config["research"].update(
        experiment=label,
        first_year=2021,
        change="Conditional scoring after TrackRun2 acceptance",
    )
    tags = pd.read_parquet(out.source(completed(ROOT, "third") / "opportunities.parquet"))
    records = pd.read_parquet(out.source(completed(ROOT, "RunnerOutcomes") / "outcomes.parquet"))
    if not records.normalized.any():
        raise ValueError("Use the normalized RunnerOutcomes export")
    d = classify(tags, records)
    folds = {year: fold(d, year) for year in YEARS}
    scores = event_report(out, d, folds)  # M1 event reference
    note = "Event diagnostics only."
    if args.matches:
        note = match_report(out, d, folds, args.stream, args.enable_success, **({"m2": True, "m3": args.runners} if args.batter else {}))
    out.finish("# M1 conditional scoring reference\n\n" + scores.to_string(index=False) + "\n\n" + note)


if __name__ == "__main__":
    main()
