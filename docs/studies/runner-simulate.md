# Sampled runner identities in the matchup simulator

Opt-in runner tracking for the isolated-runner matchups in [the ability study](ability-method.md). Batting, joker, pitcher, betting and stopping rules do not change. Nothing is promoted.

## Merge order

1. research/runner-extract (#1) exports `RunnerMovements_<stamp>/rows.csv`.
2. research/runner-estimate (#3) provides `movement_model.fit_lookup(rows, year)`.
3. research/runner-simulate (#2, this branch) consumes both.

This branch imports `movement_model` lazily inside `runner_tracking.fold_lookup` only, so its module import and tests run without #1 and #3. Tests inject a synthetic `fit`.

## Engine change

`conditional.games`, `conditional.turn` and `second.synchronized` take an optional `tracking=(index, sources, cdf)`. It requires `matchups`. With `tracking=None` (the default) the branch is removed at compile time and the engine draws exactly the same `np.random` numbers as before. `GamesTests.test_original_engine_reproduced` compares integer score and audit counts with digests from the pre-tracking engine (commit 91a2555) for no matchups, zero matchups and zero matchups with tracking.

`runner_tracking.compile_lookup` flattens the shared lookup `{(s, item): (sources (K,3) int8, cdf (K,) float64)}` before simulation:

* `index (24,125,2) int64`: offset and count into the flat arrays. Count 0 marks a missing key.
* `sources (N,3) int8` and `cdf (N,) float64`, with each key's final CDF value set to exactly 1.0.

It rejects keys out of range, bad shapes, a CDF that decreases or does not end at 1 (tolerance 1e-12), and rows that are not complete joint assignments: wrong destination occupancy, a pre-play source base that was empty, duplicate sources or a nonzero terminal row. The estimator owns the passing and conservation checks.

`s` is the full state (8 * outs + mask), so the engine keys on its own `state` variable, not `state % 8`. After the Reach rejection loop and the matchup tilt accept a complete transition, `track_owners` does the following:

* If `(state, item)` is in the lookup, it draws one row by a right-sided inverse CDF. Source 0 leaves the base empty, 1–3 copy the previous owner of that base and 4 places the current batting slot. Source -1 and an unknown owner (12) stay unknown. Terminal items clear every base.
* Otherwise it calls the existing `next_owners` unchanged, including clearing every identity after any scoring transition.

Every `turn` call starts with all bases unknown, so identities never carry across halves, extra innings or matches. Extra innings receive no matchup or tracking.

Identity uniforms come from SplitMix64 (`conditional.splitmix`), not from `np.random`. The stream key is `identity_key(seed + k * trials + rep, 8 * period + 2 * inning + half)`, and the counter is the appearance index within the half. Under `synchronized` the first argument equals the paired replication seed of the fixture, so draws do not depend on how fixtures are split into chunks. The engine allocates no new arrays per play: it uses the existing `owners`/`scratch` pair.

With tracking, the audit width is 133. Rows are the current batting slot:

| Columns | Meaning |
| --- | --- |
| 116–121 | Existing lone-base appearances and known runners (first, second, third) |
| 122 + 3b | Occupied destination base b+1 after an accepted regulation transition |
| 123 + 3b | Of those, a known owner |
| 124 + 3b | Of those, assigned by the `next_owners` fallback (missing key) |
| 131, 132 | Transitions sampled from the lookup, fallback transitions |

## Research entry point

`runner_tracking.RunnerTracking` subclasses `matchups.Matchups`. `Matchups.tilt(name)` is now its own method, and it builds the same table as before. Models:

* Reach, Run1, Run2, Run3: the originals, using conservative tracking.
* Track: full Reach with sampled tracking and a zero tilt. This is a placebo. In every fold its scores must equal Reach exactly, otherwise the run raises.
* TrackRun1, TrackRun2, TrackRun3: Run1–Run3 tilts with sampled tracking. Each is compared with its original.

Settings are unchanged: full Reach skills, seed 42, 10,000 trials, `target_base=3`, first year 2005, and the existing evaluation and bankroll settings. Each fold fits the lookup on movement rows strictly before the forecast year.

## Private-data commands

From the project root, after merging #1 and #3:

```powershell
$env:PYTHONPATH = "src"
python -m pesisresearch.movement_rows
python -m pesisresearch.runner_tracking outputs/research/RunnerMovements_<stamp>/rows.csv
python -m pesisresearch.runner_tracking --report
```

Outputs:

* `RunnerTrackSim_<stamp>/`: the standard `event_study.run` outputs. These are `forecasts.csv` with model columns `Reach, Run1, Run2, Run3, Track, TrackRun1, TrackRun2, TrackRun3`, plus `events.csv`, `metrics.csv`, `reference_strategy.csv`, `bankroll.csv`, `structure.csv`, `slot_metrics.csv` and `<year>_<model>.csv`.
* `RunnerTrackAudit_<stamp>/`: `effects.csv` (as in MatchupAudit), `coverage.csv` and `lookups.csv`, plus the inherited audit and label files. `coverage.csv` has the columns `year, model, base, lone, lone_known, occupied, known, unknown, fallback, sampled_transitions, fallback_transitions`. Its values are per-replication averages summed over fixtures, sides and slots, the same convention as MatchupAudit coverage. Original models leave the tracking columns empty. `lookups.csv` has the columns `year, keys, assignments`.
* `RunnerTrackComparison_<stamp>/`: `runner-pairs.csv` (`model, reference, log_loss_delta, log_loss_low, log_loss_high, brier_delta, brier_low, brier_high`, paired by calendar date for TrackRun1–3 against Run1–3), `runner-coverage.csv` and `runner-lookups.csv`. The report checks again that the Track and Reach forecasts are identical.

## Assumptions and limits

* A sampled assignment is a draw from historical joint frequencies for the same `(s, item)`. It does not depend on who the runners are, and it is not an identification of the real runner.
* Slot identity remains approximate after skips, substitutions and a starter batting again, as in the original tracking.
* Coverage counts simulated appearances across repeated trials. They are not independent historical samples.
* Historical results and any performance conclusions are left to the owner's private-data run.
