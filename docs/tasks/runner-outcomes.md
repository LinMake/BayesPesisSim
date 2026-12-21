# Separate advancement, holds, wounds, outs and scoring by actor

## Implementation request

Implement runner_outcomes.py, a standalone training-label audit. Read replay plays using the columns in hitter.evidence, turns.annotate and matchups.examples. Group using HALF plus appearance and order by sequence. Produce one record per initially occupied base keyed by appearance and origin. Track the actual starting runner across snapshots and actor-linked actions. Separate advance, score, hold, out, wound and unresolved with an evidence/reason column. Preserve the difference between confirmed attempt, confirmed non-attempt and unknown. Never infer intent from a hold or disappearance alone. Do not silently interpret an RBI, another actor's out or a terminal clear as this runner's fate.

Compare the actor label to the existing matchups.examples proxy for isolated runners. Export confusion counts, unknown fractions, exclusion reasons and opportunities by origin and year. Keep multiple-runner rows separate. Use the existing replay vocabulary and cite the source mapping in code. Keep labels out of pre-match features.

Build small raw play fixtures with a batter replacing an eliminated runner, a foul preceding a valid action, a successful scorer plus a different player's out, wound, hold, duplicate or unaligned actors and a third out. Check one record per origin, no double credit and that conflicting evidence is quarantined. No existing label definition changes.

## Working agreement

Implement on this PR's head branch. This draft contains a work brief with offline test requirements, no implementation. Read docs/studies/ability-method.md and tests/test_matchups.py. Current isolated runner identification is 78.35%, 9.60% and 0.20% on bases 1–3. Preserve the existing benchmark. Keep the scope to runner identity, with no change to batting, joker, pitcher, betting or stopping rules.

Use Python 3.10 from a fresh clone. Run `python -m pip install -e .` and `python -m unittest discover -s tests -v`. Use in-memory inputs or temporary files. No local.yaml, external archives, output snapshots, odds, credentials or absolute paths are available. Add offline unittest cases, explain assumptions and give the exact command and expected output schema for subsequent private-data validation. Report tests run and any skips in the PR. Leave historical results pending. Do not commit generated research outputs or merge.


Use a new module under src/pesisresearch and a uniquely named test file. Leave sibling PRs unmerged. For cross-branch checks use a disposable worktree and record the exact revisions tested. If blocked by a sibling, document the missing interface and continue with an independent PR. Keep the draft open for review.


## Implementation notes

Module: `src/pesisresearch/runner_outcomes.py`. Tests: `tests/test_runner_outcomes.py`.

* `outcomes(plays)` takes replay plays with the `PLAYS` columns. It returns one row per base
  occupied in the opening snapshot of an appearance (`RECORD` columns), keyed by
  `game_id, period, inning, turn, appearance, origin`. The runner is the opening occupant, the
  same identity `matchups.examples` uses. Each runner is tracked by ID through every snapshot and
  through the actor-aligned actions.
* `resolution` is one of advance, score, hold, out, wound, unresolved. `dest` is the final base
  (1-3), 4 for score, 0 for out or wound, -1 for unresolved. `reason` says why a record is
  unresolved. The reasons are unaligned_actors, run_shortfall, terminal_clear,
  other_actor_out, unlinked_run, disappeared, snapshot_gap, reappeared, duplicate_runner and
  conflict:<fates>. `evidence` lists the runner's own labels and the final base. `quarantined`
  marks conflicting evidence.
* `attempt` is kept separate from the resolution. A runner's own move, wound or out (but not a
  pickoff, "paloi kärpäsenä") counts as confirmed, following the official tries in
  audit.compare. Non-attempt applies only to a runner who stays on his base through an
  appearance with no live action (skip or technical only). Everything else is unknown. A hold
  or a disappearance never sets the attempt status by itself.
* A run is credited only to a starting runner who has his own move label on that play, leaves
  the snapshot without an own out or wound, and whose play recorded enough runs for every
  such mover. A homer credits the batter. A run with no own label, another actor's out or a
  terminal third-out clear is never treated as this runner's fate. The vocabulary mapping is
  cited in the module docstring and comes from reconstruction/replay.py, hitter.actors,
  opportunity.labels and audit/events.py.
* `link(records, states)` adds the safe join columns from `states.parquet` (via
  hitter.evidence): year, date, outs, slot, batter (as `state_batter`), pitcher, team, opp,
  offense, home, s, t, runs, made, mask and usable, plus `linked`. Records outside the states
  frame keep `linked=False`.
* `compare(records, sample)` compares isolated records with `matchups.examples` (its
  `advanced` proxy, reproduced in `proxy`). It returns four frames:
  * `confusion`: year, origin, proxy, resolution, n.
  * `opportunities`: year, origin, isolated, n, compared, unknown, quarantined, confirmed,
    non_attempt, unknown_fraction.
  * `exclusions`: year, origin, isolated, why, n. Why is multi_runner, not_in_proxy_sample,
    runner_mismatch or the record's reason.
  * `multi`: year, origin, start_mask, resolution, attempt, n. Multiple-runner rows go here
    and are never compared.
* These are training labels only. Nothing here feeds pre-match features, and no existing
  label definition changes.

### Private-data command (owner only)

```powershell
$env:PYTHONPATH = "src"; python -m pesisresearch.runner_outcomes --first 2021 --last 2026
```

This writes a new `RunnerOutcomes_<stamp>` research snapshot containing:

* `outcomes.parquet`: RECORD plus the link columns.
* `confusion.csv`, `opportunities.csv`, `exclusions.csv` and `multi.csv`.
* `report.md` and `manifest.json`.

Historical results are pending.
