# Separate advancement, holds, wounds, outs and scoring by actor

> Archived development brief. See the [integrated runbook](../runner-runbook.md) for current instructions.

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
  conflict:<fates>, plus kunnari_contradicted and batter_changed (see below). `labels` lists
  the runner's own labels and the final base (this column was called `evidence` in 53b3f4b).
  `quarantined` marks conflicting evidence.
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

### Kunnari and batter-ID ambiguity (round 2)

A batter who hits a kunnari ("löi kunnarin!") scores a run and stays on third. The play's runs
are therefore split before any starting runner is credited. Per play, a marker is verified iff
it is aligned (hitter.actors rules) to that play's `batter`, the batter is on third in the
after snapshot, the play has `runs_added >= 1` and it is not the third out. A verified kunnari
keeps one run for the batter. The remaining runs must cover every starting runner with his own
move who left the snapshot, or nobody on that play is credited (run_shortfall). So the batter's
run can never pass to a departing runner: a runner needs his own move label and a run left
over after the batter's.

The columns use the #1 export vocabulary, at appearance level:

| column | type | meaning |
|---|---|---|
| `marker` | bool | any "löi kunnarin!" in the appearance |
| `kunnari` | int8 | verified kunnari runs in the appearance (0 or 1) |
| `evidence` | str | none, kunnari, unaligned or contradicted (worst play wins, in the order unaligned, contradicted, kunnari, none) |
| `batters` | int8 | distinct non-missing replay batter IDs in the appearance |

Mapping from evidence to a departing runner's record (his own out or wound always stands):

| play evidence | runner record | reason | quarantined |
|---|---|---|---|
| none | unchanged rules | | |
| kunnari | score if own move and runs - 1 cover all movers | run_shortfall or unlinked_run otherwise | no |
| unaligned (absent) | unresolved | unaligned_actors | no |
| contradicted (marker on another actor, batter not on third, no run or third out) | unresolved | kunnari_contradicted | yes |

Batter-ID change: when the replay `batter` differs between plays of one grouped appearance
(`batters > 1`; a missing ID is not a change), the attribution of runs, the kunnari check and
the duplicate-runner check all depend on which batter is meant. Every record of that appearance
is set to unresolved with reason batter_changed and quarantined, whatever its labels say. The
record's `batter` stays the first play's ID. Priority: batter_changed, then duplicate_runner,
then the per-runner reasons.

### Trailing-skip normalization (round 3, shared with #1)

The replay files a skipped batter's record under the previous appearance key, so a skip of a
later batter used to look like a live batter change (batter_changed). `trailing_skips(plays)`
returns a boolean Series aligned to `plays.index` (True = verified trailing skip). It is the
same function, signature and semantics as in #1 (no cross-branch import):

* Group by HALF + appearance, order by `sequence`; `original` is the first non-null `batter`.
* The candidate suffix starts at the first play whose non-null batter is not `original` and
  runs to the end of the group. Every play in it must be a later batter's pure skip: actions
  exactly `skip`, actors exactly that batter's own ID, runs_added = outs_added = 0,
  outs_after = outs_before, before snapshot = after snapshot (null-equal) and before snapshot
  = previous play's after snapshot.
* All or nothing per group. Nothing is marked after a return of `original`, a live action or
  a skip with an extra label, a run, an out, a snapshot change or broken chain, a wrong or
  missing actor, a null batter in the suffix, or when `original` has no play other than a
  pure skip (an all-skip group).

`outcomes(plays, normalize=True)` drops only the marked plays from the active portion, then
runs every existing check (batter change, duplicate runner, kunnari, actor attribution) on
it. The input frame is not changed and the appearance key is kept; callers that need the raw
rows (rotation, tactics) keep using `plays`, and `plays[trailing_skips(plays)]` lists the
trimmed ones. Real changes, returns, broken chains and ambiguous evidence stay
`batter_changed`/quarantined. A verified skip is state-neutral, so the final snapshot, outs and
live/non-attempt status of the active portion are those of the full appearance: an otherwise
identical out, wound, hold, advance or score gets the same label with or without skips (tested
with one to three skipped batters). `normalize=False` reproduces 9666902 apart from the new
columns.

| column | type | meaning |
|---|---|---|
| `skips` | int8 | trailing-skip plays trimmed from the appearance (0 if none) |
| `normalized` | bool | skips > 0 |

Archive skip rows carry the skipped player's ID in `actors`. NO_ACTOR only means that "skip"
gives no label: an untrimmed skip row with an actor cannot be aligned and sets `unaligned`.

`skip_changes(raw, normalized)` compares `outcomes(plays, normalize=False)` with the default
run (both re-labelled from the plays, optionally `link()`ed) and counts, by year, origin and
isolation, every record that was normalized or changed resolution, attempt, dest, reason or
quarantine: `year, origin, isolated, normalized, changed, resolution_raw, resolution,
reason_raw, reason, eligible_raw, eligible, n`. `eligible` mirrors the first #7 adapter
checks (linked, usable, isolated, unquarantined, advance/score/out/wound); #7 still applies its
own batter and context checks. Prior examples are not re-admitted wholesale: a normalized
record enters only if the re-run labelling of its active portion passes.

### Entry into the #7 adapter

Checked read-only against `joint_advance.adapt()` at #7 head 23955f3. It keeps only linked,
usable, isolated, unquarantined advance/score/out/wound rows and counts the first failing
check per year and origin in this order: not_linked, not_usable, multi_runner, quarantined,
unresolved, hold, batter_mismatch, missing_id, invalid_context. Therefore:

* batter_changed and kunnari_contradicted records never enter #7. Isolated ones are counted as
  `quarantined` (multi-runner ones as `multi_runner`).
* unaligned_actors, run_shortfall and unlinked_run records never enter. Isolated ones are
  counted as `unresolved`.
* A starting runner who scores alongside a verified kunnari enters as `score` (1).

`compare()` `exclusions` counts each record by its own reason (by year, origin and isolation),
so both quarantined groups are visible with counts in `exclusions.csv`. `adapt` reads none of
the new columns. #7 changes that recognise unknown columns by name should treat `kunnari`,
`marker`, `evidence`, `labels` and `batters` as known audit columns, not as flags: `kunnari=1`
marks a verified, accepted play.

Round 3: checked read-only against #7 head 2330dfe. Its `KNOWN` set already lists `kunnari`,
`marker`, `evidence`, `labels` and `batters`. The new `skips` and `normalized` columns are not
in `KNOWN` but do not match its `FLAG` pattern
(`quarantin|ambig|flag|conflict|suspect|chang|mismatch|attribut|kunnari|warn`), so `flags()`
ignores them and they never exclude a row. A normalized record enters #7 exactly like any other
record with the same resolution. #7 may add both to `KNOWN` for clarity.

### Private-data command (owner only)

```powershell
$env:PYTHONPATH = "src"
# Normalized run (default): also writes skip_changes.csv (raw vs normalized).
python -m pesisresearch.runner_outcomes --first 2021 --last 2026
# Raw before-run, reproducing the round-2 selection (skips = 0, normalized = False).
python -m pesisresearch.runner_outcomes --first 2021 --last 2026 --raw
```

Each run writes a new `RunnerOutcomes_<stamp>` research snapshot containing:

* `outcomes.parquet`: RECORD plus the link columns. RECORD adds `marker`, `kunnari`,
  `evidence`, `batters`, `skips` and `normalized` and renames the old `evidence` to `labels`.
* `confusion.csv`, `opportunities.csv`, `exclusions.csv` and `multi.csv`.
* `skip_changes.csv` (normalized run only): the `skip_changes` schema above.
* `report.md` (mode and number of normalized records) and `manifest.json`.

Historical results are pending.
