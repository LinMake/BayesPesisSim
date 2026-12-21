# Extract and audit runner movements from replay snapshots

## Implementation request

Implement movement_rows.py with build_rows(states, plays) returning a pandas frame following the shared contract. Follow matchups.examples, hitter.evidence and turns.HALF for the real columns. Join on HALF plus appearance, order by sequence within appearance and use the first before and last after snapshots including batter. Verify agreement with the state's mask, runs, destination and terminal convention. Exclude non-regulation and unsupported modes consistently with hitter.evidence. Keep invalid rows with an explicit reason and no usable label. Detect incomplete linkage, duplicate sequences, conflicting actors and substitutions. Do not equate an absent runner with a confirmed out or score.

Add a local-only export command reading MODEL/states.parquet and REPLAY/plays parquet partitions via existing config when invoked. Write a new snapshot with the rows, reason counts and coverage by year and base. Avoid loading private files on import.

Acceptance tests must construct synthetic raw frames using the repository column names and recover the attached example labels. Include shuffled multi-play appearances, identical appearance counters across halves, wounds, a scoring play with a newly occupied first, terminal bases, missing actors, duplicate ids and invalid destinations. Verify no cross-half joins and input-order invariance. Document any source fields that require later archive verification.

## Working agreement

Implement on this PR's head branch. This draft contains a work brief and synthetic fixture, no implementation. Read docs/studies/ability-method.md and tests/test_matchups.py. Current isolated runner identification is 78.35%, 9.60% and 0.20% on bases 1–3. Preserve the existing benchmark. Keep the scope to runner identity, with no change to batting, joker, pitcher, betting or stopping rules.

Use Python 3.10 from a fresh clone. Run `python -m pip install -e .` and `python -m unittest discover -s tests -v`. Use in-memory inputs or temporary files. No local.yaml, external archives, output snapshots, odds, credentials or absolute paths are available. Add offline unittest cases, explain assumptions and give the exact command and expected output schema for subsequent private-data validation. Report tests run and any skips in the PR. Leave historical results pending. Do not commit generated research outputs or merge.

## Shared contract

Paths below are relative to src/pesisresearch. Each branch is independently testable. Use the accompanying JSON as synthetic examples. Do not import an unmerged sibling module at module import time. Use dependency injection or deferred imports for integration.

One observation is a regulation appearance. State s = 8 * outs + occupancy bitmask (first=1, second=2, third=4). Accepted item = 25 * runs + t where t=24 ends the half and otherwise t is the next state. For each of three destination bases, the source code is 0 for empty, 1–3 for the corresponding pre-play base, 4 for the batter and -1 for unresolved. No player IDs in model keys. Terminal transitions clear all bases. Never duplicate a source, move a runner backwards, pass a surviving runner, invent an identity for an unknown source or condition on future play information. Source 4 is behind every original runner. Keep ambiguous or inconsistent evidence visible in audit counts.

The training frame has integer year, game_id, s, item, src1, src2, src3 and boolean valid. Keep appearance keys for traceability. The portable lookup is a dict keyed by (s, item) with values (sources, cdf), arrays of shapes (K,3) int8 and (K,) float64. Each row is a complete joint assignment. The CDF ends at 1.0. Missing keys mean use the existing conservative next_owners fallback. Synthetic JSON contains fixture rows, not claimed observations. 

Fixture: `docs/tasks/runner-extract.json`. Related branches: research/runner-extract, research/runner-estimate, research/runner-simulate. Merge extraction and estimation before simulator integration.

## Implementation

`pesisresearch.movement_rows.build_rows(states, plays)` returns one row per regulation state row
(period < 2, games 76284 and 76412 excluded as in `hitter.evidence`), sorted by the appearance keys.
Plays join on `turns.HALF + ["appearance"]` only, so equal appearance counters in different halves
never mix. Within an appearance plays are ordered by `sequence`. The first play's before snapshot
and the batter (first non-missing, as in the state table) define the sources. The last play's after
snapshot defines the destinations. A player ID on a destination base is matched against the pre-play
bases (1–3) and the batter (4); an empty base is 0 and any other ID is -1. Terminal items (t = 24)
clear all bases and skip destination checks. Absent pre-play participants are counted in `absent`
but never classified as outs, scores or wounds.

Columns: `game_id, period, inning, turn, appearance, year, s, t, runs, item, src1, src2, src3,
valid, reason, plays, absent`. `reason` is `ok` for valid rows, otherwise the first failing check in
`REASONS`: duplicate_appearance, unlinked, duplicate_sequence (a game/sequence pair repeated
anywhere), broken_chain (a play's before snapshot differs from the previous play's after snapshot),
batter_conflict (several batters or a different state batter), duplicate_id, missing_actors (base
snapshot changed without actors), conflicting_actors (non-numeric actors or an actor who was
neither a pre-play runner nor the batter), mask_mismatch, outs_mismatch, runs_mismatch,
destination_mismatch, censored (`usable` false), unknown_runner (substitution or unlinked ID),
backward, passing, runs_exceed_departures, outs_exceed_departures (runs plus added outs
exceed the participants who left the bases). Invalid rows carry -1 in all three sources. `absent` is
missing for terminal and unlinked rows.

### Private-data command

From the project root with the configured outputs:

```powershell
$env:PYTHONPATH = "src"
python -m pesisresearch.movement_rows
```

It reads `MODEL/states.parquet` and the 2021–2026 `REPLAY/plays/*.parquet` partitions only when run
and writes `outputs/research/RunnerMovements_<stamp>/` with `rows.csv` (columns above),
`reasons.csv` (`year, reason, n`), `coverage.csv` (`year, base, occupied, valid, batter, runner,
share`: non-terminal rows whose destination base is occupied, valid ones and their source kind),
`report.md` and `manifest.json`. Historical results remain pending.

### Fields needing archive verification

Read by existing research code against the archive: HALF keys, `appearance`, `sequence`, `batter`,
the three before columns, `first_after`, `actors`, `runs_added`, `outs_added`, `outs_after` and, in
states.parquet, `year, s, t, runs, mask, usable, batter, period`. Only present in
`reconstruction.replay.FIELDS` and so unverified against the stored partitions: `second_after`,
`third_after`, `outs_before`. The command checks `outs_before` and `outs_after` only when a
partition contains them. states.parquet has no `valid` column. That flag comes from
`hitter.evidence`, and these rows define their own. `half_before` and `half_after` are running half
scores, not half identifiers, and are unused. The participant check assumes `actors` lists the
moving runner or batter of each event, as `replay` writes it.
