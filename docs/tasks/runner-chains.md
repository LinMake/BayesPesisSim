# Measure how runner identity errors accumulate across a half-inning

> Archived development brief. See the [integrated runbook](../runner-runbook.md) for current instructions.

## Implementation request

Build movement_chains.py. #3 scores one appearance with correct starting identities. Here feed predictions forward until the end of each half. Accept a lookup argument so the tests can use a hand-built dict. For the real CLI defer importing #3's fit_lookup until execution. Read #1 rows ordered by game_id, period, inning, turn, appearance. Reject duplicate keys. Require a traceable order and detect gaps or state discontinuities.

Use unique appearance tokens for batters. Maintain two separate paths. Use observed source labels only on the truth path. The estimate gets the accepted state/item sequence and its own previous estimates, never the truth identities. Sample a complete joint assignment using reproducible half-specific seeds, with conservative fallback as in #2. Compare to conservative tracking throughout. Report known, correct, confidently wrong and unknown per base, chain depth and year, with denominators. Never score unknown=unknown as correct. Censor untraceable truth after gaps until a documented reset, and report exclusions. Clear at half boundaries.

Test a multi-step first-to-third sequence, a wrong assignment that stays wrong on the next play, a missed runner, a terminal transition, two games with repeated counters and a discontinuity. Shuffling games must preserve estimates. Changing future labels must not affect earlier predictions. Document why conditioning on accepted items is a diagnostic only.

## Working agreement

Implement on this PR's head branch. This draft contains a work brief with offline test requirements, no implementation. Read docs/studies/ability-method.md and tests/test_matchups.py. Current isolated runner identification is 78.35%, 9.60% and 0.20% on bases 1–3. Preserve the existing benchmark. Keep the scope to runner identity, with no change to batting, joker, pitcher, betting or stopping rules.

Use Python 3.10 from a fresh clone. Run `python -m pip install -e .` and `python -m unittest discover -s tests -v`. Use in-memory inputs or temporary files. No local.yaml, external archives, output snapshots, odds, credentials or absolute paths are available. Add offline unittest cases, explain assumptions and give the exact command and expected output schema for subsequent private-data validation. Report tests run and any skips in the PR. Leave historical results pending. Do not commit generated research outputs or merge.


Use a new module under src/pesisresearch and a uniquely named test file. Leave sibling PRs unmerged. For cross-branch checks use a disposable worktree and record the exact revisions tested. If blocked by a sibling, document the missing interface and continue with an independent PR. Keep the draft open for review.

## Shared contract

Paths below are relative to src/pesisresearch. Each branch is independently testable. Use the accompanying JSON as synthetic examples. Do not import an unmerged sibling module at module import time. Use dependency injection or deferred imports for integration.

One observation is a regulation appearance. State s = 8 * outs + occupancy bitmask (first=1, second=2, third=4). Accepted item = 25 * runs + t where t=24 ends the half and otherwise t is the next state. For each of three destination bases, the source code is 0 for empty, 1–3 for the corresponding pre-play base, 4 for the batter and -1 for unresolved. No player IDs in model keys. Terminal transitions clear all bases. Never duplicate a source, move a runner backwards, pass a surviving runner, invent an identity for an unknown source or condition on future play information. Source 4 is behind every original runner. Keep ambiguous or inconsistent evidence visible in audit counts.

The training frame has integer year, game_id, s, item, src1, src2, src3 and boolean valid. Keep appearance keys for traceability. The portable lookup is a dict keyed by (s, item) with values (sources, cdf), arrays of shapes (K,3) int8 and (K,) float64. Each row is a complete joint assignment. The CDF ends at 1.0. Missing keys mean use the existing conservative next_owners fallback. Synthetic JSON contains fixture rows, not claimed observations.

Fixture: `docs/tasks/runner-chains.json`.
