# Audit impossible runner assignments before fitting

> Archived development brief. See the [integrated runbook](../runner-runbook.md) for current instructions.

## Implementation request

Build movement_checks.py with validate_assignment(s, item, sources) returning stable reason codes (empty tuple for complete legal rows), plus a frame-level audit. Independent of #1, #3 and #2. Keep this as an independent checker so it can catch errors in those implementations. Share the output contract in docs with examples.

Check state/item bounds, exact destination occupancy, distinct sources, origin occupancy, no backward movement or passing, terminal clearing and the lower bound on participants needed for runs plus occupied destinations. Distinguish unresolved from impossible. Do not equate every disappearance with an out. Preserve valid scoring and wound cases. Check invalid numeric values before packing into int8. Return per-reason counts including overlaps and a separate total of affected rows.

Exhaustively enumerate all eight masks, destination masks and candidate tuples for zero-run transitions against an independent test oracle built by retaining ordered subsets and assigning them to occupied bases. Add scoring, terminal and unresolved cases. Verify the bundled examples pass. For s=3,item=13 reject [4,0,4], [4,0,3] and [2,0,1] for distinct reasons. Verify sorting input rows cannot change the summary. No changes to the engine.

## Working agreement

Implement on this PR's head branch. This draft contains a work brief with offline test requirements, no implementation. Read docs/studies/ability-method.md and tests/test_matchups.py. Current isolated runner identification is 78.35%, 9.60% and 0.20% on bases 1–3. Preserve the existing benchmark. Keep the scope to runner identity, with no change to batting, joker, pitcher, betting or stopping rules.

Use Python 3.10 from a fresh clone. Run `python -m pip install -e .` and `python -m unittest discover -s tests -v`. Use in-memory inputs or temporary files. No local.yaml, external archives, output snapshots, odds, credentials or absolute paths are available. Add offline unittest cases, explain assumptions and give the exact command and expected output schema for subsequent private-data validation. Report tests run and any skips in the PR. Leave historical results pending. Do not commit generated research outputs or merge.


Use a new module under src/pesisresearch and a uniquely named test file. Leave sibling PRs unmerged. For cross-branch checks use a disposable worktree and record the exact revisions tested. If blocked by a sibling, document the missing interface and continue with an independent PR. Keep the draft open for review.

## Shared contract

Paths below are relative to src/pesisresearch. Each branch is independently testable. Use the accompanying JSON as synthetic examples. Do not import an unmerged sibling module at module import time. Use dependency injection or deferred imports for integration.

One observation is a regulation appearance. State s = 8 * outs + occupancy bitmask (first=1, second=2, third=4). Accepted item = 25 * runs + t where t=24 ends the half and otherwise t is the next state. For each of three destination bases, the source code is 0 for empty, 1–3 for the corresponding pre-play base, 4 for the batter and -1 for unresolved. No player IDs in model keys. Terminal transitions clear all bases. Never duplicate a source, move a runner backwards, pass a surviving runner, invent an identity for an unknown source or condition on future play information. Source 4 is behind every original runner. Keep ambiguous or inconsistent evidence visible in audit counts.

The training frame has integer year, game_id, s, item, src1, src2, src3 and boolean valid. Keep appearance keys for traceability. The portable lookup is a dict keyed by (s, item) with values (sources, cdf), arrays of shapes (K,3) int8 and (K,) float64. Each row is a complete joint assignment. The CDF ends at 1.0. Missing keys mean use the existing conservative next_owners fallback. Synthetic JSON contains fixture rows, not claimed observations.

Fixture: `docs/tasks/runner-legality.json`.
