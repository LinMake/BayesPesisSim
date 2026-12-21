# Track simulated runner identities using sampled joint movements

> Archived development brief. See the [integrated runbook](../runner-runbook.md) for current instructions.

## Implementation request

Add opt-in tracking to conditional.turn, games and second.synchronized and a separate research entry point using matchups.py. Compile the shared lookup into compact Numba-friendly arrays before simulation. After a complete transition is accepted, sample one joint assignment and map sources through the previous owners and current batting slot into scratch storage. Slot 12 remains unknown. Clear identities between halves and games. Use an independent deterministic random stream keyed by fixture, replication and turn so identity draws never consume engine random numbers. Preserve the disabled path and avoid per-play heap allocations.

Allow tests to inject a tiny synthetic lookup. For real runs accept an exported row file and lazily call movement_model.fit_lookup(rows, year) for each fold once the estimator branch lands. Do not require siblings for standalone tests. Document merge order. Provide a tracking-only placebo and separate Run1, Run2, Run3 comparisons against their original counterparts. Keep full Reach, seed 42, 10,000 trials and existing evaluation and bankroll settings. Record known/unknown and fallback counts by base and year. Do not promote a model.

Acceptance tests must exercise the actual compiled simulation path with synthetic inputs. Verify exact unchanged scores with tracking enabled and zero matchup effects, reproducible sampling across chunks, both alternatives for (3,13), scoring, unknown source propagation, no stale identities after terminal transitions and unchanged fallback for missing keys. Include a sequence advancing a known runner from first through third. Leave private archive replication and numerical performance conclusions to the owner.

## Working agreement

Implement on this PR's head branch. This draft contains a work brief and synthetic fixture, no implementation. Read docs/studies/ability-method.md and tests/test_matchups.py. Current isolated runner identification is 78.35%, 9.60% and 0.20% on bases 1–3. Preserve the existing benchmark. Keep the scope to runner identity, with no change to batting, joker, pitcher, betting or stopping rules.

Use Python 3.10 from a fresh clone. Run `python -m pip install -e .` and `python -m unittest discover -s tests -v`. Use in-memory inputs or temporary files. No local.yaml, external archives, output snapshots, odds, credentials or absolute paths are available. Add offline unittest cases, explain assumptions and give the exact command and expected output schema for subsequent private-data validation. Report tests run and any skips in the PR. Leave historical results pending. Do not commit generated research outputs or merge.

## Shared contract

Paths below are relative to src/pesisresearch. Each branch is independently testable. Use the accompanying JSON as synthetic examples. Do not import an unmerged sibling module at module import time. Use dependency injection or deferred imports for integration.

One observation is a regulation appearance. State s = 8 * outs + occupancy bitmask (first=1, second=2, third=4). Accepted item = 25 * runs + t where t=24 ends the half and otherwise t is the next state. For each of three destination bases, the source code is 0 for empty, 1–3 for the corresponding pre-play base, 4 for the batter and -1 for unresolved. No player IDs in model keys. Terminal transitions clear all bases. Never duplicate a source, move a runner backwards, pass a surviving runner, invent an identity for an unknown source or condition on future play information. Source 4 is behind every original runner. Keep ambiguous or inconsistent evidence visible in audit counts.

The training frame has integer year, game_id, s, item, src1, src2, src3 and boolean valid. Keep appearance keys for traceability. The portable lookup is a dict keyed by (s, item) with values (sources, cdf), arrays of shapes (K,3) int8 and (K,) float64. Each row is a complete joint assignment. The CDF ends at 1.0. Missing keys mean use the existing conservative next_owners fallback. Synthetic JSON contains fixture rows, not claimed observations.

Fixture: `docs/tasks/runner-simulate.json`. Related branches: research/runner-extract, research/runner-estimate, research/runner-simulate. Merge extraction and estimation before simulator integration.
