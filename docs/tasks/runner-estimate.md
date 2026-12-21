# Estimate joint runner assignments and validate them chronologically

> Archived development brief. See the [integrated runbook](../runner-runbook.md) for current instructions.

## Implementation request

Implement movement_model.py with fit_lookup(rows, year) returning the shared dict. Fit only valid rows strictly earlier than year. Use transparent empirical joint assignment counts with deterministic ordering and a documented support threshold. Never smooth into impossible moves. Reject malformed labels and report sparse/unseen transitions separately. Include a helper to score the full distribution and each destination, handling unsupported outcomes explicitly.

Provide an offline CLI accepting an exported rows file. For 2023–26 annual folds compare with conditional.next_owners on identical held-out transitions using oracle pre-play identities. Report coverage, accuracy among identified, correct per eligible base, joint exact match and probabilistic Brier score. Separate abstentions and wrong predictions. Distinguish oracle-input evaluation from tracking over entire halves. Provide reproducible report output and an example invocation in docs.

Acceptance tests must use the attached frame plus generated repetitions. Check the two alternatives for (3,13), unequal counts, normalization, support thresholds, terminal transitions and fallback. Changing all labels in the forecast year or later must leave the fitted lookup unchanged. Hand-check held-out denominators and a known Brier score. No downstream match tuning.

## Working agreement

Implement on this PR's head branch. This draft contains a work brief and synthetic fixture, no implementation. Read docs/studies/ability-method.md and tests/test_matchups.py. Current isolated runner identification is 78.35%, 9.60% and 0.20% on bases 1–3. Preserve the existing benchmark. Keep the scope to runner identity, with no change to batting, joker, pitcher, betting or stopping rules.

Use Python 3.10 from a fresh clone. Run `python -m pip install -e .` and `python -m unittest discover -s tests -v`. Use in-memory inputs or temporary files. No local.yaml, external archives, output snapshots, odds, credentials or absolute paths are available. Add offline unittest cases, explain assumptions and give the exact command and expected output schema for subsequent private-data validation. Report tests run and any skips in the PR. Leave historical results pending. Do not commit generated research outputs or merge.

## Shared contract

Paths below are relative to src/pesisresearch. Each branch is independently testable. Use the accompanying JSON as synthetic examples. Do not import an unmerged sibling module at module import time. Use dependency injection or deferred imports for integration.

One observation is a regulation appearance. State s = 8 * outs + occupancy bitmask (first=1, second=2, third=4). Accepted item = 25 * runs + t where t=24 ends the half and otherwise t is the next state. For each of three destination bases, the source code is 0 for empty, 1–3 for the corresponding pre-play base, 4 for the batter and -1 for unresolved. No player IDs in model keys. Terminal transitions clear all bases. Never duplicate a source, move a runner backwards, pass a surviving runner, invent an identity for an unknown source or condition on future play information. Source 4 is behind every original runner. Keep ambiguous or inconsistent evidence visible in audit counts.

The training frame has integer year, game_id, s, item, src1, src2, src3 and boolean valid. Keep appearance keys for traceability. The portable lookup is a dict keyed by (s, item) with values (sources, cdf), arrays of shapes (K,3) int8 and (K,) float64. Each row is a complete joint assignment. The CDF ends at 1.0. Missing keys mean use the existing conservative next_owners fallback. Synthetic JSON contains fixture rows, not claimed observations.

Fixture: `docs/tasks/runner-estimate.json`. Related branches: research/runner-extract, research/runner-estimate, research/runner-simulate. Merge extraction and estimation before simulator integration.
