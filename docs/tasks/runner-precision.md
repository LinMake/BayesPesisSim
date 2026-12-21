# Quantify Monte Carlo noise in paired accuracy and bet decisions

> Archived development brief. See the [integrated runbook](../runner-runbook.md) for current instructions.

## Implementation request

Build simulation_precision.py as a standalone report on repeated paired forecasts. Input columns game_id, day, year, result, model, seed, trials, prob, optional odds_home and odds_away. Require a complete unique fixture × model × independent seed grid, matched trial counts within comparisons, aligned outcomes and valid probabilities. Refuse silent inner joins. Adapt the annual forecast CSVs produced by event_study and document how to supply true independent random-stream identifiers. Inspect second.synchronized carefully. Its first seed depends on year and offset, so changing only the run label or the year-encoded seed does not establish independent replications.

Report per-seed and pooled-probability log loss, Brier, AUC and accuracy. Separate between-seed variation in paired score differences from date-cluster bootstrap uncertainty on seed-averaged probabilities. Do not count repetitions as additional fixtures. Include per-fixture probability spread and the fraction of side/skip decisions that change across seeds under a 10% minimum expected edge using both offered prices. Reuse the repository's betting convention. Odds are optional. No bankroll optimization.

Use synthetic forecasts with identical controls, opposite seed effects, prices around threshold, missing pairs, conflicting results, invalid prices and missing odds. Verify averaging probabilities before scoring differs from averaging losses. Document a private-data run plan with disjoint seed ranges, paired models, trial counts and failure checks. Do not change global seed behavior.

## Working agreement

Implement on this PR's head branch. This draft contains a work brief with offline test requirements, no implementation. Read docs/studies/ability-method.md and tests/test_matchups.py. Current isolated runner identification is 78.35%, 9.60% and 0.20% on bases 1–3. Preserve the existing benchmark. Keep the scope to runner identity, with no change to batting, joker, pitcher, betting or stopping rules.

Use Python 3.10 from a fresh clone. Run `python -m pip install -e .` and `python -m unittest discover -s tests -v`. Use in-memory inputs or temporary files. No local.yaml, external archives, output snapshots, odds, credentials or absolute paths are available. Add offline unittest cases, explain assumptions and give the exact command and expected output schema for subsequent private-data validation. Report tests run and any skips in the PR. Leave historical results pending. Do not commit generated research outputs or merge.


Use a new module under src/pesisresearch and a uniquely named test file. Leave sibling PRs unmerged. For cross-branch checks use a disposable worktree and record the exact revisions tested. If blocked by a sibling, document the missing interface and continue with an independent PR. Keep the draft open for review.
