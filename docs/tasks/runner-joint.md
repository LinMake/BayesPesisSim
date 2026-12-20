# Estimate runner, batter and pitcher contributions jointly

## Implementation request

Build joint_advance.py as an offline event experiment. Use a frame with year, game_id, origin (1–3), outs, slot (1–12), batter, runner, pitcher, opp, outcome. Map only verified advance/score to 1 and runner out/wound to 0. Exclude holds and unresolved with counts. This estimates success among classified resolutions, not attempt probability. Consume the runner-outcomes branch's eventual export via a documented adapter or use synthetic frames directly. Check actual field names before integration.

For each origin fit a context-only logistic baseline, then add batter, runner, pitcher and defense random intercepts one at a time in a shared likelihood. Use Gaussian priors with fixed documented scales and sparse design matrices. Use an identifiable intercept and centered effects. Specify whether using MAP or a posterior approximation, check convergence and handle unseen players with neutral effects. No matching on realized test outcomes. Fit strictly before the prediction year and score identical eligible folds for 2023–26. Report log loss, Brier, AUC, accuracy, calibration, counts and unseen rates. Report undefined metrics for one-class samples. Compare to separately estimated marginal effects on the same eligibility set. No match integration or production promotion.

Generate deterministic crossed player/opponent data. Test recovery of direction on strong known effects, shrinkage for rare IDs, row-order invariance, no held-out leakage, zero-history handling and collinear pitcher/defense cases. Document identifiability limits and how to run on the eventual local export.

## Working agreement

Implement on this PR's head branch. This draft contains a work brief with offline test requirements, no implementation. Read docs/studies/ability-method.md and tests/test_matchups.py. Current isolated runner identification is 78.35%, 9.60% and 0.20% on bases 1–3. Preserve the existing benchmark. Keep the scope to runner identity, with no change to batting, joker, pitcher, betting or stopping rules.

Use Python 3.10 from a fresh clone. Run `python -m pip install -e .` and `python -m unittest discover -s tests -v`. Use in-memory inputs or temporary files. No local.yaml, external archives, output snapshots, odds, credentials or absolute paths are available. Add offline unittest cases, explain assumptions and give the exact command and expected output schema for subsequent private-data validation. Report tests run and any skips in the PR. Leave historical results pending. Do not commit generated research outputs or merge.


Use a new module under src/pesisresearch and a uniquely named test file. Leave sibling PRs unmerged. For cross-branch checks use a disposable worktree and record the exact revisions tested. If blocked by a sibling, document the missing interface and continue with an independent PR. Keep the draft open for review.

