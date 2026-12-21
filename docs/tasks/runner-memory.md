# Test within-season updating and offseason regression separately

> Archived development brief. See the [integrated runbook](../runner-runbook.md) for current instructions.

## Implementation request

Implement runner_memory.py for a single-skill temporal experiment. Work independently on synthetic resolved runner opportunities with game_id, date, year, origin, runner, success (0/1) and a frozen context probability. The real adapter must require an as-of timestamp for supplied context forecasts strictly before the match date. Never compute context from the held-out result. Use a transparent one-dimensional logit effect grid with a documented normal prior, stable normalization and posterior predictive probabilities.

Compare a frozen preseason estimate, expanding daily update, elapsed-day decay of accumulated evidence within a season, and offseason retention of evidence. Vary one component per comparison. Predeclare settings and report all results. Forecast all games on a calendar date before ingesting any outcomes that day. Apply offseason retention once per missed season boundary, with no duplicate holiday decay. Explicitly define elapsed time and behavior for gaps. Keep the existing Reach study unchanged.

Test same-day permutation invariance, changing future outcomes, a debut, a player absent for two seasons, no-decay equivalence to a batch fit, retention zero reverting to prior and posterior normalization after long histories. Add annual early/late diagnostics with a predeclared cutoff, counts and paired scores. Explain the difference between evidence discounting and a latent random walk. No match-level performance claims.

## Working agreement

Implement on this PR's head branch. This draft contains a work brief with offline test requirements, no implementation. Read docs/studies/ability-method.md and tests/test_matchups.py. Current isolated runner identification is 78.35%, 9.60% and 0.20% on bases 1–3. Preserve the existing benchmark. Keep the scope to runner identity, with no change to batting, joker, pitcher, betting or stopping rules.

Use Python 3.10 from a fresh clone. Run `python -m pip install -e .` and `python -m unittest discover -s tests -v`. Use in-memory inputs or temporary files. No local.yaml, external archives, output snapshots, odds, credentials or absolute paths are available. Add offline unittest cases, explain assumptions and give the exact command and expected output schema for subsequent private-data validation. Report tests run and any skips in the PR. Leave historical results pending. Do not commit generated research outputs or merge.


Use a new module under src/pesisresearch and a uniquely named test file. Leave sibling PRs unmerged. For cross-branch checks use a disposable worktree and record the exact revisions tested. If blocked by a sibling, document the missing interface and continue with an independent PR. Keep the draft open for review.
