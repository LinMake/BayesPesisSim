# Separate advancement, holds, wounds, outs and scoring by actor

## Implementation request

Implement runner_outcomes.py, a standalone training-label audit. Read replay plays using the columns in hitter.evidence, turns.annotate and matchups.examples. Group using HALF plus appearance and order by sequence. Produce one record per initially occupied base keyed by appearance and origin. Track the actual starting runner across snapshots and actor-linked actions. Separate advance, score, hold, out, wound and unresolved with an evidence/reason column. Preserve the difference between confirmed attempt, confirmed non-attempt and unknown. Never infer intent from a hold or disappearance alone. Do not silently interpret an RBI, another actor's out or a terminal clear as this runner's fate.

Compare the actor label to the existing matchups.examples proxy for isolated runners. Export confusion counts, unknown fractions, exclusion reasons and opportunities by origin and year. Keep multiple-runner rows separate. Use the existing replay vocabulary and cite the source mapping in code. Keep labels out of pre-match features.

Build small raw play fixtures with a batter replacing an eliminated runner, a foul preceding a valid action, a successful scorer plus a different player's out, wound, hold, duplicate or unaligned actors and a third out. Check one record per origin, no double credit and that conflicting evidence is quarantined. No existing label definition changes.

## Working agreement

Implement on this PR's head branch. This draft contains a work brief with offline test requirements, no implementation. Read docs/studies/ability-method.md and tests/test_matchups.py. Current isolated runner identification is 78.35%, 9.60% and 0.20% on bases 1–3. Preserve the existing benchmark. Keep the scope to runner identity, with no change to batting, joker, pitcher, betting or stopping rules.

Use Python 3.10 from a fresh clone. Run `python -m pip install -e .` and `python -m unittest discover -s tests -v`. Use in-memory inputs or temporary files. No local.yaml, external archives, output snapshots, odds, credentials or absolute paths are available. Add offline unittest cases, explain assumptions and give the exact command and expected output schema for subsequent private-data validation. Report tests run and any skips in the PR. Leave historical results pending. Do not commit generated research outputs or merge.


Use a new module under src/pesisresearch and a uniquely named test file. Leave sibling PRs unmerged. For cross-branch checks use a disposable worktree and record the exact revisions tested. If blocked by a sibling, document the missing interface and continue with an independent PR. Keep the draft open for review.

