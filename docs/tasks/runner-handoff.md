# Build an offline integration check and local validation runbook

## Implementation request

Coordinate the runner studies after the individual branches are implemented. Create a standalone synthetic smoke test and a user-facing runbook for a fresh checkout. Do not merge any PR. Use a disposable local integration branch or worktree to test compatible heads together if available. Commit only the checks and documentation on this branch. Provide a standalone schema test on this branch and a separate explicit integration command that fails clearly when required implementations are missing. Never mark missing dependencies as a successful integration test.

Build a tiny replay with at least two training seasons and a later evaluation season. Exercise extraction → validity audit → chronological lookup → chain scoring → the simulator's actual compiled owner update. Cover a scoring play, ambiguous sources, a terminal clear, unknown fallback and an unseen transition. Show that a zero-effect placebo leaves original match scores unchanged under matched seeds. Ensure historical labels cannot reach forecast inputs. Document exact observed APIs and flag any incompatibilities on the respective PRs. Keep later joint and temporal event experiments separate from simulator integration.

Write a PowerShell runbook for the owner using the existing bayespesis environment and repository-relative paths. Include preflight inputs, invocation order, output names, expected schemas, controls, exclusions and how to reproduce 2023–26 accuracy plus 2025–26 bankroll checks after local data become available. Distinguish the 900 match forecast set from regulation-only structural subsets. No synthetic data in real output directories. Include a checklist of pending empirical gates and a clear rollback to the untouched Player and Reach paths.

## Working agreement

Implement on this PR's head branch. This draft contains a work brief with offline test requirements, no implementation. Read docs/studies/ability-method.md and tests/test_matchups.py. Current isolated runner identification is 78.35%, 9.60% and 0.20% on bases 1–3. Preserve the existing benchmark. Keep the scope to runner identity, with no change to batting, joker, pitcher, betting or stopping rules.

Use Python 3.10 from a fresh clone. Run `python -m pip install -e .` and `python -m unittest discover -s tests -v`. Use in-memory inputs or temporary files. No local.yaml, external archives, output snapshots, odds, credentials or absolute paths are available. Add offline unittest cases, explain assumptions and give the exact command and expected output schema for subsequent private-data validation. Report tests run and any skips in the PR. Leave historical results pending. Do not commit generated research outputs or merge.


Use a new module under src/pesisresearch and a uniquely named test file. Leave sibling PRs unmerged. For cross-branch checks use a disposable worktree and record the exact revisions tested. If blocked by a sibling, document the missing interface and continue with an independent PR. Keep the draft open for review.


## Full-day work order

Start by reading this queue. Complete the highest priority unfinished item first. Continue across PRs without waiting for review. Work on each existing head branch, never main. Keep changes isolated, and never overwrite another contributor's edits. If time runs short, finish the active tests and record what remains.

1. Core runner tracking. #1 extract replay labels → #4 independent validity audit → #3 fit chronological empirical lookup → #2 simulator integration → #5 evaluate propagated identities. The lookup is empirical, with no Bayesian smoothing in this first baseline. Keep the shared source codes and tuple ordering identical. Preserve the original forecast path. Run the core integration smoke test in this PR as soon as these parts are available.
2. Event research. #6 classify outcomes by actor → #7 joint hierarchical effects. In #6 retain or document a safe join to year, date, game_id, appearance keys, origin, outs, slot, batter, runner, pitcher and opp. Carry confirmed-attempt status separately from classified resolutions. Avoid attributing outcomes to the wrong teammate.
3. Independent experiments. #8 temporal evidence updates and #9 paired simulation uncertainty can be implemented at any point with synthetic inputs. They are good fallback tasks if another PR is blocked. Do not select or promote a model using synthetic results.
4. Finish this handoff. Record branch names, commits, commands, actual pass/fail/skip counts, unresolved issues and owner-only runs. Separate results verified in a fresh clone from results verified only on a temporary combination of heads. Do not push an integration branch, merge PRs or require access to the owner's computer.

## Implementation

`tests/test_runner_handoff.py` runs on this branch alone. It checks the shared contract on the
bundled fixture rows, hand-built lookups and compiled arrays. It also checks that the synthetic
replay is internally consistent and that the command reports missing modules, APIs and failed
stages as failures (exit 2 or 1, never 0). It imports no sibling module.

`python -m pesisresearch.runner_integration [--events]` is the explicit integration check. It
imports the sibling modules only after checking that each required module, function and
parameter exists. It builds a synthetic replay in memory: 2021–22 for training and 2023 for
evaluation, with a scoring two-play appearance, ambiguous sources, terminal clears, sparse and
unseen keys, and invalid labels. It then runs these stages:

- #1 extraction: label recovery, order invariance and a CSV round trip readable by #3, #5 and #2.
- #4 audit, with a cross-check against the #3 legality guard.
- #3 lookup: support, ambiguity and fallback keys.
- Leakage checks. Perturbing evaluation labels, or re-extracting altered evaluation replays,
  leaves the lookup unchanged. Perturbing training labels changes it.
- #5 chains.
- #2 compile_lookup, fold_lookup and track_owners: scoring, ambiguity, terminal, missing key and
  unseen key.
- A deterministic `turn` half in which the lookup changes a real outcome.
- A zero-effect placebo. `games` and `synchronized` scores are identical to the original path
  under matched seeds.

`--events` adds a schema smoke check of #6 `outcomes`/`link` into #7 `adapt`, kept apart from
the simulator. The command writes no files.

Exit codes: 0 `INTEGRATION PASSED`, 1 a failed check (later stages are skipped), 2 missing
implementations (nothing runs). `NOTE` lines report contract divergences between siblings. They
are not counted as passes.

See [the local validation runbook](../runner-runbook.md) for the private-data sequence.
