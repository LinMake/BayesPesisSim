# Build an offline integration check and local validation runbook

> Archived development brief. See the [integrated runbook](../runner-runbook.md) for current instructions.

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
bundled fixture rows, hand-built lookups and compiled arrays, and the read-back comparison
`same_rows` (int32 written, int64 read; negative controls for changed values, lossy casts,
floats, missing values, booleans, row order and labels). It also checks that the synthetic
replay is internally consistent, that its kunnari markers are aligned as intended, and that the
command reports missing modules, APIs and failed stages as failures (exit 2 or 1, never 0). It
imports no sibling module.

`python -m pesisresearch.runner_integration [--events]` is the explicit integration check. It
imports the sibling modules only after checking that each required module, function and
parameter exists (including `validate_assignment(kunnari=, technical=)`, `reason(kunnari=)`,
`build_rows(credit=)` and `track(audit_fn=)`). It builds a synthetic replay in memory: 2021–22
for training and 2023 for evaluation. Besides the round-1 halves (scoring two-play appearance,
ambiguous sources, terminal clears, sparse and unseen keys, invalid labels), every game has six
kunnari halves: (0,29), (3,62) and (1,54) with `löi kunnarin!` aligned to the batter, each
followed by a next batter who either leaves the hitter on third or brings him home. The first
game of each season adds unaligned, missing and contradicted kunnari evidence, an ordinary
technical out (1,9), the impossible (0,9,[4,0,0]) with and without a technical action, and a
batter change inside an appearance. Validity comes from #1 only. The expected labels are
used for comparison and never enter the pipeline. Stages:

- #1 extraction: labels, reasons and evidence columns recovered, verified kunnari only with a
  batter-aligned marker, item runs equal to replay runs, order invariance, `compare` and
  `transitions` against `credit=False`, `batter_conflicts`, and a CSV round trip readable by
  #3, #5 and #2 (integral columns compared after type, range and missing-value checks).
- #4/#3 audit: #1 validity, #4 `validate_assignment` and #3 `reason` agree on every row decided
  by accounting (raw sources with each row's own evidence). (0,9,[4,0,0]) is rejected by all
  three, and with a technical action it becomes `technical_out`/`technical_review`. #4 and #3
  agree on every complete tuple with kunnari 0 and 1. The `prefilter` finds no potential false
  exclusions, and hand-accepting the disputed rows is caught by both.
- #3 lookup: support, ambiguity and fallback keys. The learned kunnari keys hold only
  [0,0,4], and they disappear without the credit. Leakage checks: perturbing evaluation labels
  or evidence, or re-extracting altered evaluation replays, leaves the lookup unchanged, while
  perturbing training labels changes it.
- #5 chains: the kunnari batter is tracked on third and through the next play, disputed rows
  censor truth, #3 `audit` as `audit_fn` censors no accepted row, and `compare` against the
  `credit=False` export adds third-base units and removes none.
- #2: compile_lookup, fold_lookup and track_owners (scoring, kunnari, ambiguity, terminal,
  missing and unseen keys). Deterministic `turn` halves on the learned kunnari keys: the next
  batter sees the hitter on third, runs equal the accepted items' runs (no duplicate score),
  no fallback is used, and zero effects are identical with and without tracking. The fallback
  lookup loses the hitter. A zero-effect placebo: `games` and `synchronized` scores are
  identical to the original path under matched seeds.

`--events` adds #6 `outcomes`/`link` into #7 `adapt`, `reasons`, `funnel` and `common`, kept
apart from the simulator. It checks the round-two columns, that runner scores plus the
kunnari equal the runs on kunnari plays, that contradicted kunnari and batter changes are
quarantined (own outs stand), that the verified kunnari scorer is kept and batter_changed
excluded, and that the funnel sums to its total. The command writes no files outside a
temporary directory.

Exit codes: 0 `INTEGRATION PASSED`, 1 a failed check (later stages are skipped), 2 missing
implementations (nothing runs). `NOTE` lines report how each rejection maps across #1, #4 and
#3. They are not counted as passes.

See [the local validation runbook](../runner-runbook.md) for the private-data sequence and the
archive diagnostics.
