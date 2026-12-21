# Runner identity: local validation runbook

This runbook covers the runner identity branches (#1–#9) on the owner's computer with private
data. Run it from the checkout root in PowerShell, using the interpreter from the README. All
paths are relative to the checkout root. Historical results are pending until these runs are
complete. Nothing in the runbook changes batting, joker, pitcher, betting or stopping rules.
Player and Reach stay the benchmarks.

```powershell
$py = ".venv/Scripts/python"   # or: conda activate bayespesis; $py = "python"
$env:PYTHONPATH = (Resolve-Path src).Path
$stamp = Get-Date -Format "yyyyMMddTHHmmss"   # suffix for the --out folders below
```

## Branches and merge order

| PR | Branch | Head tested | Module | Role |
| --- | --- | --- | --- | --- |
| #1 | research/runner-extract | a4e35e2 | movement_rows | replay labels → `RunnerMovements_<stamp>/rows.csv` |
| #4 | research/runner-legality | 895911a | movement_checks | independent legality audit (console only) |
| #3 | research/runner-estimate | 637af5c | movement_model | chronological empirical lookup, per-appearance folds |
| #2 | research/runner-simulate | ceee7e7 | runner_tracking, conditional, second | opt-in sampled identities in the engine |
| #5 | research/runner-chains | e35db4c | movement_chains | identity drift across a half (diagnostic) |
| #6 | research/runner-outcomes | 53b3f4b | runner_outcomes | actor-linked runner fates (training labels) |
| #7 | research/runner-joint | 23955f3 | joint_advance | joint runner/batter/pitcher/defense effects |
| #8 | research/runner-memory | 7e07a40 | runner_memory | temporal evidence updates |
| #9 | research/runner-precision | aab7bf7 | simulation_precision | paired Monte Carlo noise |
| #10 | research/runner-handoff | this branch | runner_integration | offline integration check and this runbook |

All branches start from main 91a2555. Merge them in this order: #1, #4, #3, then #2 and #5.
Merge #6 before #7. #8 and #9 are independent. In a disposable worktree on the heads above, the
merges had no conflicts (see the PR #10 comment for the record). If a head has moved, rerun the
integration check after each merge.

```powershell
git fetch origin
git switch main; git pull --ff-only
git switch -c runner-local            # local only, never pushed
foreach ($b in "extract","legality","estimate","simulate","chains","outcomes","joint","memory","precision","handoff") {
  git merge --no-edit "origin/research/runner-$b"; if ($LASTEXITCODE) { throw "merge $b" }
}
& $py -m pip install -e .
& $py -m unittest discover -s tests -v
& $py -m pesisresearch.runner_integration --events
```

The integration command uses only synthetic in-memory data and writes no files. It exits 0
with `INTEGRATION PASSED` only when every stage ran and every check passed. It exits 2 and
lists the missing modules or APIs when an implementation is absent, and exits 1 on any failed
check. Do not continue with private data unless it passed.

## Preflight inputs

```powershell
$research = & $py -c "from bayespesissim.config import OUTPUT; print((OUTPUT / 'research').as_posix())"
Test-Path config/local.yaml
Test-Path outputs/match_sim/value/states.parquet                          # MODEL/states.parquet
Get-ChildItem outputs/reconstruction/plays -Filter "*.parquet" |
  Where-Object { [int]$_.Name.Substring(0, 4) -in 2021..2026 } | Measure-Object   # REPLAY plays
Test-Path data/odds.csv                                                   # bankroll checks only
function Latest($label) {
  Get-ChildItem $research -Directory -Filter "$($label)_*" |
    Where-Object { Test-Path (Join-Path $_.FullName "manifest.json") } |
    Sort-Object Name | Select-Object -Last 1
}
Latest third; Latest MatchupSim; Latest MatchupAudit; Latest HitterSim
```

If PESIS_OUTPUT is set, MODEL and REPLAY live under it instead of outputs/. The engine run (#2)
needs the same inputs as `python -m pesisresearch.matchups`: the local data, the latest
completed `third_*` snapshot and the H00 baseline. The controls need the completed MatchupSim
and HitterSim snapshots from the ability study. A folder without manifest.json is incomplete
and is ignored.

Never write synthetic data to the real output directories. The unit tests and
`runner_integration` use temporary directories or memory only. Never copy
`docs/tasks/runner-*.json` fixtures into outputs. For every `--out` below, use a new folder
under `$research`, as shown.

## Invocation order and outputs

Run the steps in this order. Each step reads only the outputs of the steps before it.

### 1. Extract labels (#1)

```powershell
& $py -m pesisresearch.movement_rows
$moves = Latest RunnerMovements; $rows = Join-Path $moves.FullName rows.csv
```

`RunnerMovements_<stamp>/` contains these files:

- `rows.csv`: game_id, period, inning, turn, appearance, year, s, t, runs, item, src1, src2,
  src3, valid, reason, plays, absent. There is one row per regulation state row. Invalid rows
  have -1 in all sources and a reason.
- `reasons.csv`: year, reason, n.
- `coverage.csv`: year, base, occupied, valid, batter, runner, share.
- `report.md` and `manifest.json`.

### 2. Audit legality (#4)

```powershell
New-Item -ItemType Directory -Force "$research/RunnerHandoffLogs" | Out-Null
& $py -m pesisresearch.movement_checks $rows --examples 20 | Tee-Object "$research/RunnerHandoffLogs/checks.txt"
```

The console shows JSON with rows, affected_rows, impossible_rows, unresolved_only_rows,
reasons (every code) and valid_impossible_rows and valid_unresolved_rows, followed by up to 20
affected rows. Gate: both `valid_*` counts must be 0.

### 3. Fit the chronological lookup (#3)

```powershell
& $py -m pesisresearch.movement_model $rows --out "$research/RunnerEstimate_$stamp" --min-support 5 --years 2023 2024 2025 2026
```

- `folds.csv`: year, method (next_owners, lookup, lookup+fallback), base (1, 2, 3, joint),
  transitions, excluded, keys, eligible, identified, abstained, correct, wrong, coverage,
  accuracy, correct_rate, brier_n, brier, evaluation.
- `transitions.csv`: s, item, train, train_unresolved, train_invalid, assignments, test, status
  (supported, sparse, unseen), year.
- `audit.csv`: year, status, rows.

This evaluation uses oracle pre-play identities, one appearance at a time. It is not comparable
with the 78.35%, 9.60% and 0.20% engine coverage benchmark. Any malformed valid row aborts the
command. See known issue 1 below.

### 4. Chain diagnostic (#5)

This step is cheap. Run it before the long simulation.

```powershell
& $py -m pesisresearch.movement_chains $rows --out "$research/RunnerChains_$stamp" --seed 42 --min-support 5 --years 2023 2024 2025 2026
```

- `chains.csv`: year, method (sampled, next_owners), base (1–3, all), depth (0–4, 5+, all),
  eligible, known, correct, wrong, unknown, coverage, correct_rate, wrong_rate, accuracy, keys.
- `exclusions.csv`: year, base, reason, n.
- `steps.csv`: year, status, rows, covered, halves.

The diagnostic is conditioned on the accepted historical items. Do not use it to choose
min_support, the seed or the lookup.

### 5. Simulate with sampled identities (#2)

```powershell
& $py -m pesisresearch.runner_tracking $rows      # hours: 8 models x 900 fixtures x 10,000 trials
& $py -m pesisresearch.runner_tracking --report
```

This step writes three folders:

- `RunnerTrackSim_<stamp>/`: `forecasts.csv` with the model columns Reach, Run1, Run2, Run3,
  Track, TrackRun1, TrackRun2 and TrackRun3, plus `metrics.csv`, `events.csv`,
  `reference_strategy.csv`, `bankroll.csv`, `structure.csv`, `slot_metrics.csv` and
  `<year>_<model>.csv`.
- `RunnerTrackAudit_<stamp>/`:
  - `effects.csv`.
  - `coverage.csv`: year, model, base, lone, lone_known, occupied, known, unknown, fallback,
    sampled_transitions, fallback_transitions.
  - `lookups.csv`: year, keys, assignments.
- `RunnerTrackComparison_<stamp>/`:
  - `runner-pairs.csv`: model, reference, log_loss_delta, log_loss_low, log_loss_high,
    brier_delta, brier_low, brier_high.
  - `runner-coverage.csv` and `runner-lookups.csv`.

### 6. Event experiments, outside the simulator (#6 → #7)

```powershell
& $py -m pesisresearch.runner_outcomes --first 2021 --last 2026
$outcomes = Join-Path (Latest RunnerOutcomes).FullName outcomes.parquet
& $py -m pesisresearch.joint_advance --export $outcomes --first 2023 --last 2026
```

- `RunnerOutcomes_<stamp>/` contains `outcomes.parquet` (the records plus the link columns),
  `confusion.csv`, `opportunities.csv`, `exclusions.csv` and `multi.csv`.
- `JointAdvance_<stamp>/` contains `metrics.csv`, `calibration.csv`, `fits.csv`,
  `coverage.csv`, `effects.csv`, `skipped.csv` and `exclusions.csv`.

These are training-label and event-level studies only. Their outputs never enter the forecast
inputs or the simulator.

### 7. Independent experiments (#8, #9)

#8 needs OPPORTUNITIES and CONTEXT files that no branch exports yet (see the gates below):

```powershell
& $py -m pesisresearch.runner_memory OPPORTUNITIES.parquet CONTEXT.parquet
```

#9 runs paired replicates on disjoint seed ranges. The run is long:

```powershell
foreach ($k in 0..4) {
  & $py -m pesisresearch.simulation_precision replicate --base 2 --model Context --trials 10000 --offset (200000000 + $k * 40000000)
}
$runs = 0..4 | ForEach-Object { $o = 200000000 + $_ * 40000000; "SecondStream$($o)Context=$o" }
& $py -m pesisresearch.simulation_precision report --models HB3 Context --reference HB3 --runs $runs
```

Read docs/studies/runner-memory.md and docs/studies/simulation-precision.md on those branches
for their schemas.

## Controls

- **Placebo.** `Track` is Reach with sampled identities and a zero tilt. The simulation raises
  if Track differs from Reach in any fold, and `--report` checks it again.
- **Untouched originals.** Reach and Run1–Run3 are simulated with `tracking=None`. Their
  annual files must match the archived ability run byte for byte:

  ```powershell
  $sim = (Latest RunnerTrackSim).FullName; $old = (Latest MatchupSim).FullName
  foreach ($y in 2023..2026) { foreach ($m in "Reach","Run1","Run2","Run3") {
    $a = (Get-FileHash "$sim/$($y)_$m.csv").Hash; $b = (Get-FileHash "$old/$($y)_$m.csv").Hash
    if ($a -ne $b) { Write-Warning "$y $m differs from MatchupSim" } } }
  & $py -m pesisresearch.matchup_report   # Player and Reach archived controls
  ```

- **Engine.** `tests/test_runner_simulate.py` compares the engine without tracking with digests
  from main 91a2555.
- **Fixture count.** `forecasts.csv` must have 900 rows with no missing model column.

## Forecast set and structural subsets

Keep the two denominators separate.

- **Forecast set.** It has 900 fixtures from the rolling 2023–26 evaluation: 221, 231, 226 and
  222 per season, of which 448 are in 2025–26. Match metrics, paired intervals and bankroll
  use this set. Fixtures 76284 and 76412 skip regulation in the simulator but stay in this set.
  The 2025–26 bankroll counts priced fixtures only (442 in the H00 reference cohort).
- **Regulation-only structural subsets.** These cover regulation appearances only (period < 2),
  without games 76284 and 76412, in 898 matches. They include the movement rows, the lookup
  folds, the chain diagnostic, `RunnerTrackAudit/coverage.csv`, #6 and #7. Within them, the
  valid rows, isolated starts and classified resolutions are further subsets with their own
  counts. Never report a structural rate against the 900-fixture denominator, or the reverse.

## Reproducing 2023–26 accuracy and 2025–26 bankroll

```powershell
$m = Import-Csv "$sim/metrics.csv" | Where-Object segment -eq "all"
$m | Where-Object model -in "Reach","Run1","Track","TrackRun1","TrackRun2","TrackRun3" |
  Format-Table year, model, n, log_loss, brier, auc, accuracy
Import-Csv docs/studies/ability-metrics.csv | Where-Object { $_.model -in "Reach","Run1" -and $_.segment -eq "all" } |
  Format-Table year, model, n, log_loss, brier, auc, accuracy
Import-Csv "$sim/reference_strategy.csv" | Where-Object year -in "2025","2026","all" | Format-Table
Import-Csv "$sim/bankroll.csv" | Where-Object year -in "2025","2026","all" | Format-Table
```

The Reach and Run1–Run3 rows must equal docs/studies/ability-metrics.csv,
ability-reference_strategy.csv and ability-bankroll.csv. For example, the pooled Reach log loss
is 0.540068 and Run1 is 0.539664. The bankroll grid is quarter Kelly from €1,000 at a 10%
minimum edge, with annual resets and 5% and 10% caps. If an original row differs, stop. The
tracked models are new and exploratory. Read their paired intervals in `runner-pairs.csv` and
the bankroll on the 442-fixture cohort. The 2023–26 folds have been inspected repeatedly, so
nothing is promoted from them.

## Exclusions

- Extra innings and shootouts (period ≥ 2) and games 76284 and 76412 are excluded from all
  structural tables. Extra innings get no matchup or tracking.
- Invalid rows (`reason` other than ok), unresolved sources and censored (`usable` false) rows
  never enter the lookup. Each fold uses only seasons before the forecast year. Labels from the
  forecast season cannot reach forecast inputs, which the integration check verifies by
  perturbation.
- Absent runners are not outs or scores. Holds and unresolved fates are excluded from #7 and
  counted.
- No odds, bankroll result or #5–#9 output is used to fit the lookup or choose a setting.

## Known issues

1. The three participant (conservation) rules disagree. #3 `movement_model.reason` also counts
   added outs, while #1 and #4 do not. The integration check built a raw appearance in which
   the batter reaches first, one out is added and no runner was on base. #1 marks it valid,
   #4 returns `()`, and #3 returns `conservation`. One such row in the real export makes
   `fit_lookup`, and therefore #3, #5 and #2, abort with
   `ValueError: Malformed valid rows`. Over all complete rows, this is the only difference
   between #3 and #4 (414 of 24 × 125 × 125 combinations). Do not edit rows.csv by hand.
   Report the count and wait for a fix on #1 or #3. This is flagged on PRs #1 and #3.
2. `runner_memory` has no exporter for its OPPORTUNITIES and CONTEXT inputs.

## Pending empirical gates

- [ ] Integration check passes on the merged local branch (`INTEGRATION PASSED`).
- [ ] Full unit suite passes with only the 2 data-dependent skips (or none with local data).
- [ ] #1 valid share and reasons by year reviewed. Fields still unverified against stored
      partitions: second_after, third_after, outs_before.
- [ ] #4 valid_impossible_rows = 0 and valid_unresolved_rows = 0.
- [ ] #3 runs without a malformed abort (known issue 1). Supported, sparse and unseen counts
      reviewed per fold.
- [ ] #3 lookup+fallback against next_owners per base and fold (per appearance, oracle input).
- [ ] #5 known, correct and confidently wrong by depth. The sampled wrong rate is acceptable
      relative to the coverage gained.
- [ ] #2 placebo: Track equals Reach in all four folds, and the report confirms it.
- [ ] Reach and Run1–Run3 match MatchupSim byte for byte. matchup_report reproduces Player and
      Reach.
- [ ] Engine coverage in RunnerTrackAudit compared with the 78.35%, 9.60% and 0.20% benchmark
      (lone_known / lone).
- [ ] TrackRun1–3 paired intervals against Run1–3 (exploratory only).
- [ ] 2025–26 bankroll on the 442-fixture cohort reported, with no promotion.
- [ ] #6 quarantine and unresolved fractions reviewed before #7. #7 fits converge.
- [ ] #8 inputs exported, then run. #9 five disjoint replicates.
- [ ] Any proposed change is confirmed on future fixtures before deployment.

## Rollback

Player and Reach are untouched. The engine change is opt-in (`tracking=None` by default). #2
only moves the existing tilt table of `Matchups.selector` into `Matchups.tilt`, which builds the
same table. `hitter`, `matchup_report` and the production scripts never call the new code. To
roll back:

1. Stop using `runner_tracking`. Keep running `python -m pesisresearch.matchups` and
   `python -m pesisresearch.matchup_report` for Player and Reach.
2. Return the code to main: `git switch main` (the local `runner-local` branch can be deleted
   with `git branch -D runner-local`). If merges were made to a shared branch, revert each one
   with `git revert -m 1 <merge-commit>`. Do not rewrite shared history.
3. Leave the research folders in place. Each run is a new stamped folder. Earlier
   HitterSim, MatchupSim and AbilityComparison snapshots are never modified, and `completed()`
   picks the newest complete folder per label. The new labels (RunnerMovements, RunnerTrack*,
   RunnerChains, RunnerEstimate, RunnerOutcomes, JointAdvance, RunnerMemory,
   SimulationPrecision, RunnerHandoffLogs) do not collide with existing ones.
4. Rerun `python -m unittest discover -s tests` on main to confirm the original suite (81
   tests, 2 skips without local data).
