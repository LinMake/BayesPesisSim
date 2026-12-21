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
| #1 | research/runner-extract | 6d7ed33 | movement_rows, batter_conflicts | replay labels and kunnari evidence → `RunnerMovements_<stamp>/rows.csv` |
| #4 | research/runner-legality | cfbf9ad | movement_checks | independent legality audit and pre-filter audit (console only) |
| #3 | research/runner-estimate | 1071b07 | movement_model | chronological empirical lookup, per-appearance folds |
| #2 | research/runner-simulate | 1a60e46 | runner_tracking, conditional, second | opt-in sampled identities in the engine |
| #5 | research/runner-chains | 885ca5c | movement_chains | identity drift across a half, before/after comparison (diagnostic) |
| #6 | research/runner-outcomes | d5534e9 | runner_outcomes | actor-linked runner fates (training labels) |
| #7 | research/runner-joint | 23e7c3e | joint_advance | joint runner/batter/pitcher/defense effects, funnel, common rows |
| #8 | research/runner-memory | 7e07a40 | runner_memory | temporal evidence updates |
| #9 | research/runner-precision | aab7bf7 | simulation_precision | paired Monte Carlo noise |
| #10 | research/runner-handoff | this branch | runner_integration | offline integration check and this runbook |

All branches start from main 91a2555. Merge them in this order: #1, #4, #3 (the three share the
kunnari evidence contract and must land together), then #2 and #5. Merge #6 before #7. #8 and
#9 are independent. #10 goes last. In a disposable worktree on the heads above, merged in the
loop's order, there were no conflicts (see the PR #10 comment for the record). If a head has
moved, rerun the integration check after each merge.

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

The integration command uses only synthetic in-memory data. Its one file, a rows.csv for the
round trip, goes to a temporary directory. It exits 0 with `INTEGRATION PASSED` only when every
stage ran and every check passed. It exits 2 and lists the missing modules or APIs when an
implementation is absent, and exits 1 on any failed check. Do not continue with private data
unless it passed. The command line is unchanged from round 1, and it should take a few minutes
(numba compilation and an exhaustive #4/#3 comparison).

Round 3 adds the trailing-skip regression as two more stages (`skips #1->#2`, and `skips #6->#7`
with `--events`), so a passing run now reports 90 checks across 8 stages. It needs the trailing-skip
APIs (`movement_rows.trailing_skips`, `build_rows(..., normalize=)`, `recoveries`,
`batter_conflicts(..., normalize=)`, `movement_chains.matched`, `runner_outcomes.trailing_skips`,
`outcomes(..., normalize=)`, `skip_changes`, `joint_advance.shifts`, `summary`, `KNOWN`); with an
older head it exits 2 and names the missing API. The stages use a second synthetic replay in
which some appearances end with verified skip records of later batters and others contain
genuine batter changes (a return of the original batter, a live action, a live action before a
skip, an extra label, an out, a run or a base change on the skip record, a wrong actor, an
all-skip appearance). They check:

- #1 and #6 `trailing_skips` mark exactly the scripted plays, and agree with each other and with
  a plain reading of the shared rule on 20 shuffled, randomly perturbed copies.
- #1 normalized rows equal the rows of the same replay without the skip records: the batter's
  movement and the verified kunnari (0, 29, [0, 0, 4]) are kept with `normalized` True. Raw
  rows (`normalize=False`) are `batter_conflict`. One trimmed appearance stays
  `outs_exceed_departures` (`normalized_invalid`): no other check is waived. Genuine changes stay
  `batter_conflict` (`conflict`).
- The recovered rows pass #4 and #3 with their own evidence, add exactly their count to #3
  support, give the same #3 lookup, #5 tracks and #2 compiled table as the replay without the
  skips, and score no run twice in the engine.
- #6 out, wound, hold, advance and score labels are identical with and without the skip
  records. The raw run and every genuine change give `batter_changed`, quarantined. #7 keeps the
  recovered records (shift status `gained`, `normalized` True), loses none and keeps excluding
  the genuine changes.

Two NOTE lines print the raw and normalized counts of the synthetic replay. On the round-3 heads:
#1 rows 691, valid 615 -> 639, batter_conflict 57 -> 30, 27 normalized rows (39 trimmed plays),
resolutions recovered 24, normalized_invalid 3, conflict 30; #5 sampled units 162 -> 171; #6
batter_changed 48 -> 30 records, 18 normalized records; #7 kept 265 -> 280 (15 gained, 0 lost).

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
  src3, valid, reason, kunnari, marker, technical, evidence, marker_base, marker_after,
  batter_base, skips, normalized, plays, absent. There is one row per regulation state row.
  Invalid rows have -1 in all sources and a reason. `kunnari` (0/1) is a verified batter
  kunnari: a `löi kunnarin!` action aligned to the batter, the batter on third and a run
  credited. `evidence` is none, kunnari, unaligned (absent) or contradicted. `skips` counts the
  trimmed trailing skip plays and `normalized` is skips > 0. These columns are audit data and
  never enter the lookup key.
- `reasons.csv`: year, reason, n.
- `coverage.csv`: year, base, occupied, valid, batter, runner, share.
- `comparison.csv`: year, marker, status, reason, before, after, change. Before is the round-1
  accounting without the kunnari credit (`build_rows(..., credit=False)`), after is this run.
- `transitions.csv`: before, after, marker, evidence, n (row-aligned reason changes).
- `batter_conflicts.csv` (now also skips, normalized, reason, resolution),
  `batter_conflict_summary.csv` (year, replay_batters, category, resolution, other_reason, n)
  and `batter_conflict_overlap.csv`.
- `skip_comparison.csv` and `skip_transitions.csv`: as comparison.csv and transitions.csv, with
  before = `build_rows(..., normalize=False)`. `skip_recoveries.csv`: year, before, after,
  recovered, marker, evidence, normalized, n.
- `kunnari_review.csv`: invalid marker rows with a play-level `detail`.
- `report.md` and `manifest.json`.

### 2. Audit legality (#4)

```powershell
New-Item -ItemType Directory -Force "$research/RunnerHandoffLogs" | Out-Null
& $py -m pesisresearch.movement_checks $rows --accepted --examples 20 | Tee-Object "$research/RunnerHandoffLogs/checks.txt"
& $py -m pesisresearch.movement_checks $rows --prefilter --examples 20 | Tee-Object "$research/RunnerHandoffLogs/prefilter.txt"
```

The first command prints JSON with rows, affected_rows, impossible_rows, exception_rows,
unresolved_only_rows, reasons (every code), evidence_columns, evidence_conflicts,
accounting_by_evidence and the valid_impossible_rows, valid_exception_rows and
valid_unresolved_rows counts, followed by up to 20 affected rows. The kunnari and technical
columns are passed to `validate_assignment`. Gate: impossible_rows, exception_rows,
evidence_conflicts and the three `valid_*` counts must be 0. The second command is described
under the conservation check below.

### 3. Fit the chronological lookup (#3)

```powershell
& $py -m pesisresearch.movement_model $rows --out "$research/RunnerEstimate_$stamp" --min-support 5 --years 2023 2024 2025 2026
```

- `folds.csv`: year, method (next_owners, lookup, lookup+fallback), base (1, 2, 3, joint),
  transitions, excluded, keys, eligible, identified, abstained, correct, wrong, coverage,
  accuracy, correct_rate, brier_n, brier, evaluation.
- `transitions.csv`: s, item, train, train_unresolved, train_invalid, assignments,
  train_kunnari, train_evidence, test, status (supported, sparse, unseen; under-support only),
  year.
- `audit.csv`: year, status, evidence, technical, rows.

This evaluation uses oracle pre-play identities, one appearance at a time. It is not comparable
with the 78.35%, 9.60% and 0.20% engine coverage benchmark. Each row is checked with its own
kunnari evidence before identical labels are pooled. Any malformed valid row aborts the
command; do not edit rows.csv to get past it (see the conservation check below).

### 4. Chain diagnostic (#5)

This step is cheap. Run it before the long simulation.

```powershell
& $py -m pesisresearch.movement_chains $rows --out "$research/RunnerChains_$stamp" --seed 42 --min-support 5 --years 2023 2024 2025 2026
```

- `chains.csv`: year, method (sampled, next_owners), base (1–3, all), depth (0–4, 5+, all),
  eligible, known, correct, wrong, unknown, coverage, correct_rate, wrong_rate, accuracy, keys.
- `exclusions.csv`: year, base, reason, n.
- `steps.csv`: year, status, rows, covered, halves.

The command censors truth on rows that #3's `audit` labels malformed (`--no-audit` turns that
off). The before/after comparison is under the per-base check below.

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
& $py -m pesisresearch.runner_outcomes --first 2021 --last 2026 --raw   # before: no normalization
$out6raw = (Latest RunnerOutcomes).FullName
& $py -m pesisresearch.runner_outcomes --first 2021 --last 2026         # normalized (default)
$out6 = (Latest RunnerOutcomes).FullName; $outcomes = Join-Path $out6 outcomes.parquet
& $py -m pesisresearch.joint_advance --export $outcomes --first 2023 --last 2026
```

Run `--raw` first, so that `Latest RunnerOutcomes` is the normalized run.

- `RunnerOutcomes_<stamp>/` contains `outcomes.parquet` (the records plus the link columns,
  now with marker, kunnari, evidence, batters, labels, skips and normalized), `confusion.csv`,
  `opportunities.csv`, `exclusions.csv`, `multi.csv` and, in the normalized run only,
  `skip_changes.csv` (year, origin, isolated, normalized, changed, resolution_raw, resolution,
  reason_raw, reason, eligible_raw, eligible, n).
- `JointAdvance_<stamp>/` contains `metrics.csv`, `calibration.csv`, `fits.csv`,
  `coverage.csv`, `effects.csv`, `skipped.csv`, `exclusions.csv` and `funnel.csv` (year,
  origin, step, sequential, overlapping, remaining).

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

## Local diagnostics for the archive review

Run these after steps 1–6. They read only the outputs above and the previous complete run of
each label. For RunnerMovements that is the owner's previous archive run. For RunnerOutcomes it
is now the `--raw` run of step 6, from the same code; set `$prev6` by hand to compare with an
older archive run instead. Check the baseline folder's `manifest.json` before using it. The
numbers quoted are from the owner's earlier archive runs. They are what to compare against, not
expected results.

```powershell
function Previous($label) {
  Get-ChildItem $research -Directory -Filter "$($label)_*" |
    Where-Object { Test-Path (Join-Path $_.FullName "manifest.json") } |
    Sort-Object Name | Select-Object -Last 2 | Select-Object -First 1
}
$moves = (Latest RunnerMovements).FullName; $rows = Join-Path $moves rows.csv
$before = Join-Path (Previous RunnerMovements).FullName rows.csv
```

### Annual reasons before and after

```powershell
& $py -c "import pandas as pd, sys; c = pd.read_csv(sys.argv[1]); print(c.pivot_table(index=['marker', 'reason'], columns='year', values=['before', 'after'], aggfunc='sum', fill_value=0).to_string())" "$moves/comparison.csv"
& $py -c "import pandas as pd, sys; t = pd.read_csv(sys.argv[1]); m = t[t.before != t.after]; print(m.sort_values('n', ascending=False).to_string(index=False)); print('ok -> excluded:', int(m[m.before.eq('ok')].n.sum()))" "$moves/transitions.csv"
& $py -c "import pandas as pd, sys; r = pd.read_csv(sys.argv[1]); m = r[r.marker]; print(pd.crosstab([m.evidence, m.reason], m.year, margins=True).to_string())" $rows
& $py -c "import pandas as pd, sys; a, b = (pd.read_csv(f).groupby(['year', 'reason']).size() for f in sys.argv[1:]); print(pd.concat([a, b], axis=1, keys=['previous', 'now']).fillna(0).astype(int).to_string())" $before $rows
```

`comparison.csv` and `transitions.csv` isolate the kunnari credit (same code, `credit=False`
before). The last command compares with the previous archive run, so it also includes every
other code change since 4c2fa61. Expect these:

- Every row that becomes `ok` has evidence `kunnari`, and `ok -> excluded` is 0.
- The 1,196 marker rows in `runs_exceed_departures` and the 75 in `outs_exceed_departures` are
  reclassified as `ok`, `kunnari_unverified`, `kunnari_contradicted` or `technical_out`, never
  accepted as a group.
- Accepted marker appearances rise from 107 of 1,452.

Record the counts per year. `kunnari_unverified` measures #1's open actor-alignment point. A
large count means real kunnari plays whose actors do not align, not plays to accept.

### The 7,681 batter conflicts (multiple batters in an appearance)

```powershell
& $py -c "import pandas as pd, sys; d = pd.read_csv(sys.argv[1]); print('rows', len(d)); print(d.first_agrees.value_counts(dropna=False).to_string()); print(pd.crosstab(d.year, d.replay_batters, margins=True).to_string()); print(pd.crosstab(d.category, d.other_reason, margins=True).to_string())" "$moves/batter_conflicts.csv"
Import-Csv "$moves/batter_conflict_summary.csv" | Sort-Object { [int]$_.n } -Descending | Select-Object -First 20 | Format-Table
Import-Csv "$moves/batter_conflict_overlap.csv" | Format-Table
```

The table now holds the `batter_conflict` rows and the normalized rows. `resolution` is
`conflict` (still batter_conflict; its count must equal the `batter_conflict` total in
`reasons.csv`), `recovered` (valid after trimming the verified trailing skips) or
`normalized_invalid` (trimmed, then rejected by another check). The categories
(state_mismatch, skip, technical, announced, mixed, unknown) are shared indicators, not proven
causes. `other_reason` shows what each row would fail without the batter check. The only
recovery is the trailing-skip normalization below. The remaining conflicts stay excluded.

### Trailing skips: raw vs normalized on common rows

#1 and #6 drop verified trailing skip records before aggregation. These are pure `skip` records
of a later batter, with that batter as the only actor, no run, no out, unchanged bases and an
unbroken chain, after an active batter's last play. Every other check still runs. `normalize=False`
(#1) and `--raw` (#6) are the before side, from the same code and inputs. Keep min_support 5,
the #4/#3 conservation rules and the #7 eligibility rules unchanged for this comparison.

```powershell
$skip = "$research/RunnerSkipRaw_$stamp"; New-Item -ItemType Directory -Force $skip | Out-Null
$rawrows = "$skip/rows.csv"   # no manifest.json: Latest and Previous ignore this folder
& $py -c "import sys, pandas as pd; from bayespesissim.config import MODEL, REPLAY; from pesisresearch.movement_rows import build_rows; s = pd.read_parquet(MODEL / 'states.parquet'); p = pd.concat([pd.read_parquet(f) for f in sorted((REPLAY / 'plays').glob('202[1-6]*.parquet'))], ignore_index=True); build_rows(s, p, normalize=False).to_csv(sys.argv[1], index=False)" $rawrows
```

**#1 counts.** Before is `normalize=False`, after is the export.

```powershell
& $py -c "import pandas as pd, sys; c = pd.read_csv(sys.argv[1] + '/skip_comparison.csv'); print(c.pivot_table(index=['status', 'reason'], columns='year', values=['before', 'after'], aggfunc='sum', fill_value=0).to_string())" $moves
& $py -c "import pandas as pd, sys; r = pd.read_csv(sys.argv[1] + '/skip_recoveries.csv'); print(r.groupby(['year', 'before', 'after', 'marker']).n.sum().to_string()); print('recovered', int(r[r.recovered].n.sum()), 'normalized', int(r[r.normalized].n.sum()))" $moves
& $py -c "import pandas as pd, sys; d = pd.read_csv(sys.argv[1] + '/batter_conflicts.csv'); print(pd.crosstab([d.year, d.resolution], d.reason, margins=True).to_string())" $moves
```

**#1 common rows.** Rows valid in both exports are common, valid only after normalization are
gained, valid only before are lost.

```powershell
& $py -c "import numpy as np, pandas as pd, sys; k = ['game_id', 'period', 'inning', 'turn', 'appearance']; s = ['src1', 'src2', 'src3', 'item']; a, b = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]); z = b.merge(a, on=k, suffixes=('', '_raw'), validate='1:1'); z['status'] = np.select([z.valid & z.valid_raw, z.valid, z.valid_raw], ['common', 'gained', 'lost'], 'neither'); print(pd.crosstab(z.year, z.status, margins=True).to_string()); c = z[z.status.eq('common')]; print('common rows with another label:', int((c[s].to_numpy() != c[[x + '_raw' for x in s]].to_numpy()).any(axis=1).sum())); g = z[z.status.eq('gained')]; print(pd.crosstab(g.year, [g.kunnari, g.skips], margins=True).to_string())" $rawrows $rows
```

Expect lost = 0, common rows with another label = 0, and gained equal to the recovered count of
`skip_recoveries.csv`. The owner's earlier estimate is about 7,537 recovered, 10
`normalized_invalid` (8 conflicting_actors, 2 missing_actors) and 134 unknown groups left as
`conflict`. Record the counts per year and per kunnari marker.

**#3 support, raw vs normalized.** Same folds and min_support:

```powershell
& $py -m pesisresearch.movement_model $rawrows --out "$research/RunnerEstimateRaw_$stamp" --min-support 5 --years 2023 2024 2025 2026
& $py -c "import pandas as pd, sys; a, b = (pd.read_csv(f + '/folds.csv') for f in sys.argv[1:]); k = ['year', 'method', 'base']; z = a.merge(b, on=k, suffixes=('_raw', '')); print(z[k + ['keys_raw', 'keys', 'eligible_raw', 'eligible', 'correct_raw', 'correct', 'wrong_raw', 'wrong']].to_string(index=False))" "$research/RunnerEstimateRaw_$stamp" "$research/RunnerEstimate_$stamp"
```

**#5 common units with matched seeds.**

```powershell
$chains = "$research/RunnerChainsSkips_$stamp"
& $py -m pesisresearch.movement_chains $rows --before $rawrows --out $chains --seed 42 --min-support 5 --years 2023 2024 2025 2026 --seeds 42 43 44 45 46 47 48 49 50 51 --diagnose-draws row appearance
& $py -c "import pandas as pd, sys; c = pd.read_csv(sys.argv[1] + '/compare.csv'); c = c[c.depth.astype(str).eq('all') & c.method.eq('sampled')]; print(c[['year', 'base', 'before_eligible', 'after_eligible', 'common', 'before_only', 'after_only', 'truth_changed', 'before_correct', 'after_correct', 'before_wrong', 'after_wrong']].to_string(index=False))" $chains
& $py -c "import pandas as pd, sys; t = pd.read_csv(sys.argv[1] + '/seeds.csv'); print(t[t.seed.astype(str).eq('pooled') & t.year.astype(str).eq('all')].to_string(index=False)); c = pd.read_csv(sys.argv[1] + '/causes.csv'); print(c.groupby(['draws', 'transition', 'cause', 'root']).n.sum().to_string())" $chains
```

Coverage changes are `before_only` and `after_only` (before_only is expected to be 0).
Correctness is compared on `common` units only. In `causes.csv`, `sample` must be 0. `desync`
under `row` draws and none under `appearance` draws means the change in the row draws comes
from the random stream, not the lookup. Seeds and draw schemes are for checking only.

**#6 records and #7 eligibility.**

```powershell
& $py -c "import pandas as pd, sys; c = pd.read_csv(sys.argv[1]); print(c.groupby(['year', 'resolution_raw', 'resolution']).n.sum().to_string()); print(c.groupby(['origin', 'eligible_raw', 'eligible']).n.sum().to_string())" "$out6/skip_changes.csv"
& $py -c "import pandas as pd, sys; k = ['game_id', 'period', 'inning', 'turn', 'appearance', 'origin']; a, b = (pd.read_parquet(f) for f in sys.argv[1:]); z = b.merge(a, on=k, suffixes=('', '_raw'), how='outer', indicator=True); print(z._merge.value_counts().to_string()); c = z[z._merge.eq('both')]; print(pd.crosstab([c.resolution_raw, c.quarantined_raw], [c.resolution, c.quarantined], margins=True).to_string()); n = c[~c.normalized]; print('records without trimmed skips whose label changed:', int((n.resolution != n.resolution_raw).sum()))" "$out6raw/outcomes.parquet" "$out6/outcomes.parquet"
$joint6 = "$research/JointAdvanceSkips_$stamp"
& $py -m pesisresearch.joint_advance --export "$out6/outcomes.parquet" --common-with "$out6raw/outcomes.parquet" --first 2023 --last 2026 --out $joint6
& $py -c "import pandas as pd, sys; from pesisresearch.joint_advance import summary; s = pd.read_csv(sys.argv[1] + '/shifts.csv'); print(summary(s, ['year', 'status']).to_string(index=False)); print(summary(s, ['status', 'normalized', 'reason', 'detail']).to_string(index=False))" $joint6
Get-Content "$joint6/report.md"
```

- Both runs have the same records (`both` only). Records without trimmed skips keep their
  label (0 changed). Trimmed records leave `batter_changed` only when nothing else conflicts.
- In `shifts.csv` the gained records should be normalized, and lost should be 0. Rates use the
  eligible label (the prior label for lost records), and the unresolved and absent counts stay
  in the denominators.
- `design.csv` and the report pivot separate the training effect (columns: train = export or
  other) from the evaluation effect (rows: test set). Do not restrict an evaluation to common
  or retained rows: that selects on events observed after the forecast.

### Conservation disagreements and potential false exclusions

```powershell
Get-Content "$research/RunnerHandoffLogs/prefilter.txt" -TotalCount 80
$est = "$research/RunnerEstimate_$stamp"
Import-Csv "$est/audit.csv" | Group-Object status, evidence, technical |
  ForEach-Object { [pscustomobject]@{ key = $_.Name; rows = ($_.Group | Measure-Object rows -Sum).Sum } } | Format-Table
& $py -c "import sys, pandas as pd; from pesisresearch.movement_checks import validate_assignment as v; from pesisresearch.movement_model import reason as r; x = pd.read_csv(sys.argv[1]); x = x[x.valid]; bad = [(t.s, t.item, t.src1, t.src2, t.src3, t.kunnari, t.technical, v(t.s, t.item, (t.src1, t.src2, t.src3), t.kunnari, t.technical), r(t.s, t.item, (t.src1, t.src2, t.src3), t.kunnari)) for t in x.itertuples(index=False)]; bad = [b for b in bad if b[7] != () or b[8] != '']; print(len(x), 'valid rows,', len(bad), 'rejected by #4 or #3'); print(pd.Series(bad, dtype=object).value_counts().head(20).to_string())" $rows
```

- `--prefilter` audits every #1 row. `potential_false_exclusions` counts excluded rows that #4
  accepts as recorded, or that #1 excluded for run or out accounting although a legal
  completion exists under the row's own evidence. List them by `excluded_groups`
  (reason × marker × evidence). Identity exclusions such as `unknown_runner` cannot be judged
  from the masked sources and are not flagged.
- `audit.csv` from #3 must have no `malformed:*` status. In the earlier run #3 rejected 82 rows
  that #1 accepted (75 kunnari, 7 other sequences). Any remaining ones are listed here, and the
  #3 command aborts on them.
- The last command applies #4 and #3 to every accepted row with its own evidence. It must print
  0 rejected. The integration check proves that #1, #4 and #3 agree on every synthetic row and
  that #4 and #3 agree on all 750,000 complete tuples with kunnari 0 and 1, but only the archive
  shows real data.

### Per-base coverage and correctness (#5 before and after)

```powershell
$cmp = "$research/RunnerChainsCompare_$stamp"
& $py -m pesisresearch.movement_chains $rows --before $before --out $cmp --seed 42 --min-support 5 --years 2023 2024 2025 2026
& $py -c "import pandas as pd, sys; c = pd.read_csv(sys.argv[1]); c = c[c.depth.astype(str).eq('all')]; print(c[['year', 'method', 'base', 'common', 'before_only', 'after_only', 'truth_changed', 'before_correct', 'after_correct', 'before_wrong', 'after_wrong']].to_string(index=False))" "$cmp/compare.csv"
& $py -c "import pandas as pd, sys; c = pd.read_csv(sys.argv[1]); c = c[c.depth.astype(str).eq('all')]; print(c[['year', 'method', 'base', 'eligible', 'covered', 'uncovered_unknown', 'coverage', 'accuracy']].to_string(index=False))" "$cmp/chains.csv"
```

Eligibility (coverage) changes are `before_only` and `after_only`. Correctness is compared on
`common` units only (`before_correct`/`after_correct`, `before_wrong`/`after_wrong`). Report
base 3 separately: the kunnari rows add third-base units. A coverage gain must not be read as
an accuracy gain. `flows.csv` gives the before × after outcome table.

### #6 → #7 schema compatibility and eligibility funnel

```powershell
$out6 = (Latest RunnerOutcomes).FullName; $prev6 = Join-Path (Previous RunnerOutcomes).FullName outcomes.parquet   # the --raw run
& $py -c "import pandas as pd, sys; e = pd.read_csv(sys.argv[1]); print(e.pivot_table(index='why', columns='year', values='n', aggfunc='sum', fill_value=0).to_string()); o = pd.read_parquet(sys.argv[2]); print(o.resolution.value_counts().to_string()); print(pd.crosstab(o.evidence, o.resolution).to_string())" "$out6/exclusions.csv" "$out6/outcomes.parquet"
$joint = (Latest JointAdvance).FullName
& $py -c "import pandas as pd, sys; f = pd.read_csv(sys.argv[1]); s = f[f.sequential.notna()]; print(s.pivot_table(index='step', columns='year', values='sequential', aggfunc='sum', sort=False).to_string()); print(f[f.step.str.contains(':')].groupby('step').overlapping.sum().to_string())" "$joint/funnel.csv"
& $py -m pesisresearch.joint_advance --export "$out6/outcomes.parquet" --common-with $prev6 --first 2023 --last 2026
& $py -m pesisresearch.joint_advance --export $prev6 --common-with "$out6/outcomes.parquet" --first 2023 --last 2026
```

- The #6 run itself and `adapt` in #7 are the schema check. #7 raises on missing export columns
  or an unknown resolution, and treats marker, kunnari, evidence, labels and batters as known
  audit columns.
- In `exclusions.csv` of #6, count `batter_changed` and `kunnari_contradicted`. Compare the
  `score` count with 15,530: a drop is runs that were previously credited to a runner on a
  kunnari play.
- In `funnel.csv`, the sequential steps sum to `total` for each year and origin. Compare `kept`
  with the 46,811 eligible rows of the earlier full run (the 532 rows were from a 15-game smoke
  test only). `evidence:unaligned` and `evidence:contradicted` show the kunnari disputes.
- The two `--common-with` runs write `common.csv`, `transitions.csv`, `shifts.csv` and
  `design.csv`, so before and after are scored on identical rows. With `$prev6` the `--raw`
  run, they repeat the trailing-skip comparison above in both directions.
- Event metrics (log loss, calibration) stay separate from match accuracy. Nothing from #6 or
  #7 enters the forecasts.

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

1. Resolved in code, pending on the archive: the conservation rules of #1, #4 and #3 now share
   the kunnari evidence contract. In the integration check, (s=0, item=9, sources 4,0,0) is
   rejected by all three (`outs_exceed_departures`, `excess_outs`, `conservation`), and with a
   technical action it becomes `technical_out` / `technical_review`. #4 and #3 agree on all
   complete tuples with kunnari 0 and 1. Do not edit rows.csv by hand. Any disagreement on the
   archive is reported by the conservation check above.
2. #1 pairs `actions` with `actors` like `hitter.actors`. Replay writes one actor per event, so
   some real kunnari plays may not align and stay excluded as `kunnari_unverified`.
3. `batter_conflict` rows (7,681 earlier) stay excluded, except appearances whose extra
   batter records are only verified trailing skips (#1 and #6, round 3). The integration check
   proves the rule on synthetic data. The archive counts are pending.
4. #4 can judge excluded rows only for run and out accounting, because #1 masks their sources.
5. #7 screens unknown flag columns by name. A future flag with an unmatched name is ignored.
6. `runner_memory` has no exporter for its OPPORTUNITIES and CONTEXT inputs.

## Pending empirical gates

Historical sign-off stays pending until the owner has run these on the archive.

- [ ] Integration check passes on the merged local branch (`INTEGRATION PASSED`).
- [ ] Full unit suite passes with only the 2 data-dependent skips (or none with local data).
- [ ] #1 valid share and reasons by year reviewed. Fields still unverified against stored
      partitions: second_after, third_after, outs_before.
- [ ] Annual reasons before and after reviewed. Only `kunnari` evidence rows become valid, and
      none leave `ok`. Accepted marker appearances are recorded against 107 of 1,452.
- [ ] Batter conflicts: the `conflict` count matches `batter_conflict` in `reasons.csv`.
      Category × other_reason × resolution reviewed.
- [ ] Trailing skips, raw vs normalized: #1 recovered and normalized_invalid by year and
      marker (about 7,537 and 10 expected), common rows lost 0 and unchanged; #3 folds; #5
      common units with before_only 0 and `sample` 0 over 10 seeds and both draw schemes; #6
      skip_changes and common records; #7 shifts (lost 0) and design.
- [ ] #4 `--accepted`: impossible, exception, evidence-conflict and `valid_*` counts all 0.
- [ ] #4 `--prefilter`: potential false exclusions listed by reason, marker and evidence.
- [ ] #3 runs without a malformed abort, and `audit.csv` has no `malformed:*` (the 82 rows from
      the earlier run). Supported, sparse and unseen counts reviewed per fold.
- [ ] All accepted rows pass #4 and #3 with their own evidence (0 rejected).
- [ ] #3 lookup+fallback against next_owners per base and fold (per appearance, oracle input).
- [ ] #5 known, correct and confidently wrong by depth. The sampled wrong rate is acceptable
      relative to the coverage gained. The `--before` comparison is reported per base, with
      coverage and correctness on common units kept apart.
- [ ] #2 placebo: Track equals Reach in all four folds, and the report confirms it.
- [ ] Reach and Run1–Run3 match MatchupSim byte for byte. matchup_report reproduces Player and
      Reach.
- [ ] Engine coverage in RunnerTrackAudit compared with the 78.35%, 9.60% and 0.20% benchmark
      (lone_known / lone).
- [ ] TrackRun1–3 paired intervals against Run1–3 (exploratory only).
- [ ] 2025–26 bankroll on the 442-fixture cohort reported, with no promotion.
- [ ] #6 `batter_changed`, `kunnari_contradicted` and `score` counts reviewed (15,530
      earlier). Quarantine and unresolved fractions reviewed before #7.
- [ ] #7 funnel reviewed. `kept` is compared with 46,811, both `--common-with` directions are
      run, and the fits converge.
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
   RunnerChains, RunnerChainsCompare, RunnerEstimate, RunnerOutcomes, JointAdvance,
   RunnerMemory, SimulationPrecision, RunnerHandoffLogs) do not collide with existing ones.
4. Rerun `python -m unittest discover -s tests` on main to confirm the original suite (81
   tests, 2 skips without local data).
