# Lone-third scoring decisions

[Issue #30](https://github.com/LinMake/BayesPesisSim/issues/30) · [Previous rotation study](late-order.md) · [Runner validation](runner-validation.md)

**Keep TrackRun2 as the frozen forecasting benchmark. Leave the attempt and parity switches off.**
A runner can remain on third after the batter makes an out, gets wounded or reaches a base.
Even with perfect linkage, that observation cannot tell us whether the offense deliberately held
the runner. The audit identifies those plays for review without changing the estimator, default
simulator or random stream. No historical results have been reproduced here.

## Step 0 · Revisions and checks

The starting point was main at `8f1c8f43f7ea5e62e2c186fe48149da68555503c`.
The local integration commit `b015104139719c544989b13d491c5e31b733b587` has the following
nine PR heads as additional parents. The combination introduced no edits to their files.
The combined audit run used local revision `52b2eeddf05003c3ab68f2a57280cda02dd88f3c`.
This focused branch uses only #21 as its parent. Commit
`e53fe4e773c4ace3dc52ca9d410cdc6d790d4960` contains the same audit code and keeps
the one-class regression independent of #22. The combined run also tested parity.

| PR | Component | Head tested |
|---|---|---|
| #21 | Attempt | `e671aeff5227d305ae16fc6f3203a18318fbc4c7` |
| #22 | Odd/even prior runs | `e16e9190109b5ee22e660c852fd590821e458866` |
| #23 | Situational success | `9cfd894300a89e80601eae30e71b81e409d73173` |
| #24 | Batter | `ad6daeedaf8f55f79a842bed711431028ea09624` |
| #25 | Runner | `07eb40edec7b1d90499411b5f7e7aa5a21d35687` |
| #26 | Pitcher and defense | `9e7b39713116a4dcfaac10b93564ac4c83b26b04` |
| #27 | Rotation exposure | `c7723438fb07234ea44b373e3f51c900b0dea448` |
| #28 | Uncertainty | `5402f0ba8b05ded66c9f4e7516127dfe1d22081d` |
| #29 | Simulation benchmark | `ac9607c53663f2dbf2af33073a5fbe3647f94a45` |

The four review fixtures use an eligible row, a lone-first row, period 2 and inning 4,
in that order. All three excluded rows retained their supplied float64 values byte for byte.

| Review | Eligible prediction, rounded | Each excluded prediction |
|---|---:|---:|
| [#21](https://github.com/LinMake/BayesPesisSim/pull/21#issuecomment-7949258245) | 0.50000000 | 0.4 |
| [#22](https://github.com/LinMake/BayesPesisSim/pull/22#issuecomment-7949261214) | 0.41462978 | 0.4 |
| [#23](https://github.com/LinMake/BayesPesisSim/pull/23#issuecomment-7949263983) | 0.76280835 | 0.4 |
| [#24](https://github.com/LinMake/BayesPesisSim/pull/24#issuecomment-7949266024) | 0.40740683 | 0.4 |

Run with Python 3.10 in the project environment. The mixed batch command finds all
four cases on the combined checkout and only the gate case on this branch. The verification used CPython 3.10.22,
NumPy 1.24.4, pandas 1.5.3, SciPy 1.10.1, PyArrow 12.0.1 and Numba 0.57.1.

```sh
python -m pip install -e .
python -m unittest discover -s tests -p "test_scoring*.py" -k mixed_batch -v
python -m unittest discover -s tests -p test_tactical_holds.py -v
python -m unittest discover -s tests -v
python -m pesisresearch.runner_integration --events
```

| Check | Passed | Failed | Skipped |
|---|---:|---:|---:|
| Combined PRs before audit | 565 | 0 | 2 |
| Mixed batches, included above | 4 | 0 | 0 |
| Runner integration, 8 stages | 90 | 0 | 0 |
| New tactical fixtures including command smoke test | 15 | 0 | 0 |
| Combined suite with audit | 580 | 0 | 2 |
| Focused branch with #21 and the audit | 370 | 0 | 2 |

All full suite runs skipped `ArchiveTests.test_archive` and `ArchiveTests.test_forecasts` because
`match_sim/value/predictions.csv` was absent. The runner integration uses synthetic events.
The combined tactical tests also verify exact #21 and #22 fallback with only attempts or only holds
in training, both parities present and the opposite class arriving in the target year.

## Step 1 · What the replay can establish

The earlier local review reported 1,849 attempts, 2 holds in 2026 and 6,755 unknown decisions.
Those are reference counts from the issue. The original resolver gives a stationary runner
a non-attempt only if the appearance contains no live label. Empty and administrative records
can therefore look like holds, while a live batter resolution leaves the attempt unknown.

Start with the opening snapshot of each appearance in periods 0–1 and innings 0–3, excluding
continuations 76284 and 76412. Require third occupied and first and second empty. Count starts
even when the state join fails. Order by game and sequence. Administrative records can leave
gaps in sequence numbers. Require consecutive appearance numbers within the same half and
inspect the very next exported play. Preserve verified trailing skips for inspection and
exclude them from the active batter's labels using the shared normalization rule.

| Evidence | Audit treatment |
|---|---|
| Aligned starting runner scores, is wounded or is put out on an ordinary attempt | Keep the #21 confirmed outcome if checks agree. An explicit runner out can be the third out. A wound need not add an out. |
| Generic, pitcher or fielder pickoff of the starting runner | `pickoff`, outside both fits. #21 can count a suffixed pickoff as a failure through the original exact-string comparison. Inspect this difference locally. |
| Same runner on third throughout, single live batter outcome, consistent snapshots and linked next batter | Record `stay_batter_reached`, `stay_batter_out` or `stay_batter_wound` for review. Each remains unknown for tactical inference. |
| Third out without the runner's attempt, terminal foul, technical play or active skip | Separate constrained endings from candidates. |
| Incomplete or repeated turn, missing successor, missing state or ambiguous action | Retain a reason and the linkage result. Never look into a later half to complete the case. |
| Duplicate state, conflicting actors or snapshots, replay issue or incompatible scoring credit | Quarantine. A missing point credit on its own supplies no evidence of a hold. |

The next batter's **opening** bases and outs must agree with the final snapshot, the model's
destination and the next state. No outcome of that next batter is needed. The replay derives
successive snapshots from the same feed, so agreement is a continuity check. Even a clean stay
can reflect a failed play or lack of opportunity. Intent would require a separate contemporaneous
source, such as a documented hold instruction. This export contains no such field. Consequently
the stricter tactical `holds` column is zero by construction. The original `gate_holds` and the
three types of observed stays are available separately. No candidate becomes training data.

### Interpretation and cost

The hypothesis is that a completed live play followed by a consistent next opening can
distinguish a verifiable stay from incomplete evidence. Hitting a particular count of stays
is not a target. Compare the three candidate types by season and outs and inspect examples
before interpreting any difference as tactical. The audit estimates no probabilities, uses
no priors and draws no simulated outcomes. Sorting P replay rows costs O(P log P).
The joins and trace use memory proportional to the replay, state and credit tables.
All subsequent observations are for label review only and must stay outside the predictors.

### Local reproduction and review

Use the [data contract](../../data/README.md) and complete steps 01, 02, 02b and 03 on one
2021–26 archive. Step 04 supplies the predictions required for the two archive tests.
With an existing archive, point `PESIS_OUTPUT` at its output root. Run from the checkout root.

From an activated Python 3.10 environment in PowerShell, check the candidate output root
before running. Use the root containing all three prepared inputs from the same run.
If the night directory contains only simulation results, point the variable at the complete
output tree instead. The raw archives and local configuration can stay on the local machine.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
$env:PESIS_OUTPUT = (Resolve-Path .\outputs\night -ErrorAction Stop).Path
foreach ($item in @("reconstruction/plays", "integrity/events.parquet", "match_sim/value/states.parquet")) {
    if (-not (Test-Path (Join-Path $env:PESIS_OUTPUT $item))) { throw "Missing $item" }
}
python -m unittest discover -s tests -p test_tactical_holds.py -v
if ($LASTEXITCODE -ne 0) { throw "Synthetic checks failed" }
python -m pesisresearch.tactical_holds --sample 5
if ($LASTEXITCODE -ne 0) { throw "Audit failed" }
python -m unittest discover -s tests -p test_archive.py -v
```

The audit reads the replay plays, model states and integrity events. Each run creates a
timestamped `research/TacticalHolds_*` folder under the output root. Keep it private.

1. Check `manifest.json` for input and code hashes. In `yearly.csv` use the **all** rows
   to compare `gate_attempts`, `gate_holds` and `gate_unknown` with the reference.
   Other gate exclusions have their own count. Explain discrepancies before fitting.
2. Read `folds.csv` by target year, split and starting outs. Training begins in 2021 and
   ends before the target season. Coverage divides classified decisions by all replay
   starts. Empty strata have zero starts and blank coverage. Candidates and quarantines
   are subsets of unknown decisions. Avoid summing **all** with individual out counts.
3. Use `exclusions.csv` for annual causes and `reasons.csv` for fold-specific causes.
   Join `decisions.csv` to the original replay by game, period, inning, turn and appearance.
   Compare original gate labels, runner detail, point credits, next linkage and audit reason.
4. Inspect `review.csv` by game and `start_sequence`. It includes all original holds and
   up to five candidates per year and type, sampled with seed 30. Check the original group
   and following opening state for actor identity, outs, evidence of a completed turn,
   point tags, skip markers and possible coercion by the rules. Report only aggregate
   numbers reviewed, confirmed stays, unresolved intent and disagreements by reason.

**Pending local review.** Reproduce the archive checks, inspect the sampled events and record
coverage changes. If independent evidence supports both classes, evaluate #21 first and #22
separately. Conditional scoring can proceed on confirmed attempts with the attempt decision
fixed. Before promotion, compare each step with its parent and frozen control on identical
fixtures and seeds, then repeat structural, rolling 2023–26 and secondary 2025–26 bankroll
checks. There is no new match accuracy or profitability estimate from this audit.
