# Does situational scoring success improve TrackRun2?

[Issue #30](https://github.com/LinMake/BayesPesisSim/issues/30), first match contrast.
M0 is the archived TrackRun2 simulator. M1 (FinishContext) changes the probability
that the starting runner scores on a confirmed attempt from third alone in regulation.
The experiment is off by default. It leaves the attempt and parity switches off.
The [context estimator](../work-orders/03-scoring-finish.md) is from #23.

## Evidence and timing

Join the usable third-alone point opportunities to normalized origin-3 runner
outcomes on game, period, inning, turn and appearance. Require a unique key,
regulation period 0–1, inning 0–3, a positive appearance number, matching runner
and batter identities, and matching state, slot and transition. Exclude continuation
fixtures, pickoffs including longer pickoff labels, unaligned plays, quarantines,
unsafe markers and unresolved records. The point tag must confirm the same outcome
as the runner's record. A score counts as one, an ordinary out or wound as zero.
Runs can belong to another player. Total runs only help verify the transition join.

This agreement requirement is conservative and may select an easier subset.
Compare the two evidence sources in `coverage.csv` before comparing event scores
with the 1,198 attempts cited in #30. The five disjoint groups are actor only, tag
only, neither, disagreement and eligible. Quarantines overlap these groups.
`eligibility.csv` gives the first failed check by year and outs. A missing record
never establishes a hold. All excluded rows stay in the frozen transition sample.

Each 2023–26 test season uses a new success fit and destination partition trained
from 2021 through the preceding season. The global posterior mean is
`(scores + 0.5) / (attempts + 1)`. Shrink each outs group to that mean with
30 prior observations and each (outs, role) group to its outs mean with 50.
Role is `(slot - 1) // 3`. Empty groups inherit their parent. With no history
the event prediction is missing and the match keeps its original transition.

M1 queries the simulated slot and outs. No observed test-season event, eventual
lineup change or price is a predictor. Both arms retain the archive's lineup,
team and player forecasts, joker decisions, sampled identities, first/second
runner effects and HB3 on first. Those inherited controls include older history
and pre-match updates from earlier weeks. Only the new third-base fit and
partition use strictly preseason data starting in 2021.

## Preserving the attempt decision

A proposal can be rejected by the existing batter skill weighting. Changing
the proposal before that step would also change the accepted attempt frequency.
Instead, first draw the original accepted item `i = 25 * runs + next_state`.
For each role and outs, split its original counts into eligible failures, eligible
scores and everything else. Add 120 pooled observations per role at fixed outs,
as in `credit_tables`. After dividing by each item's count, the two eligible
shares are `f_i` and `s_i`. Ability and skill weights depend only on the item
within this context, so they cancel in these shares.

Draw the latent class from those shares for the accepted item. Leave the entire
remainder untouched. For an eligible attempt let `w_i` be the original item CDF
increment times its Reach acceptance probability. Compute

```text
F = sum_i w_i f_i
S = sum_i w_i s_i
p = S / (F + S)
```

For target q above p, switch a fraction `(q-p)/(1-p)` of failures to scores.
For q below p, switch a fraction `(p-q)/p` of scores to failures. Redraw a switched
item from the full target distribution proportional to `w_i s_i` or `w_i f_i`.
If either class lacks support, keep the parent and count the fallback.
This implements the #23 mixture after acceptance. It preserves the attempted
mass and the within-class joint distributions of runs and next states. Later
opportunities can change because the new transition changes the match.

Counter-based uniforms keyed to the paired replication and half use disjoint
appearance ranges for identities (0–149), class (150–299), switch (300–449)
and destination (450–599). They consume no draws from the match generator.
The compiled intervention uses constant scratch space and at most two passes
over 125 items per eligible attempt. It never runs in extra innings.

## Reproduce locally

Use Python 3.10 in the project environment. Select the same complete output
root used for the [runner studies](../runner-runbook.md). It must contain
`research`, `reconstruction` and `match_sim`. Set `PESIS_OUTPUT` only if that
root differs from the default `outputs`. Keep all snapshots and private files local.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m unittest discover -s tests -v
python -m pesisresearch.runner_integration --events
```

The event check reads the latest completed `third_*` and normalized
`RunnerOutcomes_*` exports. If rebuilding them from the prepared archive, use

```powershell
python -c "from pesisresearch.tag_history import main; main(3)"
python -m pesisresearch.runner_outcomes --first 2021 --last 2026
```

Start with the event report. Review the counts, exclusion reasons, support
and fallback paths in `coverage`, `eligibility`, `estimates` and `events`.
The private `event_predictions` table permits a common-row check.

```powershell
python -m pesisresearch.finish_study
```

For matches, also supply the original H00 inputs, completed `opportunity`,
`tags`, `RunnerMovements` and `RunnerTrackSim` snapshots. The first command
below checks M0 alone and is optional. The paired run also checks M0 every year.

```powershell
python -m pesisresearch.finish_study --matches
python -m pesisresearch.finish_study --matches --enable-success
```

The frozen set has 900 fixtures and 10,000 trials each. For stream k the first
seed in season y is `100000000 + 40000000*k + 10000000*(y-2023)`. The driver
stops before that season's M1 if the ordered IDs, column names or any of the
five M0 outputs differ from the archived CSV after round-trip parsing.
Repeat promising results with the corresponding completed `RunnerSeedSim1`,
`RunnerSeedSim2` and `RunnerSeedSim3` snapshots.

```powershell
foreach ($k in 1,2,3) {
    python -m pesisresearch.finish_study --matches --enable-success --stream $k
    if ($LASTEXITCODE -ne 0) { break }
}
```

## Interpretation

Each run creates a fresh `research/FinishStudy<stream>_*` folder and records
input hashes, source hashes and settings. The match run also records the
`FinishTracking_*` folder for the inherited controls. Use completed snapshots only.

- Compare `observed` and `simulated` by year, inning and outs. Simulated counts
  sum expected events over fixtures and sides, already divided by trials.
  Compute attempts per start and scores per attempt only for positive denominators.
  `changed` counts changed items, which can differ from class switches.
  Observations include usable starts only. TrackRun2 plays complete turns,
  while actual final turns may be censored. See `structure` for run totals.
  The wider #27 rotation, skips, remaining batters and joker checks are still pending.
- Read `metrics`, `calibration`, `paired` and `stability` together. Compare annual
  and pooled log loss, Brier, AUC, accuracy and calibration. Inspect early-season
  results and worst-season log loss. Negative M1 minus M0 loss favors M1.
  Whole-date paired intervals measure fixture uncertainty. Compare separate
  streams for Monte Carlo variation. Treat small or unstable gains as inconclusive.
- When validated local `data/odds.csv` is available, check `price_coverage`,
  `bankroll` and the ledgers for 2025–26. Annual rows restart at €1,000.
  The pooled account runs continuously. Check quarter Kelly at 15% minimum
  edge and 5% and 10% caps, ROI, drawdown and profit excluding the five largest
  wins at fixed stakes. The default reference file uses 10% edge. Use the full
  grid for 15%. Flat €50 staking remains a separate check. Profit is secondary.

## Validation status

Historical replay, match accuracy and bankroll results are pending. Keep M0
as the benchmark until the paired evidence and structural checks are reviewed.

Code revision `02cac85bc11095472c2097dfad19f161b9863cb7` on #23
(`9cfd894300a89e80601eae30e71b81e409d73173`) was checked with Python 3.10.22,
NumPy 1.24.4, pandas 1.5.3, SciPy 1.10.1 and Numba 0.57.1. The standalone
suite passed 373 tests with two skips. The separate runner integration passed
90 checks in eight stages. The two archive tests require private predictions.

Run the 14 focused synthetic checks with

```powershell
python -m unittest discover -s tests -p test_finish_study.py -v
```

These cover the evidence join, missing identities, chronological fits, empty
history, pooled destination shares and exact agreement with the analytical
mixture under asymmetric acceptance. The compiled driver checks identical
inactive scores and counters, both endpoints, independent streams, conflict
guards, extra innings and a synthetic two-fixture archive round trip.

Applying the same code to a temporary integration of #21–#29 and the #31
audit gave 594 passes, two archive skips and no failures. The tested research
heads are recorded in the [#31 audit log](https://github.com/LinMake/BayesPesisSim/blob/b4525cca5fd969a68e73102a6fdfa6d883fc8d33/docs/studies/tactical-holds.md).
