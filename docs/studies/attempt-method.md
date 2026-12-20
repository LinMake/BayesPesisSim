# Scoring joker timing and attempt models

## Define the scorer before the game

For each of the two announced lineups, rank the three joker slots by the player's number of confirmed scoring attempts with a lone runner on third in earlier completed seasons from 2021. Retain the unique leader if the maximum is positive. This measures historical usage, not finishing quality. It can favor veterans. Team-games without a unique leader remain in the match experiment. Their policy is unchanged under Reserve.

We can assign a leader for 1,682 of 1,800 team-games. The historical comparison uses slot availability as in the [joker audit](joker-method.md). Stop at the first repeat conflict in each half-inning and retain earlier appearances. A missing regular cursor does not prevent tracking which slots have been used. A substitute may occupy a starter's slot.

At the first appearance with third occupied, including multiple runners, count whether the leader had already appeared in this half-inning. Count the selection on the current appearance separately. Repeat the check on all lone-third appearances, which may follow an earlier chance. The 1,000-draw audit compares these same definitions in HB3 and Player. Simulated and observed half-innings have different paths, durations and opportunities. This measures usage conditional on reaching a situation. It does not show that saving a joker would have improved the historical result.

## Matched experiments

Use 10,000 matched simulations per fixture over 900 matches, 2023–26. Reset the random stream for each match replication. The HB3 and Player controls must reproduce each previously archived annual match output exactly. HB3 is the longer-running research benchmark. Player is the direct control for each branch. It includes the [player-specific joker policy](joker-decisions.md). Neither branch uses the post-hoc Lone policy.

* Reserve is a standalone diagnostic. When third is unoccupied halve the leader's selection mass and transfer the difference to regular batting. No other joker gains probability. The fixed half reduction was chosen to test direction, not optimized. This can act again later in the half if third becomes empty.
* The other branch retains Player without Reserve. Replace only the chance of a confirmed scoring attempt at the start of an appearance with a lone runner on third. First use outs alone, then add a four-group batting role, exact batting slot and finally player history. Each step retains the preceding estimate as a prior. The outs-only comparison removes existing skill and role information for this probability, so compare adjacent steps as well as against Player.

The binary target is the presence of a single runner-matched, non-pickoff point-3 tag, successful or failed. The complement includes untagged and ambiguous appearances. A missing tag cannot establish intent. Keep the existing success probability conditional on a recorded attempt and keep the outcome distributions within all three categories. For a given state, batting group and simulated ability, let c be the proposed attempt probability and q the existing success probability. The joint destination and run distribution is

    (1 − c) F_other + c [(1 − q) F_failure + q F_success].

The code checks that the original probability recovers the original CDF. Event scoring evaluates the original rates at the pregame mean effect, while simulated controls retain random ability shifts. Attempt forecasts use announced lineups and select the slot and outs from each observed situation for scoring. Match forecasts generate all situations themselves.

## Estimation

Fit only on completed earlier seasons from 2021–26, matching the detailed opportunity archive. The first 2023 forecast uses 2021 and 2022. Estimate each cell with (confirmed attempts + prior strength times prior mean) divided by (appearances + prior strength). Shrink outs toward the global rate with strength 20, role within outs toward outs with 40, and exact slot within outs toward role with 40.

For Batter, take one penalized logistic update per historical batter, using the fitted slot rate p as offset. Add sum(y − p) / (4 + sum(p × (1 − p))) to the log odds. Here y indicates a recorded attempt. The fixed precision 4 corresponds to a prior standard deviation of 0.5 on the logit scale. A new player retains the slot estimate. These constants were fixed for the screen without searching test results.

Evaluate all four probability metrics, paired date-clustered loss intervals, season stability and third-only role totals. Historical seasons have already been studied repeatedly. Intervals do not include fitting uncertainty or selection across experiments. Returns have no role in feature selection.

## Reproduction

Run from the repository root after the [joker decision study](joker-method.md), with the same data and output root.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m pesisresearch.joker_timing
python -m pesisresearch.scoring_attempt
python -m pesisresearch.attempt_report
python -m unittest discover -s tests
```

TimingAudit stores the initial comparison, AttemptAudit stores the slot counters, Attempts holds simulation outputs and AttemptResults contains the aggregate publication tables. Keep fixture-level prices and player histories local.
