# Remaining jokers by appearance on FourthOpen

**Keep FourthOpen for match research and TrackRun2 as the frozen benchmark.** Count improved joker call prediction in every season. The additional information about exactly which slots remained gave a small further improvement in pooled call loss. None of the changes reliably improved match forecasts or bankroll results.

## Availability and timing

In the first inning of each regulation period, the gap emerges after turn seven. The original simulation stream gives these rates for turns seven onward, pooling reached appearances.

| Model | Turns | At least one left | Called if available | Joker share of turns |
|---|---:|---:|---:|---:|
| Replay | 12,271 | 81.73% | 39.15% | 31.99% |
| FourthOpen | 10,922 | 76.39% | 31.36% | 23.96% |
| Count | 10,809 | 71.94% | 38.12% | 27.42% |
| Remaining | 10,804 | 71.70% | 38.46% | 27.58% |
| Select | 10,803 | 71.71% | 38.47% | 27.58% |

Remaining narrowed the overall gap from 8.04 to 4.42 percentage points. At the observed mix of remaining slots, its call rate would be 31.70%. Differences in availability therefore account for about 4.13 points of the residual gap in this descriptive comparison. All three repeats produced late joker shares between 27.57% and 27.59% for Remaining.

| First-inning turn | Replay available | Remaining available | Replay calls if available | Remaining calls if available |
|---|---:|---:|---:|---:|
| 7 | 98.31% | 98.31% | 31.84% | 35.40% |
| 9 | 86.12% | 81.60% | 37.60% | 42.58% |
| 10 | 77.29% | 67.66% | 47.15% | 44.96% |
| 11 | 65.17% | 53.54% | 62.42% | 46.82% |
| 12 | 53.50% | 41.65% | 83.29% | 41.30% |
| 13 | 27.36% | 30.61% | 18.97% | 18.94% |

The pooled result hides opposite errors. Remaining calls too often at turns seven to nine and too rarely at eleven and twelve. The replay falls from 671 halves reaching turn twelve to 212 reaching thirteen, compared with about 627 to 462 in Remaining. First-inning appearances also remained too low (31,691 versus 33,643) and runs too high (3,040 versus 2,869).

**Next test:** reconstruct regular slots remaining, skips and two-run extensions immediately before turns 9–13. Check whether a joker is compulsory, optional or unavailable in each state. Validate the rotation boundary before adding another fitted call adjustment. The aggregate results alone cannot establish the cause.

## Decision accuracy

Of 122,296 replay appearances in 898 matches, 11 repeated joker slots led to censoring 33 appearances. Among the retained rows, 11,245 had unknown cursors and 8,255 had exhausted their options. These exclusions overlap. Direct scoring covered 102,765 eligible calls or regular turns, including 22,418 joker calls with multiple options. Pool annual losses by their respective observation counts.

| Model | Call log loss | Call Brier | Predicted call rate | Conditional slot log loss | Joint log loss |
|---|---:|---:|---:|---:|---:|
| FourthOpen | .422232 | .133887 | 25.68% | .734240 | .582405 |
| Count | .409398 | .129573 | 27.98% | .734240 | .569571 |
| Remaining | .409293 | .129561 | 28.10% | .734240 | .569466 |
| Select | .409293 | .129561 | 28.10% | .734017 | .569418 |

The observed call rate was 27.91%. Select slightly improved slot log loss but reduced top-choice accuracy from 65.55% to 65.46%.

## Match forecasts and bankroll

Average probabilities across the three repeat streams on 900 games. Lower log loss, Brier and calibration error (ECE) are better. Higher AUC and accuracy are better.

| Model | Log loss | Brier | AUC | ECE | Accuracy |
|---|---:|---:|---:|---:|---:|
| FourthOpen | .540079 | .182492 | .793616 | .035451 | 73.56% |
| Count | .540323 | .182554 | .793368 | .032840 | 73.56% |
| Remaining | .540372 | .182578 | .793302 | .032802 | 73.78% |
| Select | .540425 | .182591 | .793196 | .033913 | 73.78% |

Remaining's log loss was higher in each season. The pooled difference versus FourthOpen was +.000293 with a paired interval of −.000204 to +.000790. All paired log loss and Brier intervals included zero. Improved joker decisions did not translate into a demonstrated match advantage.

Reference policy with quarter Kelly, a 10% minimum edge and a 5% cap per bet. Each year starts at EUR 1,000 in the annual columns. The continuous account starts once and carries its balance forward.

| Model | 2025 EUR | 2026 EUR | Continuous EUR | Bets | Max drawdown | Profitable policies / 30 |
|---|---:|---:|---:|---:|---:|---:|
| FourthOpen | 1,181 | 929 | 1,096 | 110 | 40.1% | 4 |
| Count | 1,142 | 920 | 1,051 | 111 | 41.4% | 3 |
| Remaining | 1,120 | 904 | 1,012 | 109 | 42.8% | 4 |
| Select | 1,146 | 907 | 1,040 | 110 | 42.6% | 4 |

Every reference account lost money in 2026. Remaining finished between EUR 974 and EUR 1,054 across individual repeat streams. Removing the high-payout market raised its continuous balance on averaged forecasts to EUR 1,027. The small historical gains are sensitive to simulation noise and stake thresholds.

All 319 tests passed. The report verified annual control files byte for byte, replay alignment, usage totals, odds, seeds and balances.

[Turns by inning](joker-results/turns.csv) · [Exact used slots](joker-results/masks.csv) · [Availability breakdown](joker-results/decomposition.csv) · [Repeat calls](joker-results/repeat_calls.csv) · [Exclusions](joker-results/exclusions.csv) · [Decision metrics](joker-results/decisions.csv) · [Structure](joker-results/structure.csv) · [Match metrics](joker-results/metrics.csv) · [Paired intervals](joker-results/pairs.csv) · [Reference policy](joker-results/policy.csv) · [Full grid](joker-results/grid.csv)

In turns.csv, free10–12 count turns with that slot unused. Divide by n for availability. In masks.csv, used is the sum of 1, 2 and 4 for previously used slots 10, 11 and 12 respectively. In bands.csv, 0–5 denote turns 1, 2, 3, 4–6, 7–9 and 10+. Blank rates have no qualifying turns.

## Study design

The [inning study](inning-policy.md) found too few late joker appearances. A team can reach a turn with no unused joker, or it can have one available and choose a regular. This audit measures both probabilities **before** drawing the batter. The denominator for each turn is the halves that actually reached it. Simulation counts are averages over draws.

FourthOpen already conditions on base occupancy, outs, regular cursor, used slots and individual slot preferences. Each additional row below changes one component of its parent. All timing effects are adjustments to the existing log odds. The player model, opening order, transition kernel, phase rules and extra innings stay fixed.

| Arm | Parent | Change |
|---|---|---|
| Count | FourthOpen | Add turn number crossed with number of unused jokers to call timing. |
| Remaining | Count | Add a residual timing adjustment for the exact set of unused slots at the same turn. |
| Select | Remaining | At fixed call probability, adjust the relative weights of unused slots by turn and exact set. |

Use separate turns 1–12 and pool 13 onward for fitting. In each timing cell fit a logistic intercept with the parent log odds as offset and a zero-centered normal penalty of precision 10. For selection, count actual choices and sum the unpersonalized conditional slot probabilities among historical calls with at least two options. Multiply existing personalized slot weights by (observed + 20) / (expected + 20) and renormalize. This preserves unavailable slots and leaves the parent unchanged in unseen cells. The selection adjustment can overlap with player preferences. The regularization values were fixed for the study.

Use 2021-onward regulation history strictly before the prediction year for the new fits. The availability audit starts each half with all slots free and marks a slot used only after its appearance. Slots represent batting positions even if players are substituted. At the first repeated joker slot censor that decision and the rest of the half in the availability audit. The original structural totals retain the full replay. For direct scoring and training also require a known regular cursor and at least one unused joker. A later inning may start with an unknown cursor until a regular bats. These direct scores measure choices on observed states. The match simulator follows its own generated states and decisions.

To separate the sources of a call-rate gap, weight each simulated conditional call rate by the observed frequency of its used-slot set in that band. The simulated rate minus this standardized rate estimates the contribution from differences in slot availability. The standardized rate minus the observed rate gives the residual within sets. The residual includes differences in base states, outs, cursors and turn mix. This is a descriptive breakdown. If a simulated set is missing, use the observed rate for it and report the unsupported mass.

## Reproduction

Use the configured environment and local data from the preceding study, including RunnerMovements and completed FourthOrderSim0 through FourthOrderSim3 archives.

```powershell
python -m pesisresearch.joker_remaining
python -m pesisresearch.joker_remaining --replicate
python -m pesisresearch.joker_remaining_report
python -m unittest discover -s tests
```

Roll forward separately through 2023–26. Stream 0 reruns FourthOpen for byte comparison and detailed structural diagnostics. Each arm uses 10,000 simulations per fixture per stream. The three independent repeats use offsets of 40, 80 and 120 million with corresponding archived controls. Score the average of these three probabilities once per fixture, excluding stream 0. Paired whole-date bootstrap intervals condition on the forecasts and omit model selection uncertainty. The same 900 games recur across streams. The replay comparison excludes two continuation games.

The 442 priced matches use EUR 1,000 per annual account and a separate continuous account. Same-day bets share the opening balance. Cross full, half and quarter Kelly with 0%, 5%, 10%, 15% and 20% minimum expected edges and 5% or 10% per-bet caps. Edge equals probability times decimal price minus one. The filtered reference balance excludes a market with payout above 100%. These results are historical simulations.
