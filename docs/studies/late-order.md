# Interrupted turns, recorded skips and late rotation pressure

**Retain the frozen TrackRun2 forecasting benchmark. Use FourthOpen and CleanClock as comparison points for further research.** The new adjustments improve specific batting decisions and late out rates. They do not establish better match forecasts. The next priority is to trace the shortage of turns before the final three positions and separate scoring attempts from their success at matched base states, especially with a runner on third and an odd run total.

## Match forecasts

Results use the average of three independent repeat probabilities on 900 games. Lower log loss, Brier and calibration error (ECE) are better. Higher AUC and accuracy are better.

| Model | Log loss | Brier | AUC | ECE | Accuracy |
|---|---:|---:|---:|---:|---:|
| FourthOpen | .540079 | .182492 | .793616 | .035451 | 73.56% |
| CleanClock | .539917 | .182457 | .793434 | .040185 | 73.78% |
| Return | .539932 | .182450 | .793330 | .037294 | 73.56% |
| Marked | .539915 | .182436 | .793451 | .038397 | 73.67% |
| Last | .540008 | .182495 | .793348 | .034813 | 73.44% |
| Three | .540145 | .182524 | .793123 | .034391 | 73.44% |
| Score | .540334 | .182612 | .793110 | .032268 | 73.56% |

Marked's log loss difference versus CleanClock was −.000002 with a paired interval of −.000290 to +.000298. It improved only 2023 and one of three independent repeat streams. Three led on stream 0 (.539097) and lost to CleanClock on two of three repeats. Score had the lowest binned ECE but higher log loss than CleanClock on every stream. Every paired log loss and Brier interval on the averaged forecasts included zero.

## Bankroll

Quarter Kelly, 10% minimum edge and a 5% cap per wager. Annual columns reset to EUR 1,000. The continuous account starts once in 2025.

| Model | 2025 EUR | 2026 EUR | Continuous EUR | Bets | Max drawdown | Profitable policies / 30 |
|---|---:|---:|---:|---:|---:|---:|
| FourthOpen | 1,181 | 929 | 1,096 | 110 | 40.1% | 4 |
| CleanClock | 1,198 | 869 | 1,041 | 110 | 42.9% | 2 |
| Return | 1,141 | 877 | 1,000 | 111 | 42.6% | 2 |
| Marked | 1,173 | 881 | 1,033 | 109 | 42.6% | 2 |
| Last | 1,196 | 884 | 1,058 | 110 | 42.3% | 2 |
| Three | 1,074 | 863 | 927 | 107 | 43.4% | 0 |
| Score | 1,200 | 859 | 1,030 | 111 | 43.7% | 2 |

Last had the highest continuous balance among the five new models. Its individual repeat balances ranged from EUR 973 to EUR 1,057. Filtering the high-payout market raised the averaged-forecast result to EUR 1,075. Every model lost money under this reference policy in 2026.

All 328 tests passed. The report reproduced the four annual CleanClock controls byte for byte and verified replay counts, forecast alignment, prices, simulation offsets and ledger balances.

[Interruptions](late-results/interruptions.csv) · [Skip evidence](late-results/gaps.csv) · [Remaining batters](late-results/depth.csv) · [Repeated depth checks](late-results/repeat_depth.csv) · [Rotation stops](late-results/clock.csv) · [Structure](late-results/structure.csv) · [Match scores](late-results/metrics.csv) · [Paired intervals](late-results/pairs.csv) · [Reference balances](late-results/policy.csv) · [All strategies](late-results/grid.csv)

## Structural results

Stream 0 compares the same 898 replay fixtures. For the consistent-position sample, 805 of 4,153 links (19.4%) returned the same batter. Return raised the simulated same-slot rate from 9.1% to 13.8%. Simulated slots proxy for identity. Marked barely changed skipped positions (7,319 to 7,305 versus 8,255 in consistent replay rows). The unverified gaps alone cannot explain the excess stops.

| Model | Regulation turns | Runs | Explicit rotation stops | One left | Terminal at one left | Scored at one left |
|---|---:|---:|---:|---:|---:|---:|
| Observed | 122,296 | 11,103 | — | 1,809 | 71.2% | 21.1% |
| CleanClock | 116,310 | 10,296 | 1,844 | 2,692 | 28.0% | 8.6% |
| Return | 116,318 | 10,286 | 1,852 | 2,703 | 28.0% | 8.7% |
| Marked | 116,338 | 10,294 | 1,846 | 2,697 | 28.1% | 8.7% |
| Last | 116,226 | 10,233 | 1,195 | 2,695 | 53.3% | 7.5% |
| Three | 115,263 | 10,044 | 977 | 2,176 | 52.7% | 7.5% |
| Score | 115,454 | 10,280 | 970 | 2,171 | 52.0% | 12.0% |

The replay terminal column measures recorded third outs. Scoring means at least one run. The two events may coincide. Explicit stops exclude simultaneous terminal transitions or winning chases. The prior audit found 629 candidate rotation endings, of which 372 matched the reconstructed rule. These are uncertain comparators. Replay exposure uses the full panel for turns and runs, and consistent positions for depth.

| Eligible batters | Observed turns | CleanClock | Three | Observed any out | CleanClock | Three |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 5,540 | 4,824 | 4,832 | 43.6% | 36.0% | 42.7% |
| 2 | 3,464 | 3,681 | 3,478 | 49.0% | 37.4% | 48.8% |
| 1 | 1,809 | 2,692 | 2,176 | 78.1% | 39.0% | 64.3% |

Three improved the out frequencies at two and three left. It still reached three remaining too rarely and one remaining too often. Score recovered 236 runs versus Three but still undershot the replay by 823. Fewer explicit stops partly reflect more terminal transitions, without repairing the shortage of total turns.

## Replay evidence

The [order clock study](order-clock.md) found too many explicit rotation stops. This follow-up starts from CleanClock, which excludes candidate rotation endings from the transition fit, retains repeated two-run extensions and makes the remaining number of eligible batters explicit. FourthOpen is an additional forecast reference.

Across 122,296 appearances in 898 regulation replays, 4,198 regular third-out turns had an identifiable regular opener for the same team in the next inning of that period. Flag a possible interruption when the third out occurred on hit one or two and the current batter was absent from the recorded actor list. The flag is imperfect. A runner out can occur after a batter has completed their turn.

| Ending | Eligible | Same slot | Same slot and batter | Return rate |
|---|---:|---:|---:|---:|
| Possible interruption | 1,771 | 626 | 592 | 33.4% |
| Other | 2,427 | 219 | 216 | 8.9% |

A further 37 same-slot openings changed player identity. They may reflect substitutions or record discrepancies. The audit measures observable returns and cannot determine the umpire's ruling. The flag, next batter and next inning are never inputs to a forecast. A third out already ends the current half. The intervention changes the following regular opener distribution.

For skips, match verified trailing skip events in sequence between successive regulars, including across intervening jokers. Require the exact ordered positions implied by the gap, including wraparound. Ignore apparent gaps across innings. In consistent sequences with empty bases, 4,811 of 4,930 gaps (97.6%) matched exactly, accounting for 7,508 of 7,790 positions. With occupied bases, 128 of 239 consistent gaps also matched. The test only changes empty-base decisions because occupied-base skips require additional treatment of active runners. Conflicting sequences remain in the audit. A verified marker supports a skipped position, without establishing tactical intent.

## One change per step

| Model | Change from previous row |
|---|---|
| CleanClock | Archived repeated-pair reference with censored transition fit. |
| Return | Replace the existing same-slot opening probability after a regular terminal event using the previous base/out state and regular cursor. |
| Marked | Refit within-half empty-base skip distances on zero gaps and exact marked gaps. |
| Last | Adjust the distribution of out outcomes when one batter remains. |
| Three | Use separate adjustments with two and three remaining as well. |
| Score | Add a scoring adjustment at each of these three depths. |

Return shrinks to the opening policy with 30 prior observations and preserves relative probabilities among alternatives. The simulator carries the previous state across just one inning boundary. The original joker opener draw remains first. If a joker opens, no regular return adjustment is applied. Marked uses 30 prior observations from the frozen skip policy by outs and cursor. It excludes ambiguous positive gaps rather than treating them as zero. Neither intervention changes the underlying player skills.

Count eligible batters **including the current one**, after charging any skips, before seeing the outcome. Include unused jokers. The historical count excludes the first conflicting position and subsequent turns within that half. For each base/out state, compare three outcomes (no out, nonterminal out, third out) to earlier usable transitions excluding candidate terminal endings. Smooth the background with half a count per category and each local distribution with 40 background observations. Apply relative weights to complete transitions by rejection sampling. Score adds a log odds adjustment for any run, using 50 prior observations centered on the out-adjusted historical distribution and a bound of ±1.6. Scoring and outs can occur together, so this may also alter realized out rates.

These are pooled tactical adjustments. Player and runner effects in proposals can make simulated rates differ from the fitted rates. A terminal destination proxies the third out in simulation. Explicit clock exhaustion and winning chases have separate stopping logic. In the replay, out counts come from recorded outs. Return summaries should be pooled across depths because the historical link is stored on the ending batter and the simulated link on the next opener.

## Reproduction

Use the project environment and prior inputs, including completed CleanClock and FourthOrder streams 0–3. Run from the repository root.

```powershell
python -m pesisresearch.late_report --audit
python -m pesisresearch.late_order
python -m pesisresearch.late_order --replicate
python -m pesisresearch.late_report
python -m unittest discover -s tests
```

Fit each addition using 2021-onward regulation history strictly before the prediction year. Evaluate 900 rolling matches in 2023–26. Exclude two continuation games from replay diagnostics. Rerun CleanClock on stream 0 for byte comparison. Use 10,000 simulated matches per fixture per stream. Average the three repeat forecasts at offsets of 40, 80 and 120 million before scoring and settling, excluding stream 0. Archived controls use corresponding offsets. Whole-date paired bootstrap intervals condition on forecasts and omit model selection uncertainty. The same outcomes recur across streams.

Use 442 priced matches, EUR 1,000 per year and a separate continuous account. Same-day stakes share the opening bankroll. Cross full, half and quarter Kelly with 0%, 5%, 10%, 15% and 20% minimum edges and 5% or 10% caps per wager. Edge is probability times decimal price minus one. The filtered policy excludes the one market with payout above 100%. These historical results do not establish future profitability.
