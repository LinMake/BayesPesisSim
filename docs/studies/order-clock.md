# Batting order limits, skips and two-run extensions

**Retain FourthOpen as the structural reference and TrackRun2 as the frozen forecasting benchmark.** The nine-position limit resolves most of the excess first-inning turn-13 appearances and much of the joker gap at turn 12. It also shortens regulation halves too much. Counting all inferred jumps as consumed positions worsens that problem. No arm demonstrates a reliable forecast advantage.

## Match accuracy and stability

Score the mean probabilities from the three repeats. Lower log loss, Brier and calibration error (ECE) are better. Higher AUC and accuracy are better.

| Model | Log loss | Brier | AUC | ECE | Accuracy |
|---|---:|---:|---:|---:|---:|
| FourthOpen | .540079 | .182492 | .793616 | .035451 | 73.56% |
| Nine | .540151 | .182510 | .793345 | .035942 | 73.56% |
| SkipClock | .539916 | .182441 | .793585 | .035529 | 73.56% |
| PairClock | .540061 | .182497 | .793424 | .035579 | 73.78% |
| CleanClock | .539917 | .182457 | .793434 | .040185 | 73.78% |

SkipClock and CleanClock gained in 2024 and 2026 and lost ground in 2023 and 2025. SkipClock beat FourthOpen on one of three independent streams, CleanClock on two. The paired log loss differences versus FourthOpen were −.000163 [−.001215, +.000839] and −.000162 [−.001046, +.000691]. Every log loss and Brier interval included zero, including adjacent comparisons. The best observed log loss came from an intentionally incomplete rule with unlimited regular turns after a pair.

## Bankroll

Quarter Kelly, 10% minimum edge and 5% cap, averaged forecasts. Annual accounts reset to EUR 1,000. The continuous account starts once in 2025.

| Model | 2025 EUR | 2026 EUR | Continuous EUR | Bets | Max drawdown | Profitable policies / 30 |
|---|---:|---:|---:|---:|---:|---:|
| FourthOpen | 1,181 | 929 | 1,096 | 110 | 40.1% | 4 |
| Nine | 1,200 | 882 | 1,058 | 110 | 42.3% | 2 |
| SkipClock | 1,124 | 881 | 990 | 108 | 42.7% | 1 |
| PairClock | 1,148 | 875 | 1,005 | 111 | 42.7% | 2 |
| CleanClock | 1,198 | 869 | 1,041 | 110 | 42.9% | 2 |

Every reference account lost money in 2026. Removing the market paying over 100% moved SkipClock from EUR 990 to EUR 1,006. PairClock finished between EUR 927 and EUR 1,064 across the individual repeats. Simulation variability and threshold crossings matter at this scale.

**Next investigation:** classify interrupted turns and substitutions before debiting gaps. Separately measure outs, scoring and continuation when one to three eligible batters remain. Compare matched states to find why so many simulated halves survive with fewer than three outs until the order runs out.

All 324 tests passed. The reports checked the four original control files byte for byte, reached turns, compulsory joker counts, annual fixtures, seed alignment, market correspondence and bankroll arithmetic.

[Replay audit](clock-results/replay.csv) · [Remaining positions](clock-results/positions.csv) · [Clock events](clock-results/clock.csv) · [Joker usage](clock-results/turns.csv) · [Structure](clock-results/structure.csv) · [Match scores](clock-results/metrics.csv) · [Paired intervals](clock-results/pairs.csv) · [Balances](clock-results/policy.csv) · [All strategies](clock-results/grid.csv) · [CleanClock comparison](clock-results/clean/)

## Structural findings

Original stream, first inning of either period. Joker rates are conditional on having at least one joker left. The replay here excludes repeated joker slots from the point of conflict, as in the previous joker study.

| Model | Turn 11 reached | Turn 12 reached | Joker if available on 12 | Turn 13 reached |
|---|---:|---:|---:|---:|
| Observed | 1,180 | 671 | 83.3% | 212 |
| FourthOpen | 883 | 646 | 28.8% | 477 |
| Nine | 880 | 634 | 77.2% | 199 |
| SkipClock | 801 | 476 | 68.0% | 192 |
| PairClock | 800 | 475 | 69.1% | 189 |
| CleanClock | 836 | 502 | 69.5% | 200 |

Nine reduced the absolute turn-13 error by about 95%. The unconditional share of turn-12 appearances taken by jokers rose from 16.3% to 43.0%, close to 44.6% observed. Charging skips then reduced the number of halves reaching turn 12 too far. Resetting the allowance after each pair had a smaller effect.

| Regulation totals | Appearances | Runs | Run pairs | Clock stops alone | Of which after a pair |
|---|---:|---:|---:|---:|---:|
| Observed | 122,296 | 11,103 | 3,456 | — | — |
| FourthOpen | 122,750 | 10,900 | — | — | — |
| Nine | 118,154 | 10,509 | 3,316 | 1,103 | 0 |
| SkipClock | 115,734 | 10,263 | 3,223 | 1,594 | 0 |
| PairClock | 115,149 | 10,198 | 3,190 | 1,747 | 149 |
| CleanClock | 116,310 | 10,296 | 3,238 | 1,844 | 159 |

The observed 629 candidate endings and 372 coincident replay stops are imperfect comparators. PairClock generates far more stops even before counting 732 simultaneous terminal transitions. CleanClock recovered 1,161 appearances, about 16% of the deficit. More halves survived to the explicit limit. The earlier transition fit explains only part of the discrepancy.

## Replay reconstruction

The [joker study](joker-remaining.md) found too many first-inning halves reaching turn 13. Section 12 of the [2025 federation rules](https://www.datocms-assets.com/115766/1731452016-pesapallon-pelisaannot-2025.pdf#page=16) and the [earlier stopping audit](stopping-method.md) motivate a nine-position allowance, three single-use joker slots and extensions when an even-numbered run scores. This is an appearance-level approximation across seasons. It cannot resolve the instant the ball returns home, all free advances, exceptional final-batter home runs or the precise player with advancement rights on each play.

Reconstruct each half in appearance order. The first regular anchors the order even when a joker opened. Start with nine regular positions, consume each numbered turn, and infer intervening gaps modulo nine from the last regular. Do not infer a gap across innings. Preserve the regular cursor when a joker bats. After a transition crosses one or more even run totals, reset to nine positions once with the same cursor and used joker mask. Apply extensions before testing exhaustion. A third out or winning play still ends a half.

The replay covers 122,296 appearances in 898 matches. It has 9,028 inferred skipped positions and 378 gaps with occupied bases. Interruptions, substitutions and ordering errors can resemble tactical skips. There are 353 rows with a regular overrun or repeated joker. The positional breakdown excludes the first conflict and the rest of that half, leaving 121,687 rows. The raw audit retains all rows. It identifies 3,456 completed pairs, 1,870 on joker appearances, and 174 transitions crossing a pair at exhaustion. A pair alone does not guarantee continuation if the half also ended for another reason.

The counter coincides with 372 of 629 previously labelled candidate endings. Third outs coincide with exhaustion 1,264 times. Two apparent exhaustions were followed by further play. The earlier labels use a different approximation. Neither measure is ground truth. Of the 664 consistent first-inning sequences reaching turn twelve, 230 had only jokers left. All 210 consistent sequences reaching thirteen already had at least two runs.

## Sequential comparisons

| Model | Parent | Single intervention |
|---|---|---|
| Nine | FourthOpen | Limit the initial order to nine actual regular appearances. Allow unlimited regular turns after the first pair as an intermediate experiment. |
| SkipClock | Nine | Charge inferred skips against remaining regular positions after the first regular. |
| PairClock | SkipClock | Reapply a nine-position limit after each completed pair. |
| CleanClock | PairClock | Remove earlier candidate-ending terminal rows from the transition and conditional credit tables to test overlapping stopping mechanisms. |

When no regular remains, draw only from unused jokers in proportion to existing selection weights, with a uniform fallback. Stop if none remain. Within-half skips in the simulator require empty bases and are bounded at the final available regular. Nine still advances the cursor across skipped positions. Its counter ignores those gaps. Recorded gaps on occupied bases are retained in the audit. No simulated choices read replay positions. All arms retain FourthOpen's phase treatment, player skills, regular openers and original joker policy. CleanClock refits shared transition tables, so it can also affect extra innings. The other new limits apply only in regulation.

FourthOpen already learns some historical endings through terminal transitions. Explicit limits can therefore count the same mechanism twice. Removing labelled transitions can also remove real outcomes. A simulated terminal code is not necessarily a third out. In clock tables, stops count exhaustion without simultaneous terminal or winning transitions, terminal_ties count overlap with a terminal code, and joker_only counts appearances starting with zero regular positions. The final turn_band pools turns 12 onward. The turns tables retain exact turn numbers and censor the replay from repeated joker slots as in the previous study. Their denominators differ from the stricter positions table.

## Reproduction and safeguards

Use the preceding study's configured data and archived FourthOrder streams. From the project root run

```powershell
python -m pesisresearch.order_clock
python -m pesisresearch.order_clock --replicate
python -m pesisresearch.order_clock --clean
python -m pesisresearch.order_clock_report
python -m unittest discover -s tests
```

All fits use history before the target season. Use 900 rolling match forecasts from 2023–26 and exclude two continuation games only from structural comparisons. Stream 0 reruns FourthOpen for byte comparison. Each stream uses 10,000 simulations per fixture. Average the probabilities from three independent repeats with offsets of 40, 80 and 120 million before scoring and settling. Controls use the corresponding archived streams. Paired whole-date bootstrap intervals condition on the forecasts and omit model selection uncertainty. The same outcomes recur across streams.

For 442 priced matches start EUR 1,000 per year and separately carry the account through both years. Daily bets share the opening bankroll. Cross full, half and quarter Kelly with 0%, 5%, 10%, 15% and 20% minimum edges and 5% or 10% caps per wager. Edge equals probability times decimal price minus one. The filtered policy excludes the one market paying above 100%. These are historical simulations.
