# Why scoring attempts go to different batting roles

The [role audit](advance-roles.csv) found a consistent shortfall for slots 10–12 with a lone runner on third. These slots accounted for 58%, 57%, 59% and 66% of confirmed scoring attempts in 2023–26. The matched HB3 simulation estimated 29%, 30%, 32% and 32%. With a lone runner on second, the aggregate share was 28.6% observed vs 20.1% simulated.

## One change

The original simulator draws a regular batter or joker slot from a distribution indexed by base state and regular batting cursor. If the chosen joker was already used in that half-inning, the regular batter takes the turn. Available removes the used slots' probability mass and rescales the remaining choices, including the regular batter. The change applies throughout the match. The reported counts below concern third-only starts. No event-rate parameters change. We checked equal conditional event forecasts and an identical HB3 simulation file for each year.

| Third-only situation | Observed | HB3 | Available |
|---|---:|---:|---:|
| All starts | 5,659 | 6,363 | 6,366 |
| Joker starts | 1,664 | 1,015 | 1,119 |
| Confirmed attempts | 1,180 | 1,142 | 1,164 |
| Joker attempts | 709 | 348 | 399 |
| Joker share of attempts | 60.1% | 30.5% | 34.3% |
| Joker successes | 296 | 149 | 169 |
| All successes | 563 | 560 | 572 |

**The aggregate success count hides opposite errors across roles.** HB3 estimates about 411 regular-slot successes where 267 were recorded. It also underestimates how often jokers get the opportunity and how often a joker appearance has a confirmed attempt. Conditional joker success is close at 42.7% simulated vs 41.7% observed. Historical coverage, substitutions and differences in stopping rules can affect exposure totals. These are diagnostics, not proof of the cause.

## Match and bankroll evaluation

The change moved the joker share in the right direction but closed only about one eighth of the gap. Log loss rose from 0.540234 to 0.540500. The paired difference interval was −0.000586 to +0.001085. Brier rose to 0.182553, AUC fell to 0.793108 and ECE rose to 0.030090.

Quarter Kelly with 10% minimum edge and a 5% cap ended at EUR 935.63 vs 900.59 for HB3. Annual EUR 1,000 accounts ended at 1,068.64 and 875.54. The higher combined balance still represents a loss. Keep HB3 unchanged.

The next audit should reconstruct which joker slots remained eligible just before each historical appearance. Check if a team's decision to use a joker can be estimated separately from the choice of a particular joker. Avoid treating the current unconditional probabilities as preferences among eligible players. Test the decision model before adding any more scoring skills.

[Annual roles](joker-roles.csv) · [Four metrics](joker-metrics.csv) · [Intervals](joker-paired.csv) · [Policy](joker-reference_strategy.csv) · [30 strategies](joker-bankroll.csv)

After the two advancement studies, run the following with the same output root and interpreter.

```powershell
python -m pesisresearch.role_audit
python -m pesisresearch.joker_check
python -m pesisresearch.joker_report
```
