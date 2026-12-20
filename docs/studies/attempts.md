# Scoring joker timing and scoring attempts

**Retain HB3 as the match benchmark.** The simulator spends its leading scoring joker early. Saving that slot improved timing realism, but did not improve match forecasts. Exact batting slot and individual history improved recorded-attempt prediction across all four seasons. Feeding the batter estimate directly into the simulator worsened match log loss relative to Player.

[Methods and reproduction](attempt-method.md) · [Initial timing by year](attempt-early.csv) · [Matched role totals](attempt-roles.csv)

## Was the scoring joker used too early?

The unique leader in prior confirmed attempts among the three announced jokers was identifiable for 1,682 of 1,800 team-games. At the first appearance with third occupied, the leader had already batted in 625 of 9,060 recorded half-innings (6.9%). The 1,000-draw audit estimated 17.9% for HB3 and 14.9% for Player. Both models used the leader earlier than observed in every season. For other joker slots, observed availability was 68.1% versus 68.5% for Player. The shortfall was concentrated in the leading scorer.

| First third-base opportunity | Available | Called if available |
|---|---:|---:|
| Observed | 93.1% | 26.3% |
| HB3 | 82.1% | 16.2% |
| Player | 85.1% | 22.4% |
| Reserve | 92.0% | 22.6% |

Simulation rows above use 10,000 matched draws. The separate Reserve experiment halved the leader's selection mass with third empty. It closed most of the availability gap but barely changed the conditional call rate. The resulting match loss change versus Player was +0.000169 (paired 95% interval −0.000478 to +0.000814). Keep the timing diagnostic. Do not adopt the fixed reduction.

## Predicting a recorded attempt

There were 1,180 confirmed attempts in 5,659 lone-third appearances. Missing and ambiguous tags count as no confirmed attempt, which cannot reveal intent. HB3, Player and Reserve have identical forecasts for a fixed situation and batter. The four replacement models all use the Player policy, without Reserve. They keep conditional scoring success fixed. The first replacement resets attempt estimation to outs alone. Each following row adds one input.

| Attempt model | Log loss | Brier | AUC | ECE | Mean forecast |
|---|---:|---:|---:|---:|---:|
| Existing | 0.410548 | 0.126963 | 0.78308 | 0.02074 | 21.03% |
| Outs | 0.465818 | 0.150824 | 0.67362 | 0.00525 | 20.64% |
| + Role | 0.410761 | 0.126831 | 0.77370 | 0.01608 | 21.12% |
| + Slot | 0.399756 | 0.122491 | 0.79298 | 0.01692 | 21.48% |
| + Batter | 0.397374 | 0.121408 | 0.79844 | 0.02004 | 22.38% |

Slot improved loss relative to Player by 0.010792 (difference interval −0.014572 to −0.007026). Batter improved it by 0.013174 (−0.017965 to −0.008545). The incremental Batter vs Slot difference of −0.002382 remained uncertain (−0.005543 to +0.000734). Slot was better in 2025 and 2026. For joker appearances the batter term improved loss from 0.5216 to 0.5085, while regular-batter loss rose from 0.3490 to 0.3511. The observed overall rate was 20.85%. Batter overpredicted the average.

## Predicting matches

Both control models reproduced their archived annual fixture outputs exactly. The evaluation spans 900 matches from 2023–26. Lower loss, Brier and ECE are better. The winner column is threshold accuracy.

| Model | Log loss | Brier | AUC | ECE | Winner |
|---|---:|---:|---:|---:|---:|
| HB3 | 0.540234 | 0.182477 | 0.79362 | 0.02748 | 73.44% |
| Player | 0.540188 | 0.182467 | 0.79350 | 0.03183 | 73.22% |
| Reserve | 0.540357 | 0.182535 | 0.79323 | 0.03430 | 73.22% |
| Outs | 0.540076 | 0.182369 | 0.79355 | 0.02819 | 73.33% |
| Role | 0.540389 | 0.182533 | 0.79323 | 0.03245 | 73.33% |
| Slot | 0.540368 | 0.182510 | 0.79319 | 0.02979 | 73.22% |
| Batter | 0.540883 | 0.182696 | 0.79282 | 0.03483 | 73.56% |

Outs had the lowest match loss but the worst attempt loss. Its match advantage versus Player was inconclusive. Batter classified three more winners than Player, yet its match loss worsened by 0.000696 (+0.000155 to +0.001258), with deterioration in 2023, 2025 and 2026. Intervals are exploratory and do not correct for multiple comparisons.

The simulated opportunity mix still differs from the observed one. Player generated 443 joker attempts, Reserve 463, Slot 463 and Batter 490 versus 709 observed. Batter generated 1,189 total attempts versus 1,180 observed. Its near-correct total hides the wrong allocation across batting roles. The direct scores use real situations while the full simulation generates its own. The attempt replacement also removes the original simulated ability tilt from this probability. We cannot assign the loss change to a single cause.

Next test one isolated correction to the decision to call the available leader when third is occupied. Then evaluate slot corrections as residuals around the original attempt probability, preserving the existing matchup variation. Avoid combining changes until their individual effects are understood.

[Annual four-metric results](attempt-scores.csv) · [Paired comparisons](attempt-paired.csv) · [Out and role breakdown](attempt-groups.csv)

## Secondary bankroll evaluation

Quarter Kelly, 10% minimum expected return, 5% maximum stake. Each annual balance starts at EUR 1,000. Combined carries wealth across years.

| Model | Bets | 2025 | 2026 | Combined | Drawdown |
|---|---:|---:|---:|---:|---:|
| HB3 | 110 | 1097.67 | 820.45 | 900.59 | 44.1% |
| Player | 104 | 1119.46 | 792.69 | 887.38 | 44.9% |
| Reserve | 109 | 1092.61 | 794.15 | 867.70 | 45.5% |
| Outs | 103 | 1157.94 | 838.28 | 970.68 | 42.4% |
| Role | 104 | 1120.31 | 787.78 | 882.55 | 45.2% |
| Slot | 105 | 1095.89 | 816.63 | 894.93 | 43.5% |
| Batter | 105 | 1109.86 | 830.16 | 921.36 | 42.8% |

One HB3 policy and two Outs policies finished above the starting capital among 30 per model. The same outcomes and prices are reused throughout. The grid was not used for model selection.

[Reference ledgers summarized](attempt-policy.csv) · [All strategies](attempt-balances.csv)
