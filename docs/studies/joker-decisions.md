# Predicting joker use and identity, 2023–26

**Keep the timing and player models for tactical research. Keep HB3 as the match benchmark.** The player model improved joint action loss over HB3 in every season. Match log loss improved in 2024 and 2025 only. All controls reproduced the archived HB3 fixture outputs in all four years. Conditional scoring probabilities for a given situation and slot stayed identical.

[Reconstruction and reproduction](joker-method.md) · [Availability audit](joker-study-audit.csv) · [Annual decisions](joker-study-decisions.csv) · [Identity checks](joker-study-identities.csv) · [Paired action intervals](joker-study-contrasts.csv)

## Forecasts conditional on the actual game situation

Timing used 104,245 eligible decisions. The recorded call rate was 27.86%. HB3 predicted 17.94% on average. Conditioning on used slots increased this to 25.64%. Timing log loss fell from 0.492702 to 0.421247, Brier from 0.161397 to 0.133514 and ECE from 0.09925 to 0.02219. AUC rose from 0.81570 to 0.84518. The date-paired loss difference was −0.07146 with a 95% interval of −0.07358 to −0.06925.

Slot and actual player accuracy use 22,724 joker calls with at least two eligible slots. The joint score includes regular batters and all eligible joker calls.

| Addition | Conditional slot loss | Slot accuracy | Actual player accuracy | Joint loss |
|---|---:|---:|---:|---:|
| HB3 | 0.85552 | 53.68% | 52.40% | 0.67919 |
| When | 0.85552 | 53.68% | 52.40% | 0.60774 |
| Which | 0.86055 | 54.63% | 53.34% | 0.60884 |
| Player | 0.73513 | 65.52% | 64.01% | 0.58149 |
| Lone, exploratory | 0.72728 | 66.28% | 64.75% | 0.57978 |

Which increased top-choice accuracy but worsened slot loss by 0.00503. Adding past usage of the announced player reduced it by 0.12543 (95% interval −0.13127 to −0.11972). The model uses slot availability as a proxy. Substitutes can make the actual batter differ from the announced player.

For a lone third-base runner the Player model's actual identification rate fell to 39.1%, below Which at 48.2%. Estimating a separate historical preference for this situation raised it to 56.0%. This follow-up was informed by evaluation results. It requires prospective confirmation.

## Match accuracy comes first

Each model had 10,000 matched draws per fixture across 900 matches. Lower log loss, Brier and ECE are preferable. Higher AUC and winner accuracy are preferable.

| Model | Log loss | Brier | AUC | ECE | Winner accuracy |
|---|---:|---:|---:|---:|---:|
| HB3 | 0.540234 | 0.182477 | 0.79362 | 0.02748 | 73.44% |
| When | 0.540854 | 0.182751 | 0.79272 | 0.02972 | 73.22% |
| Which | 0.540739 | 0.182694 | 0.79296 | 0.03184 | 73.22% |
| Player | 0.540188 | 0.182467 | 0.79350 | 0.03183 | 73.22% |
| Lone | 0.540216 | 0.182470 | 0.79349 | 0.03138 | 73.22% |

Player improved match loss over Which by 0.000551. The paired interval barely excludes zero before accounting for multiple tests. Against HB3 its difference was −0.000047 (−0.001432 to +0.001292). The small loss gain coincided with worse calibration and two fewer correctly classified games. Neither the simulation draws nor the repeated comparisons provide new independent seasons.

[Season and pooled metrics](joker-study-metrics.csv) · [Paired match differences](joker-study-paired.csv)

## Why the remaining gap matters

The simulator generates its own states. In third-only situations HB3 assigned jokers 348 of 1,142 attempts, Player 443 of 1,180 and the archive 709 of 1,180. Player still produces only 1,271 joker appearances vs 1,664 observed, and a recorded attempt on 34.8% of them vs 42.6% observed. Total starts are overestimated at 6,336 vs 5,659. A good overall attempt count therefore conceals differences by batting role.

Next isolate how frequently each used-slot mask is reached, conditional on outs and batting cursor. Then test the attempt probability separately from conditional success. Include stopping rules and uncertain cursor coverage in that audit. [Annual role counts](joker-study-roles.csv)

## Secondary bankroll check

The reference policy starts at EUR 1,000 with quarter Kelly, a 10% minimum expected return and a 5% cap. Annual columns restart. Combined carries wealth forward.

| Model | Bets | 2025 | 2026 | Combined | Drawdown |
|---|---:|---:|---:|---:|---:|
| HB3 | 110 | 1097.67 | 820.45 | 900.59 | 44.1% |
| When | 107 | 1084.20 | 827.27 | 896.92 | 43.0% |
| Which | 105 | 1085.27 | 837.83 | 909.27 | 41.8% |
| Player | 104 | 1119.46 | 792.69 | 887.38 | 44.9% |
| Lone | 104 | 1120.82 | 795.25 | 891.34 | 44.7% |

No new variant finished above EUR 1,000 under any of the 30 continuous policies. Returns did not determine model selection. [Fixed policy](joker-study-reference_strategy.csv) · [All strategies](joker-study-bankroll.csv)
