# Second to third with first-base HB3 fixed

**Retain HB3.** A simpler contextual replacement slightly improved simulated match log loss in both sets of draws. It worsened actual event predictions, match calibration and the bankroll. The sample contains 1,916 confirmed attempts across the four rolling seasons. Starting batter and recorded batter agree on 97.18%. [Audit and method](advance-audit.md).

The selected context uses outs and lineup role. Equal population weights won the development rule, so Context and Population are identical. We then added a batter standard deviation of 0.35, a pitcher effect of 0.025 and team defense of 0.025. Memory changed the individual half-life from 1,825 to 3,650 days. Winter retained 95% at each season boundary. The last two stages add little evidence of a benefit.

Defense gave the lowest event loss. Its difference against HB3 was −0.000374 with a date-clustered 95% interval of −0.005101 to +0.003969. Its event Brier score was slightly worse (0.20075 vs 0.20040). Six added bets contributed EUR 23.50, three removed bets cost EUR 19.45 and shared stakes added EUR 0.06. The resulting EUR 4.11 gain is too small to justify adoption.

## Fresh simulation check

The Context match loss difference of −0.000288 had an interval of −0.000594 to −0.000001. This was the most favorable result among multiple related tests. We therefore reran only this contrast with a fresh seed range starting at 200 million. Context improved three seasons in the repeat and lost ground in 2023. The aggregate difference was −0.000176 (−0.000462 to +0.000074). Reference-policy balances were EUR 930.72 for Context vs EUR 956.82 for HB3. Repeating the simulation addresses numerical uncertainty only. The same outcomes and prices remain in use.

[Repeat metrics](Second-repeat-metrics.csv) · [Repeat intervals](Second-repeat-paired.csv) · [Repeat balances](Second-repeat-bankroll.csv) · [Slot diagnostics](Second-slots.csv)

## Rolling evaluation

| Stage | Event loss | Match loss | Brier | AUC | ECE | Better seasons |
|---|---:|---:|---:|---:|---:|---:|
| HB3 | 0.590896 | 0.540234 | 0.182477 | 0.79362 | 0.02748 | 0 |
| Context | 0.591788 | 0.539946 | 0.182363 | 0.79386 | 0.02846 | 4 |
| Population | 0.591788 | 0.539946 | 0.182363 | 0.79386 | 0.02846 | 4 |
| Batter | 0.590583 | 0.540156 | 0.182452 | 0.79367 | 0.02937 | 3 |
| Pitcher | 0.590577 | 0.540138 | 0.182444 | 0.79368 | 0.02959 | 3 |
| Defense | 0.590522 | 0.540129 | 0.182439 | 0.79368 | 0.02937 | 3 |
| Memory | 0.590828 | 0.540157 | 0.182444 | 0.79376 | 0.02914 | 3 |
| Winter | 0.590580 | 0.540138 | 0.182441 | 0.79368 | 0.02960 | 3 |

Better seasons counts annual match log loss improvements over HB3. All columns after event loss refer to matches.

## Bankroll

Quarter Kelly with 10% minimum expected return and a 5% cap per pick. Each annual account starts at EUR 1,000. Combined carries the balance across both years. The last column counts profitable continuous accounts among 30 policies.

| Stage | Bets | 2025 | 2026 | Combined | Drawdown | Profitable |
|---|---:|---:|---:|---:|---:|---:|
| HB3 | 110 | 1097.67 | 820.45 | 900.59 | 44.1% | 1 |
| Context | 110 | 1072.78 | 809.84 | 868.78 | 44.9% | 0 |
| Population | 110 | 1072.78 | 809.84 | 868.78 | 44.9% | 0 |
| Batter | 114 | 1126.59 | 777.05 | 875.41 | 47.2% | 0 |
| Pitcher | 114 | 1127.25 | 777.69 | 876.65 | 47.1% | 0 |
| Defense | 113 | 1126.74 | 802.93 | 904.70 | 45.4% | 1 |
| Memory | 114 | 1127.14 | 777.57 | 876.43 | 47.2% | 0 |
| Winter | 113 | 1126.29 | 803.39 | 904.85 | 45.4% | 1 |

[Development](Second-development.csv) · [Annual scores](Second-scores.csv) · [Paired intervals](Second-paired.csv) · [All balances](Second-balances.csv) · [Reference policy](Second-policy.csv) · [Bet attribution](Second-bets.csv)
