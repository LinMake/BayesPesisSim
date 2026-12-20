# Scoring from a lone third-base runner

**Keep the existing conditional scoring probability.** All seven replacements had higher event loss and lower reference-policy balances than HB3. Only this starting state changed. The newly tested second-to-third variants are excluded from this screen. [Audit and method](advance-audit.md).

There were 1,180 confirmed attempts in 2023–26. Starter identity agreement was 98.64%. Earlier development folds selected outs alone, a population half-life of 3,650 days, then random-effect scales of 0.05 for batter, 0.10 for pitcher and 0.025 for defense. The individual half-life changed from 1,825 to 3,650 days, followed by 95% winter retention.

The Defense stage had the lowest match loss. Its difference from HB3 was −0.000134 (95% interval −0.000769 to +0.000447). The event loss difference was +0.006811 (−0.004069 to +0.017276). Its event ECE improved from 0.03378 to 0.01217 while AUC fell from 0.65595 to 0.60451. Six added bets lost EUR 31.64, three removed picks cost EUR 19.45 and shared bets gained EUR 2.25.

## Where event performance deteriorated

A [post-hoc breakdown](advance-subgroups.csv) shows 709 of 1,180 attempts in slots 10–12. For these joker slots the observed success rate was 41.75%. HB3 predicted 42.17% on average and Defense predicted 44.12%. Loss increased from 0.6587 to 0.6717. Slots 7–9 also worsened, while slots 1–3 and 4–6 improved. The role split is descriptive. It cannot establish why particular batters were selected.

The next experiment should preserve the original matchup forecast and estimate only residual scoring ability. First audit the attempt rate and joker-use distribution by role, out count and situation. The present conditional model sees selected attempts and cannot explain the decision to attempt. [Slot diagnostics](Third-slots.csv).

## Rolling evaluation

| Stage | Event loss | Match loss | Brier | AUC | ECE | Better seasons |
|---|---:|---:|---:|---:|---:|---:|
| HB3 | 0.658408 | 0.540234 | 0.182477 | 0.79362 | 0.02748 | 0 |
| Context | 0.666001 | 0.540170 | 0.182455 | 0.79359 | 0.02793 | 2 |
| Population | 0.665810 | 0.540213 | 0.182477 | 0.79346 | 0.02596 | 2 |
| Batter | 0.665641 | 0.540201 | 0.182473 | 0.79344 | 0.02485 | 2 |
| Pitcher | 0.665334 | 0.540134 | 0.182437 | 0.79352 | 0.02681 | 3 |
| Defense | 0.665219 | 0.540100 | 0.182430 | 0.79352 | 0.02591 | 3 |
| Memory | 0.665220 | 0.540103 | 0.182430 | 0.79355 | 0.02768 | 3 |
| Winter | 0.665216 | 0.540113 | 0.182433 | 0.79350 | 0.02769 | 3 |

Better seasons counts annual match log loss improvements over HB3. All columns after event loss refer to matches.

## Bankroll

Quarter Kelly with 10% minimum expected return and a 5% cap per pick. Each annual account starts at EUR 1,000. Combined carries the balance across both years. The last column counts profitable continuous accounts among 30 policies.

| Stage | Bets | 2025 | 2026 | Combined | Drawdown | Profitable |
|---|---:|---:|---:|---:|---:|---:|
| HB3 | 110 | 1097.67 | 820.45 | 900.59 | 44.1% | 1 |
| Context | 115 | 1113.73 | 802.13 | 893.35 | 45.2% | 0 |
| Population | 116 | 1111.52 | 795.56 | 884.29 | 45.9% | 0 |
| Batter | 116 | 1112.25 | 795.61 | 884.92 | 45.9% | 0 |
| Pitcher | 113 | 1056.21 | 807.29 | 852.67 | 45.1% | 0 |
| Defense | 113 | 1056.93 | 805.87 | 851.75 | 45.1% | 0 |
| Memory | 113 | 1057.55 | 805.32 | 851.66 | 45.1% | 0 |
| Winter | 113 | 1057.42 | 806.35 | 852.65 | 45.1% | 0 |

[Development](Third-development.csv) · [Annual scores](Third-scores.csv) · [Paired intervals](Third-paired.csv) · [All balances](Third-balances.csv) · [Reference policy](Third-policy.csv) · [Bet attribution](Third-bets.csv)
