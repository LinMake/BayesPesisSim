# Does Reach duplicate the original batter effect?

**Keep the original term.** Full-strength Reach plus the original term gave the lowest pooled match log loss and highest continuous reference balance. Removing the original term lost predictive information, particularly in 2026. No tested improvement over Player reliably excluded zero. Keep Player as the forecast benchmark.

[Methods, controls and reproduction](reach-weight-method.md). Four rolling seasons, 900 fixtures per policy, 10,000 simulations per fixture. The nine policies account for 81 million retained match simulations. Every annual Player, Reach and Runner control reproduced its archive byte for byte. All 78 tests passed.

## Match forecasts

The weight is the percentage of the original regulation batter effect retained. Reach stays at full strength wherever enabled. NoBatter removes both sources of individual batter strength under study. The existing HB3 advancement model and lineup-dependent joker decisions remain active.

|Policy|Original weight|Reach enabled|Log loss|Brier|AUC|Calibration error|Accuracy|
|---|---:|---|---:|---:|---:|---:|---:|
|Player|100%|No|.540188|.182467|.793497|.031827|73.22%|
|NoBatter|0%|No|.542846|.183362|.791961|.029277|73.33%|
|Replace|0%|Yes|.542047|.183143|.792327|.028340|73.00%|
|Keep25|25%|Yes|.540903|.182818|.792810|.030170|73.00%|
|Keep50|50%|Yes|.540472|.182664|.793171|.029820|73.11%|
|Keep75|75%|Yes|.540490|.182687|.793055|.031652|73.33%|
|Reach|100%|Yes|.540068|.182552|.793153|.035188|73.67%|
|Runner|100%|No|.540694|.182580|.793103|.033230|73.56%|
|RunnerReach|100%|Yes|.540083|.182566|.793302|.040285|73.44%|

- Replacement recovered .000799 log loss compared with NoBatter. Against full-strength Reach it lost .001978 (paired 95% interval −.003057 to +.006770). Average absolute home probability changes relative to Player were 2.43 percentage points for Replace and 0.71 for Reach.
- Among the partial weights, 50% narrowly beat 75% on pooled loss. Keep50 beat Reach in 2023 and 2024 but lost in 2025 and 2026. Replace had the lowest loss in 2024 and the worst 2026 loss among the five Reach weights. A single validation year would have been misleading.
- Reach versus Player had a log loss difference of −.000119 (−.001407 to +.001210). Player retained the best Brier score and AUC. RunnerReach versus Runner was −.000612 (−.002017 to +.000768). That improvement came from 2023 and 2026. Calibration error increased from .033230 to .040285.

These tests do not rule out shared information. They show no benefit from downweighting the whole original contribution. A plausible explanation is that the original effect covers more than reaching first. Test scaling just the added Reach adjustment next, with the original term fixed. See [annual metrics](reach-metrics.csv) and [paired results and probability changes](reach-pairs.csv).

## Regulation structure

Across 898 eligible fixtures, recorded runs totalled 11,103. Replace simulated 10,321, Keep25 10,576, Keep50 10,865, Keep75 11,191 and Reach 11,552. Keep75 was closest on total runs but still generated 129,246 appearances versus 122,296 recorded. RunnerReach produced 10,928 runs and 119,665 appearances versus 10,946 and 119,729 for Runner. The two branches use different stopping rules. Compare within each branch. See [all distributions](reach-structure.csv).

## Bankroll

Quarter Kelly, minimum expected edge 10%, maximum 5% of current bankroll per bet. Annual balances restart at €1,000. Continuous starts once in 2025. The final column changes only the cap to 10%.

|Policy|2025 €|2026 €|Continuous €|Bets|Maximum drawdown|Continuous at 10% cap €|
|---|---:|---:|---:|---:|---:|---:|
|Player|1119.46|792.69|887.38|104|44.9%|954.59|
|NoBatter|1042.77|603.95|629.79|142|58.5%|644.61|
|Replace|1052.15|615.18|647.26|140|58.5%|632.51|
|Keep25|1112.53|726.47|808.22|129|53.1%|807.78|
|Keep50|1135.41|800.66|909.07|126|47.1%|920.91|
|Keep75|1220.50|777.80|949.30|119|47.9%|1004.54|
|Reach|1176.99|832.89|980.30|115|45.6%|1046.29|
|Runner|1141.24|848.62|968.48|106|41.5%|1042.40|
|RunnerReach|1024.69|845.53|866.40|112|45.0%|894.48|

No reference strategy preserved the starting bankroll. Only three of the 270 continuous model and strategy combinations finished above €1,000, all with quarter Kelly, a 10% edge threshold and a 10% cap. These retrospective results do not establish a stable betting edge. See [strategy details](reach-reference_strategy.csv) and [all 30 settings](reach-bankroll.csv).
