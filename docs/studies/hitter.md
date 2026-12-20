# Hierarchical batter abilities

**Retain Player as the benchmark and prioritize Reach for further testing.** Reaching first was the only ability to improve its own event log loss in all four seasons. Its match log loss was very close to Player and it classified four additional winners correctly. Adding out and wound avoidance improved their direct event scores on average, but worsened pooled match log loss.

[Method and reproduction](hitter-method.md). Rolling 2023–26 Miesten Superpesis evaluation, 900 fixtures, 10,000 simulations per fixture and model. All annual Player files reproduced archived predictions byte for byte. The earlier skill estimates and simulation rules were held fixed. This is a separate branch from the rotation experiments.

## Individual outcomes

|Ability and conditional sample|Starter appearances|Context log loss|Bayesian log loss|Context Brier|Bayesian Brier|Years with lower loss|
|---|---:|---:|---:|---:|---:|---:|
|Observed on first base|117491|.641987|.640861|.225564|.225044|4/4|
|Avoid own out given no reach|53881|.505767|.504859|.165183|.164800|3/4|
|Avoid wound given neither reach nor own out|41446|.431369|.430330|.136422|.136141|2/4|

Each comparison uses the same observed opportunities for the two estimates. Scores are weighted by appearances, and the rows condition on different samples. Context includes outs, base occupancy and lineup position. The posterior mean scale was about .18 log odds for reach and .25 for the other two traits. Of 122,296 recorded regulation appearances, 122,071 passed the label checks. Direct assessment further restricts to the starter in that slot. See [annual event scores](hitter-direct.csv), [prior scales and support](hitter-hyper.csv) and [label audit](hitter-labels.csv).

## Match forecasts

|Cumulative model|Log loss|Brier|AUC|Calibration error|Accuracy|
|---|---:|---:|---:|---:|---:|
|Player|.540188|.182467|.793497|.031827|73.22%|
|Reach|.540068|.182552|.793153|.035188|73.67%|
|AvoidOut|.541701|.183125|.791930|.024217|73.44%|
|AvoidWound|.542279|.183339|.791953|.029585|73.22%|

Reach improved match log loss in 2023 and 2026. Its pooled difference from Player was −.000119 (paired 95% interval −.001407 to +.001210). Brier, AUC and calibration error were slightly worse. Adding AvoidOut to Reach increased loss by .001633 (+.000023 to +.003286). Adding AvoidWound increased it by another .000577 (−.000661 to +.001791). The latter model includes all three changes, so the results do not isolate adding wound avoidance directly to Player. [Annual forecast metrics](hitter-metrics.csv) and [paired comparisons](hitter-pairs.csv).

The [structural check](hitter-structure.csv) covers 898 regulation fixtures. There were 11,103 recorded runs versus 11,567 for Player, 11,552 for Reach, 11,579 for AvoidOut and 11,709 for AvoidWound. All models simulated roughly 129,600 appearances versus 122,296 recorded. Player's full regulation innings remain a known source of excess exposure. The existing ability effects may overlap with the new batter adjustments, and the wound residual contains interrupted turns. Neither explanation was independently tested.

## Bankroll

Quarter Kelly, 10% minimum expected edge and 5% maximum stake. Each annual balance restarts at €1,000. Continuous starts once in 2025.

|Model|2025 €|2026 €|Continuous €|Bets|Maximum drawdown|
|---|---:|---:|---:|---:|---:|
|Player|1119.46|792.69|887.38|104|44.9%|
|Reach|1176.99|832.89|980.30|115|45.6%|
|AvoidOut|1084.16|879.72|953.75|115|42.7%|
|AvoidWound|1078.64|838.44|904.38|117|49.6%|

All four lost money continuously at the reference settings. Eight of 120 continuous combinations finished above €1,000. The largest balance was €1,110.73 for AvoidOut with quarter Kelly, a 20% threshold and 10% cap. Reach finished above €1,000 only with quarter Kelly, a 10% threshold and 10% cap (€1,046.29). The selected maximum is retrospective and does not establish a reliable betting edge. See [reference details](hitter-strategy.csv) and [all balances](hitter-bankroll.csv).

## Next comparison

Use Reach alone and remove its overlap with the existing batter effect before adding another trait. Compare a replacement with an additive adjustment under identical dates, inspect calibration and check whether reach improves on Runner's corrected inning rules. Preserve a new season for confirmation.
