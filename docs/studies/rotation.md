# Why batting rotations end too frequently

**Two effects are visible.** The Playoff control reaches one remaining batter too often. At that point it also generates far too few third outs. Five isolated tests narrowed the structural gap without establishing better match forecasts. Retain Player as the forecast benchmark.

## What replay can establish

The [replay checks](rotation-replay.csv) cover 122,296 recorded appearances in 13,704 regulation halves. The reconstructed allowance ran out and play continued only twice. However, the counter matched just 372 of the 629 candidate endings, 427 rows had an invalid remaining count, and 381 inferred skips occurred with occupied bases. Therefore the two continuations alone cannot validate the clock. In 1,264 recorded halves a third out coincided with exhaustion and took precedence over it.

Among 9,120 later halves opening with a regular and an identifiable prior regular, only 3,973 started with the next numbered slot and 873 reopened with the same slot. A resumed appearance can resemble a long skip. Treat the two opening experiments as sensitivity checks.

## Where the gap opens

|One batter left|Appearances|Any out|Third out|Any score|
|---|---:|---:|---:|---:|
|Recorded|1866|77.0%|69.6%|20.7%|
|Playoff|3132|39.3%|28.0%|9.0%|
|Last|3126|68.3%|48.4%|6.5%|
|Depth|2944|68.0%|48.4%|6.4%|
|Scoring|2956|68.5%|48.6%|12.3%|
|Opening|2756|68.3%|48.9%|12.2%|
|Anchor|2604|68.0%|48.4%|12.0%|

Matching the recorded last-batter situations to the pooled out frequency for their state and slot gives only 44.9%. This descriptive comparison motivates modelling remaining opportunities. The difference could reflect tactics, selection into particular states and incomplete reconstruction. The [full breakdown](rotation-depth.csv) shows the control is close at three available batters (5,601 versus 5,546 appearances). Third outs already occur too rarely there (21.6% versus 31.6%) and at two left (25.0% versus 39.5%). More halves survive to the last batter.

## Structural results

|Change|Rotation stops|Appearances|Runs|
|---|---:|---:|---:|
|Historical candidates|629|122296|11103|
|Playoff control|2142.6|115397|10117|
|Last adds last-batter out risk|1556.9|115195|9980|
|Depth extends risk to earlier batters|1468.1|116459|10494|
|Scoring adds scoring pressure|1423.7|116413|10245|
|Opening suppresses initial skips|1319.7|118640|10282|
|Anchor counts from the selected opener|1261.5|117731|10395|

Last accounted for the largest reduction, roughly 586 stops. Opening and Anchor each branch from Scoring. Anchor removes about 58% of the original excess, but still generates double the historical candidate count. Opening is closest on appearances and Depth on runs. Simulated stops count explicit exhaustion after nonterminal draws. Historical candidates are imperfect proxies. See [annual regulation totals and distributions](rotation-structure.csv) and [methods, fitted model and reproduction](rotation-method.md).

## Rolling 2023–26 predictions

|Model|Log loss|Brier|AUC|Calibration error|Accuracy|
|---|---:|---:|---:|---:|---:|
|Player archive|.540188|.182467|.793497|.031827|73.22%|
|Playoff|.540019|.182430|.793477|.023881|73.22%|
|Last|.540610|.182620|.793009|.028110|73.22%|
|Depth|.540234|.182378|.793692|.030712|73.44%|
|Scoring|.540317|.182408|.793497|.025529|73.22%|
|Opening|.540688|.182644|.792885|.032701|73.33%|
|Anchor|.540608|.182540|.793133|.028908|73.22%|

Depth has the best Brier, AUC and classification accuracy. It correctly classified two additional games out of 900. Its log loss difference versus Player was +.000046 (paired 95% interval −.001024 to +.001125). It improved 2023 and 2025 and worsened 2024 and 2026. Anchor had worse log loss than Playoff in all four years. See [annual metrics](rotation-metrics.csv), [paired comparisons](rotation-pairs.csv) and [earlier-season parameters](rotation-offsets.csv).

## Bankroll

Quarter Kelly, minimum expected edge 10%, cap 5% of current bankroll. Each annual balance starts at €1,000. Continuous starts once in 2025.

|Policy|2025 €|2026 €|Continuous €|
|---|---:|---:|---:|
|Player|1119.46|792.69|887.38|
|Playoff|1118.24|691.17|772.90|
|Last|1089.70|793.62|864.81|
|Depth|1145.29|774.66|887.21|
|Scoring|1071.05|737.90|790.32|
|Opening|1176.98|754.48|888.01|
|Anchor|1107.44|760.61|842.32|

None of the 30 strategies per model finished above €1,000 continuously. The highest balance across the grid was €971.47. See [all balances](rotation-bankroll.csv) and [reference strategy details](rotation-reference_strategy.csv).

## Next test

Audit interrupted hitters and recorded third-out mechanisms using raw events. Separate arriving at the last three batters with too few outs from failing to convert two outs into a third. Test third-out probability conditional on current outs, occupied bases and remaining batters. Preserve scoring on the same play and verify the number of completed two-run extensions before adding more player effects.
