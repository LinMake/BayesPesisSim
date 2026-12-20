# How third outs, interrupted turns and extensions affect rotation endings

**Keep Player as the forecast benchmark.** The third-out adjustment accounts for about 91% of the reduction in simulated rotation stops across these three tests. It improves match structure substantially but does not establish a better winner forecast.

See [methods and reproduction](turn-method.md). Four annual rolling folds cover 900 matches, 10,000 draws each per active policy. Player is archived. All four Depth control files matched the previous study byte for byte. An initial run failed to activate the return switch. It was discarded and all four policies were rerun. Simulation and report checks now reject inactive return variants.

## Third outs

|One batter left|Recorded|Depth|ThirdOut|Return|Pair|
|---|---:|---:|---:|---:|---:|
|Appearances|1866|2944|2755|2721|2705|
|Already two outs|82.8%|65.4%|65.3%|65.4%|65.3%|
|Third out given two outs|77.3%|69.6%|76.7%|76.6%|76.1%|
|Third out across all such appearances|69.6%|48.4%|56.8%|56.9%|56.4%|

The conditional third-out probability is close. The distribution of situations reaching the last batter still differs. Recorded games reach that point far less often and usually have two outs already. Concentrate next on how outs accumulate with two to six batters remaining, particularly multi-out plays, non-out removals and inferred skips. [Remaining-batter counts](turn-depth.csv) exclude ambiguous remaining positions.

## Interrupted turns and extensions

The same regular returned in 1,039 of 4,773 eligible cases. When the third out occurred on hit one or two and the actor list excluded the batter, 786 of 2,048 returned (38.4%). In the rest, 253 of 2,725 returned (9.3%). These event markers are informative but incomplete. Return assigned 1,365 pending slots. These include later halves that may never be played and cannot be equated directly to observed returns.

The [event checks](turn-replay.csv) reconcile 11,103 runs, 40,091 outs and 3,456 pair crossings across 122,296 recorded appearances. No discrepancy was found between event and appearance counts. Jokers accounted for 1,870 crossings. There were 3,244 distinct appearances crossing a boundary, including 214 that also made the third out. We kept the reset rule and adjusted the probability of crossing. This added about ten crossing appearances over Return.

|Regulation totals|Rotation stops|Appearances|Runs|Pair-crossing appearances|
|---|---:|---:|---:|---:|
|Recorded|629 candidates|122296|11103|3244|
|Depth control|1468|116459|10494|3023|
|ThirdOut|1140|119144|10905|3153|
|Return|1125|119378|10937|3165|
|Pair|1107|119458|10939|3174|

The excess above 629 candidate endings fell by about 43%. The candidate labels are imperfect. See [all distributions](turn-structure.csv) and [fitted adjustments](turn-params.csv).

## Match forecasts

|Model|Log loss|Brier|AUC|Calibration error|Accuracy|
|---|---:|---:|---:|---:|---:|
|Player|.540188|.182467|.793497|.031827|73.22%|
|Depth|.540234|.182378|.793692|.030712|73.44%|
|ThirdOut|.540586|.182535|.793348|.029001|73.22%|
|Return|.540685|.182592|.792911|.035233|73.11%|
|Pair|.540816|.182701|.792734|.029437|73.33%|

Pair improved log loss over Depth in 2024 and 2025 but worsened it in 2023 and 2026. The pooled difference was +.000583 (paired 95% interval −.000223 to +.001425). Every incremental interval includes zero. See [annual metrics](turn-metrics.csv) and [paired differences](turn-pairs.csv).

## Bankroll

Quarter Kelly, 10% minimum expected edge, 5% cap per bet. Annual balances restart at €1,000. Continuous starts once in 2025.

|Model|2025 €|2026 €|Continuous €|
|---|---:|---:|---:|
|Player|1119.46|792.69|887.38|
|Depth|1145.29|774.66|887.21|
|ThirdOut|1074.47|785.31|843.78|
|Return|1124.26|840.08|944.47|
|Pair|1151.78|793.75|914.22|

Only one of 150 continuous model and strategy combinations finished above €1,000, at €1,001.69. That is insufficient evidence of an edge. See [reference strategy details](turn-reference_strategy.csv) and [all balances](turn-bankroll.csv).
