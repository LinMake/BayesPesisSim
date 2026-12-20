# Multiple outs, wounded runners and the timing of outs

**Keep Player as the forecast benchmark. Investigate how the first out is reached before six batters remain.** The simulator already has too few outs entering that part of the order. The extra adjustment there reduced rotation stops but worsened match log loss.

See [methods and reproduction](removal-method.md). Five policies each used 10,000 draws on 900 fixtures across rolling 2023–26 folds. Annual Pair predictions reproduced the archived files byte for byte. Player is the archived benchmark. Structure uses the same 898 regulation fixtures as before.

## Event checks

Among 122,296 recorded appearances, 2,467 added at least two outs and 64 added three, after capping the cumulative count at three. Only 1,017 appearances contained one event row recording multiple outs. Most multi-out appearances accumulated them across rows. The feed can group multiple actions into a row.

Wound labels identified 19,617 non-batter wounds and 31,409 batter wounds. Four ambiguous records in the evaluation sample were left unassigned. Among 14,669 appearances with a wounded runner, 3,918 also added at least one out. This is why the model preserves joint outcomes. [Annual event audit](removal-replay.csv).

## Where the gap starts

|Batters available|Observed mean outs before play|Pair|Runner|Accum|
|---|---:|---:|---:|---:|
|6|1.317|1.184|1.186|1.185|
|5|1.448|1.308|1.316|1.332|
|4|1.576|1.414|1.430|1.460|
|3|1.688|1.500|1.526|1.561|
|2|1.762|1.553|1.590|1.630|
|1|1.809|1.593|1.636|1.666|

At 11 remaining, Pair averaged 0.134 outs versus 0.123 recorded. By 10 remaining, it averaged 0.379 versus 0.438, and by seven, 1.034 versus 1.159. These are groups of appearances. Skips, two-run resets and early endings change which halves reach each group. The cross-sectional differences alone cannot identify a causal mechanism.

|Two to six remaining|Starting outs|Outs added per appearance|Multiple outs|Wounded runner|Third out|
|---|---:|---:|---:|---:|---:|
|Observed|1.499|.406|2.44%|12.74%|22.31%|
|Pair control|1.348|.408|3.00%|14.03%|20.66%|
|SinglePlay|1.349|.407|2.90%|14.05%|20.57%|
|Multi|1.351|.410|3.16%|14.01%|20.78%|
|Runner|1.360|.421|3.29%|12.35%|21.38%|
|Accum|1.380|.426|3.34%|12.36%|21.67%|

Runner brought the wounded-runner frequency closer to the historical rate. The Multi adjustment increased the existing excess of multiple outs. Its earlier-season, state-specific estimates do not guarantee a pooled improvement when simulated states differ from recorded ones. Accum improved third-out frequency while overshooting outs added. The [remaining-batter table](removal-depth.csv) excludes 427 historical rows with an invalid remaining count. Simulated wounds are conditional expectations.

## Regulation structure

|Policy|Rotation stops|Appearances|Runs|
|---|---:|---:|---:|
|Historical|629 candidates|122296|11103|
|Pair|1107.3|119458|10939|
|SinglePlay|1109.5|119345|10913|
|Multi|1052.2|119349|10897|
|Runner|947.5|119729|10946|
|Accum|865.7|119650|10864|

Multi changes the odds of multiple outs in an appearance. Runner adds a wounded-runner adjustment. Accum adds state-specific mean outs at positions two through six. SinglePlay separately tests multiple outs in one recorded event directly against Pair. Accum closed approximately half of the excess above 629 historical candidates. Those labels and the simulator's explicit exhaustion counter are imperfectly comparable. See [full structural results](removal-structure.csv).

## Forecasts

|Policy|Log loss|Brier|AUC|Calibration error|Accuracy|
|---|---:|---:|---:|---:|---:|
|Player|.540188|.182467|.793497|.031827|73.22%|
|Pair|.540816|.182701|.792734|.029437|73.33%|
|SinglePlay|.540371|.182591|.793282|.031390|73.33%|
|Multi|.540886|.182754|.792582|.028978|73.11%|
|Runner|.540694|.182580|.793103|.033230|73.56%|
|Accum|.541310|.182837|.792721|.029771|73.22%|

SinglePlay improved log loss over Pair in 2023, 2024 and 2026. Its pooled difference was −.000445 (paired 95% interval −.001256 to +.000372). Runner correctly classified three more games than Player but scored worse on probability metrics. Accum versus Player was +.001123 (+.000115 to +.002078). All incremental log-loss intervals include zero. See [annual metrics](removal-metrics.csv) and [paired differences](removal-pairs.csv). The experiments are exploratory and reuse inspected seasons.

## Bankroll

Quarter Kelly, 10% minimum expected edge, 5% cap per bet. Annual balances restart at €1,000. Continuous starts once in 2025.

|Policy|2025 €|2026 €|Continuous €|
|---|---:|---:|---:|
|Player|1119.46|792.69|887.38|
|Pair|1151.78|793.75|914.22|
|SinglePlay|1106.76|791.19|875.66|
|Multi|1165.88|738.72|861.27|
|Runner|1141.24|848.62|968.48|
|Accum|1123.62|768.39|863.38|

Only one of 180 continuous combinations finished above €1,000. Runner with quarter Kelly, a 10% edge threshold and a 10% cap reached €1,042.40. Selecting it after inspecting the grid gives no reliable evidence of profit. See [reference details](removal-reference_strategy.csv) and [all balances](removal-bankroll.csv).

## Next test

Compare the first three regular appearances of each half before any extension. Separate skips, joker insertions and wounded batters from ordinary outs. Measure the probability of still having zero outs by the second and third regular batter. Repeat by opening slot before considering an earlier adjustment.
