# First three regular batters

**Keep Player as the forecast benchmark. FirstOut is the strongest new candidate by log loss.** It improved estimates of when the first out occurs for all three regular positions, especially the second and third. It also reduced scoring too far. Neither additional change improved pooled log loss over FirstOut.

See [methods and reproduction](early-method.md). Four annual folds cover 900 matches, 10,000 draws per fixture per active policy. Runner reproduced the previous annual outputs byte for byte. Player is archived. Counts below cover 898 regulation fixtures.

## First out

|First-out probability when starting with no outs|Recorded|Runner|FirstOut|Batter|Skip|
|---|---:|---:|---:|---:|---:|
|First regular|8.46%|9.88%|9.73%|9.60%|9.60%|
|Second regular|28.85%|26.13%|28.30%|28.17%|28.16%|
|Third regular|33.85%|30.78%|32.53%|32.54%|32.59%|

The first three regular appearances started with no outs 98.81%, 87.62% and 59.06% of the time historically. FirstOut gave 98.48%, 85.71% and 57.77%. The third regular already started with zero outs 59.36% of the time under Runner. Improving the conditional probability of producing an out can worsen the distribution of states reaching the next batter. Inspect joker insertions and multi-out transitions before increasing out probabilities further.

## Wounded batters and skips

- Recorded wound rates were 29.24%, 24.96% and 27.27%. Batter moved the third closer, from 26.02% to 26.47%, but moved the first away, from 29.43% to 30.58%. These are expected labels given simulated destinations.
- With empty bases and a known cursor, the second regular skipped one or more positions 19.54% of the time historically. The Skip intervention moved from 21.99% to 24.13%. For the third, it improved from 36.38% to 40.97% against 42.16%. These inferred gaps are not confirmed tactical choices. First regulars in later innings are excluded from this skip comparison.

[Annual regular-batter counts](early-regular.csv) and [replay checks](early-replay.csv) give the denominators.

## Regulation structure

|Policy|Rotation stops|Appearances|Runs|Mean starting outs with 2–6 left|
|---|---:|---:|---:|---:|
|Recorded|629 candidates|122296|11103|1.499|
|Runner|947.5|119729|10946|1.360|
|FirstOut|929.2|119341|10751|1.373|
|Batter|934.1|119470|10738|1.370|
|Skip|944.9|119254|10727|1.366|

FirstOut reduced rotation stops by about 18 while losing about 195 simulated runs. The mid-rotation gap persists. Historical rotation labels are approximate. See [structural distributions](early-structure.csv) and [remaining-batter counts](early-depth.csv).

## Forecasts

|Policy|Log loss|Brier|AUC|Calibration error|Accuracy|
|---|---:|---:|---:|---:|---:|
|Player|.540188|.182467|.793497|.031827|73.22%|
|Runner|.540694|.182580|.793103|.033230|73.56%|
|FirstOut|.540237|.182462|.793540|.033028|73.33%|
|Batter|.540565|.182523|.793163|.028235|73.11%|
|Skip|.540587|.182516|.793558|.022683|73.22%|

FirstOut beat Runner on log loss in 2023, 2024 and 2026. Its pooled difference was −.000458 (paired 95% interval −.001301 to +.000334). Against Player the difference was +.000049 (−.001046 to +.001085). Skip had the lowest calibration error. No incremental log-loss difference clearly excluded zero. See [annual metrics](early-metrics.csv) and [paired differences](early-pairs.csv).

## Bankroll

Quarter Kelly, 10% minimum expected edge, 5% maximum stake. Each annual balance starts at €1,000. Continuous starts once in 2025.

|Policy|2025 €|2026 €|Continuous €|
|---|---:|---:|---:|
|Player|1119.46|792.69|887.38|
|Runner|1141.24|848.62|968.48|
|FirstOut|1132.44|776.53|879.37|
|Batter|1214.41|779.38|946.48|
|Skip|1172.37|776.91|910.83|

Only two of 150 continuous combinations exceeded €1,000. Both used quarter Kelly, a 10% edge threshold and a 10% cap. Runner finished at €1,042.40 and Batter at €1,023.21. This retrospective grid gives insufficient evidence of a stable edge. See [reference details](early-reference_strategy.csv) and [all balances](early-bankroll.csv).

## Next comparison

Condition on actual early base configurations and separate outs on a regular batter from outs on an intervening joker or runner. Measure first-out timing together with runners retained and runs scored. A held-out future season would help distinguish real improvements from repeated selection on the four historical folds.
