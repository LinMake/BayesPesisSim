# Scoring joker decisions and match accuracy

**Keep the existing match benchmark.** The final policy predicts tactical choices better, yet match log loss improved in only two of four seasons. The [structural audit](structure.md) motivated these experiments. We held inning rules, advancement, scoring attempts and conditional success models fixed.

## One change per row

Start with Player, the existing HB3 variant using player-specific joker preferences and remaining slots. Fit successive logistic offsets with a zero-centred Gaussian prior (SD 0.5) on earlier seasons' recorded decisions and preseason predictions, starting in 2022. Player histories begin in 2021. Refit before each test year. The leader is the unique joker with most prior tagged lone-third attempts among the lineup's jokers. Ties and empty histories give no leader.

|Policy|Change from preceding row|Joint decision loss|Conditional slot loss|
|---|---|---:|---:|
|Player|Control|.58149|.73513|
|Third|Adjust any joker call with third occupied|.57808|.73513|
|Outs|Split that correction by outs|.57795|.73513|
|Save|Adjust use of the leader before third is occupied|.57705|.72283|
|Leader|Adjust leader choice given a call with third occupied|.57675|.72141|
|Slot10|Adjust slot 10 choice there|.57626|.71918|
|LoneCall|Separate call correction with only third occupied|.57554|.71918|
|LonePick|Separate leader choice in that situation|.57437|.71379|

Joint loss scores regular versus the available joker slots on 104,245 eligible recorded appearances. Conditional loss covers 22,724 joker choices with alternatives. Follow the [eligibility rules](joker-method.md). The last two tests are exploratory follow-ups to an overcorrection in 5,123 lone-third situations. Slot10 predicted 40.6% calls against 32.5% observed. LoneCall reduced that to 35.5%. LonePick reduced conditional slot loss there from 1.046 to 0.923. Incremental joint-loss intervals include zero for Outs and Leader. See [direct scores](scorer-direct.csv), [paired changes](scorer-changes.csv) and [fitted offsets](scorer-parameters.csv).

In complete simulations the leader was free at the first opportunity with third occupied 85.1% of the time under Player, 90.8% after Save and 90.8% under LonePick, versus 93.1% recorded. When available, recorded usage was 26.3% versus 22.4% for Player and 27.7% for LonePick. Joker lone-third attempts still fall short at 521 versus 709 recorded, up from 443. [These counts](scorer-roles.csv) include extra innings, unlike the regulation audit.

## Rolling forecasts and bankroll

10,000 simulated matches per fixture per policy across 900 games. The follow-up repeated Player. Annual Player outputs matched the archived control byte for byte and conditional scoring predictions stayed fixed. Annual bankrolls restart at €1,000. Continuous play starts once in 2025. All use quarter Kelly, minimum expected return above stake of 10% and a 5% cap per bet.

|Policy|Log loss|Brier|AUC|ECE|Accuracy|2025 €|2026 €|Continuous €|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Player|.540188|.182467|.793497|.031827|73.22%|1119|793|887|
|Third|.540571|.182598|.793242|.026424|73.33%|1107|793|878|
|Outs|.541088|.182757|.792820|.026690|73.22%|1126|821|925|
|Save|.540943|.182674|.792928|.030144|73.22%|1071|848|908|
|Leader|.540702|.182594|.793148|.030600|73.00%|1036|836|866|
|Slot10|.540739|.182628|.793060|.034621|73.22%|1090|834|909|
|LoneCall|.540501|.182522|.793186|.035302|73.00%|1104|850|938|
|LonePick|.540533|.182520|.793163|.032216|73.11%|1133|839|950|

LonePick minus Player log loss by year was −.00051, +.00117, −.00063 and +.00134. Pooled difference +.00035 (paired 95% interval −.00051 to +.00123). Against HB3 the difference was +.00030 (−.00123 to +.00176). Repeated use of these seasons for diagnostics, Monte Carlo noise and multiple comparisons limit inference. See [annual metrics](scorer-metrics.csv) and [paired results](scorer-pairs.csv).

LonePick placed 103 bets, lost €49.57 and had a 42.3% maximum drawdown. Player placed 104, lost €112.62 and drew down 44.9%. Only three of 240 continuous policy and strategy combinations finished above €1,000. The highest balance was €1,028.06. Selecting it retrospectively would overstate the evidence. See [reference details](scorer-policy.csv) and [all 30 strategies](scorer-balances.csv). Prioritize legal stopping rules before further tactical tuning.
