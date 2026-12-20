# First-base runner ability is the leading challenger

Keep Player as the benchmark. Run1 improved log loss over full Reach in all four folds and had the best pooled log loss, Brier and AUC. The effect remains uncertain. Its paired log-loss difference against Reach was −0.000405 (95% interval −0.001332 to +0.000567), and against Player it was −0.000524 (−0.002181 to +0.001149). Every planned comparison had a date-bootstrap interval spanning zero for both log loss and Brier. No independent confirmation season remains.

| Season | Matches | Player | Reach | Run1 |
|---|---:|---:|---:|---:|
|2023|221|0.507725|0.506806|0.506364|
|2024|231|0.577583|0.578314|0.578095|
|2025|226|0.535435|0.535495|0.534790|
|2026|222|0.538431|0.538041|0.537785|

## Matched rolling comparisons

All 900 fixtures had 10,000 trials per arm. Archived Player and Reach and the tracking-only Reach control matched byte for byte every year. Original batter strength remains at 100%. The last four columns show final euros from €1,000 with quarter Kelly and minimum expected return of 10%. Annual columns reset each January under a 5% cap. The two cap columns carry the balance across both seasons.

| Model | Log loss | Brier | AUC | Correct % | 2025 | 2026 | 5% | 10% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Player|.540188|.182467|.793497|73.22|1119|793|887|955|
|R10|.540566|.182649|.793040|73.00|1089|796|867|951|
|R25|.539879|.182406|.793462|73.11|1162|878|1020|1133|
|R50|.540027|.182490|.793568|73.44|1164|884|1028|1119|
|R75|.539809|.182415|.793520|73.33|1212|869|1053|1138|
|Reach|.540068|.182552|.793153|73.67|1177|833|980|1046|
|Half1|.540016|.182457|.793515|73.33|1183|867|1026|1097|
|Half2|.540477|.182682|.792739|73.22|1165|836|974|1004|
|Half4|.540283|.182609|.793093|73.67|1091|801|874|910|
|Run1|.539664|.182391|.793795|73.44|1085|864|938|985|
|Run2|.539671|.182397|.793782|73.44|1112|861|957|1006|
|Run3|.539678|.182399|.793747|73.44|1112|861|957|1005|
|Arm2|.539740|.182432|.793603|73.56|1115|843|940|985|
|Arm3|.540023|.182529|.793472|73.33|1108|838|928|975|
|BatRun|.539964|.182505|.793494|73.33|1106|837|926|974|
|BatArm|.540049|.182526|.793386|73.33|1139|859|978|1037|
|RunArm|.540016|.182526|.793510|73.44|1105|837|925|973|

## Interpretation by step

1. R75 led the weight screen by log loss. R25 led it by Brier. The ranking changes across years. Half1 barely improved on full Reach and longer half-lives deteriorated. No consistent decay benefit emerged.
2. Run1 is the only convincing direction for further replication. The conservative tracking algorithm retained identity for 78.35%, 9.60% and 0.20% of simulated isolated starts at first, second and third respectively, pooled over matchup arms. Run2 and Run3 barely changed forecasts. In particular Run3 tells us almost nothing about scoring skill. Next estimate possible runner assignments from historical before/after identities conditional on the sampled transition. Validate assignment probabilities on held-out replays before rerunning these comparisons.
3. Pitcher adjustments applied even with unknown runners. Both additions worsened log loss. Existing pitcher and defense information may overlap with these marginal effects. BatRun helped slightly relative to Arm3, BatArm hurt and RunArm barely moved. None recovered the Run1 result. Runner products also suffer from limited coverage.
4. Only 14 of 510 continuous model and strategy combinations finished above €1,000. These combinations share fixtures and are highly correlated. All 17 lost in 2026 under the reference strategy. R75 made €53 over two years with 43.5% peak drawdown. Removing the five most profitable bets while holding remaining stakes fixed gives a €373 loss. Run1 lost €62 with 42.0% drawdown. No durable betting advantage is established.

See [implementation and limitations](ability-method.md), [season metrics](ability-metrics.csv), [paired intervals](ability-pairs.csv), [decay scales](ability-decay.csv), [matchup estimates](ability-effects.csv), [identity counts](ability-coverage.csv), [reference strategy](ability-reference_strategy.csv) and [bankroll grid](ability-bankroll.csv).
