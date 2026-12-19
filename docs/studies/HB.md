# Hierarchical advancement results

Miesten Superpesis, 900 matches in 2023–26 and 27,573 confirmed opportunities. Two runs of 1,000 simulations per fixture for seven specifications produced 12.6 million simulated matches. [Method, limitations and commands](HB-method.md). H00 is the original simulator and B4_730_1825_500 is the previous time-weighted Beta estimate.

**Retain H00 for production.** HB3 is the simplest promising advancement model. HB5 achieved the lowest match loss on both seeds but had worse match calibration than H00. Its primary match loss difference of −0.001065 has a date-clustered 95% interval spanning zero. Calibration and betting require further investigation before adoption.

## Each change against its immediate predecessor

Negative differences favor the new component. Intervals below resample dates from the primary run. The two seeds gave identical conditional event forecasts. Original and Beta control match probabilities exactly reproduced the previous primary run.

| Step | Event loss change | 95% interval | Match loss change | Interpretation |
|---|---:|---|---:|---|
| HB1 batter vs Beta | +0.000326 | −0.000479 to +0.001062 | +0.000578 | No clear gain from the estimator change alone. |
| HB2 pitcher | −0.001480 | −0.002118 to −0.000870 | +0.000047 | Largest event gain. Little evidence of a match gain. |
| HB3 defense | −0.000699 | −0.000985 to −0.000405 | −0.000601 | Further improvement even with pitcher included. Pitcher and team associations may overlap. |
| HB4 winter | +0.000013 | −0.000234 to +0.000255 | +0.000554 | Extra winter regression did not improve event loss. |
| HB5 out-specific skills | −0.000037 | −0.000072 to −0.000001 | −0.001656 | Tiny event change. The interval barely excludes zero before accounting for multiple comparisons. |

All primary match contrasts against the preceding stage include zero in their intervals. The HB5 vs HB4 match gain shrank to 0.000046 on the second seed. Since HB5 retains HB4, a follow-up should test these skills directly on HB3 and increase simulation precision before interpreting bet selections.

## Bankroll sensitivity

The reference strategy uses quarter Kelly, a minimum 10% expected return and a 5% per-bet cap. Initial capital is EUR 1,000. Annual columns restart each season. Combined results carry the balance forward. Drawdown is measured on the combined path. Better years counts seasons with lower match log loss than H00 in that run.

The full grid tests 0%, 5%, 10%, 15% and 20% edges, 5% and 10% caps, and quarter, half and full Kelly. Among 30 combined policies per model, none of HB1–HB5 finished above EUR 1,000 on the primary seed. On the second seed HB1 had one profitable policy and HB5 had seven. No hierarchical policy finished profitable under both seeds. The same outcomes and odds were reused, so this measures simulation sensitivity only. Avoid selecting policies on these results.

[All balances by year and seed](HB-balances.csv) · [Four metrics by season](HB-scores.csv) · [Paired loss and Brier differences](HB-paired_steps.csv) · [Added, removed and shared bet contributions in EUR](HB-attribution.csv) · [Development grid](HB-development.csv)

### Primary run

Local snapshot HB_20261219T191453412384Z. Annual balances restart at EUR 1,000. Combined balances carry forward.

| Model | Loss | Brier | AUC | ECE | Better years | Bets | 2025 | 2026 | Combined | Drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H00 | 0.540975 | 0.182809 | 0.79282 | 0.02412 | 0 | 112 | 1156 | 712 | 823 | 53.4% |
| B4_730_1825_500 | 0.540989 | 0.183018 | 0.79207 | 0.02898 | 2 | 122 | 1021 | 734 | 750 | 50.8% |
| HB1 | 0.541567 | 0.182977 | 0.79198 | 0.01914 | 2 | 119 | 1099 | 749 | 823 | 50.6% |
| HB2 | 0.541614 | 0.182711 | 0.79299 | 0.02584 | 2 | 115 | 1050 | 732 | 768 | 52.0% |
| HB3 | 0.541013 | 0.182781 | 0.79285 | 0.02481 | 3 | 120 | 982 | 832 | 817 | 43.5% |
| HB4 | 0.541567 | 0.183141 | 0.79125 | 0.03235 | 1 | 111 | 957 | 785 | 751 | 49.3% |
| HB5 | 0.539910 | 0.182474 | 0.79404 | 0.03603 | 3 | 113 | 1091 | 722 | 788 | 48.8% |

| Model | Loss 2023 | 2024 | 2025 | 2026 | Loss difference | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| H00 | 0.50868 | 0.58176 | 0.53285 | 0.53896 | +0.000000 | Reference |
| B4_730_1825_500 | 0.51028 | 0.57648 | 0.53786 | 0.53782 | +0.000014 | [-0.00307, 0.00314] |
| HB1 | 0.51255 | 0.57974 | 0.53426 | 0.53818 | +0.000592 | [-0.00240, 0.00353] |
| HB2 | 0.50864 | 0.58149 | 0.53548 | 0.53920 | +0.000639 | [-0.00221, 0.00376] |
| HB3 | 0.50647 | 0.58140 | 0.53812 | 0.53631 | +0.000038 | [-0.00290, 0.00321] |
| HB4 | 0.51195 | 0.57566 | 0.53787 | 0.53933 | +0.000592 | [-0.00248, 0.00372] |
| HB5 | 0.50536 | 0.57892 | 0.53667 | 0.53701 | -0.001065 | [-0.00404, 0.00181] |

| Model | Event loss | Brier | AUC | ECE |
|---|---:|---:|---:|---:|
| H00 | 0.663523 | 0.235489 | 0.61803 | 0.01533 |
| B4_730_1825_500 | 0.664162 | 0.235779 | 0.61604 | 0.01228 |
| HB1 | 0.664488 | 0.235925 | 0.61502 | 0.01618 |
| HB2 | 0.663008 | 0.235243 | 0.61871 | 0.01307 |
| HB3 | 0.662309 | 0.234923 | 0.62040 | 0.01084 |
| HB4 | 0.662323 | 0.234929 | 0.61995 | 0.00924 |
| HB5 | 0.662286 | 0.234910 | 0.62006 | 0.00940 |

#### Slot and event diagnostics

Diagnostics for HB_20261219T191453412384Z. Date-clustered paired differences against H00. 27573 confirmed events, starter ID agreement 96.130%.

| Model | Expected successes per slot | Bias | MAE | Event loss delta | Paired interval |
|---|---:|---:|---:|---:|---:|
| H00 | 0.75574 | 0.03070 | 0.63897 | +0.000000 | Reference |
| B4_730_1825_500 | 0.76128 | 0.03623 | 0.63605 | +0.000640 | [-0.00028, 0.00163] |
| HB1 | 0.75639 | 0.03135 | 0.63433 | +0.000965 | [-0.00022, 0.00208] |
| HB2 | 0.75173 | 0.02669 | 0.63285 | -0.000515 | [-0.00168, 0.00055] |
| HB3 | 0.74975 | 0.02470 | 0.63210 | -0.001213 | [-0.00237, -0.00018] |
| HB4 | 0.75051 | 0.02546 | 0.63274 | -0.001200 | [-0.00227, -0.00022] |
| HB5 | 0.75070 | 0.02565 | 0.63272 | -0.001237 | [-0.00232, -0.00024] |

### Second seed

Local snapshot HBrep_20261219T191518330672Z. Annual balances restart at EUR 1,000. Combined balances carry forward.

| Model | Loss | Brier | AUC | ECE | Better years | Bets | 2025 | 2026 | Combined | Drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H00 | 0.541638 | 0.182960 | 0.79175 | 0.02595 | 0 | 109 | 1078 | 823 | 887 | 46.2% |
| B4_730_1825_500 | 0.542588 | 0.183485 | 0.79112 | 0.02327 | 1 | 120 | 958 | 693 | 664 | 55.2% |
| HB1 | 0.541739 | 0.183045 | 0.79212 | 0.02259 | 2 | 121 | 1141 | 708 | 808 | 49.6% |
| HB2 | 0.543596 | 0.183660 | 0.79053 | 0.02029 | 1 | 116 | 913 | 699 | 638 | 55.1% |
| HB3 | 0.540375 | 0.182481 | 0.79315 | 0.02807 | 3 | 117 | 1122 | 720 | 808 | 46.3% |
| HB4 | 0.539426 | 0.182094 | 0.79417 | 0.02152 | 3 | 116 | 1065 | 742 | 790 | 44.2% |
| HB5 | 0.539380 | 0.182135 | 0.79381 | 0.03729 | 3 | 112 | 1209 | 844 | 1021 | 42.5% |

| Model | Loss 2023 | 2024 | 2025 | 2026 | Loss difference | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| H00 | 0.50887 | 0.58195 | 0.53620 | 0.53785 | +0.000000 | Reference |
| B4_730_1825_500 | 0.51069 | 0.57775 | 0.53819 | 0.54223 | +0.000950 | [-0.00233, 0.00403] |
| HB1 | 0.50910 | 0.57966 | 0.53515 | 0.54148 | +0.000100 | [-0.00260, 0.00286] |
| HB2 | 0.51015 | 0.58051 | 0.53852 | 0.54365 | +0.001958 | [-0.00107, 0.00518] |
| HB3 | 0.50595 | 0.57943 | 0.53528 | 0.53919 | -0.001263 | [-0.00438, 0.00213] |
| HB4 | 0.50640 | 0.57334 | 0.53574 | 0.54077 | -0.002213 | [-0.00543, 0.00098] |
| HB5 | 0.50662 | 0.57735 | 0.53259 | 0.53941 | -0.002258 | [-0.00541, 0.00089] |

| Model | Event loss | Brier | AUC | ECE |
|---|---:|---:|---:|---:|
| H00 | 0.663523 | 0.235489 | 0.61803 | 0.01533 |
| B4_730_1825_500 | 0.664162 | 0.235779 | 0.61604 | 0.01228 |
| HB1 | 0.664488 | 0.235925 | 0.61502 | 0.01618 |
| HB2 | 0.663008 | 0.235243 | 0.61871 | 0.01307 |
| HB3 | 0.662309 | 0.234923 | 0.62040 | 0.01084 |
| HB4 | 0.662323 | 0.234929 | 0.61995 | 0.00924 |
| HB5 | 0.662286 | 0.234910 | 0.62006 | 0.00940 |
