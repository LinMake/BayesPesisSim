# Elementary simulation intervention

**Keep H00.** On 27,573 confirmed opportunities the original conditional diagnostic scored .663523. The elementary league average scored .684113. Adding outs improved it to .674972, then the batting role to .666668. These help explain advancement but do not recover the whole matchup effect. All five replacements had higher event loss than H00 across the pooled test set. Even E03, the best replacement on this measure, had a paired event-loss difference of +.00315 [+.00247, +.00387].

The pre-2023 event folds selected E04. The forecast used 2021+ observations for the first simulation. E04 had a combined €771 versus €823 in the fixed comparison and its 2026 drawdown risk warrants caution. The match-loss interval spans zero. Its improved event calibration did not offset worse discrimination. Keep E04 as the elementary population reference for the next time-weight comparisons. Do not select E03 on the basis of exposed test outcomes.

The pregame slot agreed with the observed batter on 96.13% of confirmed opportunities. Compare slot exposure and credited successes across 21,600 game-side-slots, not inferred player identities after substitutions. There were .72505 observed successes per slot. The original model overestimated them by .03070, consistent with several possible explanations including uncensored last turns. No causal mechanism was established.

See [the event definition](advancement-design.md). The first table shows match metrics and the locked betting policy. The annual loss table shows differences against H00. The smaller probability table is for recorded advancement attempts. The original event benchmark uses a mean-effect diagnostic extracted retrospectively from the original kernel and not an independent fitted specialist. E02 has no contrast with one starting base mask. Development losses use historical folds beginning in 2013 where available.

### E - elementary event models

Local snapshot E_20261218T212054641780Z. Annual balances restart at EUR 1,000. Combined balances carry forward.

| Model | Loss | Brier | AUC | ECE | Better years | Bets | 2025 | 2026 | Combined | Drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H00 | 0.540975 | 0.182809 | 0.79282 | 0.02412 | 0 | 112 | 1156 | 712 | 823 | 53.4% |
| E00 | 0.544694 | 0.184074 | 0.78936 | 0.02952 | 1 | 117 | 1035 | 724 | 750 | 50.6% |
| E01 | 0.541544 | 0.182581 | 0.79263 | 0.03568 | 1 | 116 | 1271 | 727 | 924 | 50.0% |
| E03 | 0.541536 | 0.182885 | 0.79206 | 0.02657 | 1 | 113 | 1211 | 660 | 800 | 53.5% |
| E04 | 0.541625 | 0.183057 | 0.79172 | 0.02391 | 1 | 114 | 1120 | 688 | 771 | 49.8% |
| E05 | 0.542857 | 0.183331 | 0.79098 | 0.01410 | 1 | 121 | 1085 | 751 | 815 | 53.2% |

| Model | Loss 2023 | 2024 | 2025 | 2026 | Loss difference | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| H00 | 0.50868 | 0.58176 | 0.53285 | 0.53896 | +0.000000 | Reference |
| E00 | 0.51447 | 0.58063 | 0.53797 | 0.54423 | +0.003719 | [0.00068, 0.00666] |
| E01 | 0.50948 | 0.58152 | 0.53319 | 0.54036 | +0.000569 | [-0.00230, 0.00353] |
| E03 | 0.50926 | 0.57796 | 0.53776 | 0.53961 | +0.000561 | [-0.00252, 0.00358] |
| E04 | 0.50869 | 0.57933 | 0.53510 | 0.54182 | +0.000650 | [-0.00239, 0.00369] |
| E05 | 0.51059 | 0.57976 | 0.53371 | 0.54589 | +0.001882 | [-0.00110, 0.00503] |

| Model | Event loss | Brier | AUC | ECE |
|---|---:|---:|---:|---:|
| H00 | 0.663523 | 0.235489 | 0.61803 | 0.01533 |
| E00 | 0.684113 | 0.245494 | 0.50746 | 0.01256 |
| E01 | 0.674972 | 0.241005 | 0.57405 | 0.01200 |
| E03 | 0.666668 | 0.236967 | 0.60463 | 0.01262 |
| E04 | 0.666899 | 0.237077 | 0.60452 | 0.01259 |
| E05 | 0.667166 | 0.237195 | 0.60517 | 0.00721 |

#### Slot and event diagnostics

Diagnostics for E_20261218T212054641780Z. Date-clustered paired differences against H00. 27573 confirmed events, starter ID agreement 96.130%.

| Model | Expected successes per slot | Bias | MAE | Event loss delta | Paired interval |
|---|---:|---:|---:|---:|---:|
| H00 | 0.75574 | 0.03070 | 0.63897 | +0.000000 | Reference |
| E00 | 0.78164 | 0.05659 | 0.66010 | +0.020590 | [0.01859, 0.02272] |
| E01 | 0.76527 | 0.04022 | 0.64447 | +0.011449 | [0.00987, 0.01319] |
| E03 | 0.76068 | 0.03563 | 0.63956 | +0.003146 | [0.00247, 0.00387] |
| E04 | 0.76102 | 0.03597 | 0.63981 | +0.003377 | [0.00264, 0.00415] |
| E05 | 0.74626 | 0.02121 | 0.63876 | +0.003643 | [0.00269, 0.00467] |

#### Development E

Selected E04 using paired annual log losses, preferring the first candidate
within one paired standard error of the best. 59505 opportunities.
Forecast years: [2013, 2014, 2016, 2017, 2018, 2019, 2020, 2021, 2022]. No observations from 2023 onwards.
Development predicts conditional outcomes for the observed batter. Match evaluation
uses announced slots.

```
model     mean       sd    worst    delta  paired_se
  E00 0.683178 0.003085 0.687300 0.027578   0.003332
  E01 0.678315 0.004927 0.683309 0.022714   0.003772
  E03 0.655890 0.008165 0.668159 0.000290   0.000123
  E04 0.655600 0.008304 0.668253 0.000000   0.000000
  E05 0.655797 0.008439 0.668556 0.000197   0.000091
```
