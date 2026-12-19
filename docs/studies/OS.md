# Out-specific batting skills directly on HB3

**Keep HB3 for advancement research.** Adding batter deviations for zero, one and two outs produced a small event improvement, with no reliable match or bankroll advantage. The original H00 remains the production reference.

## Isolated change

Keep HB3's batter, pitcher and defensive team prior standard deviations at 0.20, 0.10 and 0.05. Winter retention is 1.0, so elapsed-time decay continues without any additional offseason penalty. From the same pre-2023 development folds, the lowest mean loss was at 0.10. The one paired standard error rule selected 0.05 for the out-specific deviation. The [development table](OS-development.csv) covers all three settings. HB3 is the zero-deviation control. Only the single confirmed first-to-second opportunity described in [the method](HB-method.md) changes.

The mean absolute event forecast change was 0.150 percentage points across 27,573 events. Event loss improved by 0.000045 with a date-clustered difference interval of −0.000090 to +0.000003. It improved in 2023, 2024 and 2026 and worsened in 2025. These are exploratory comparisons on previously examined seasons.

## Pooled experiment

Repeat the [precision design](MC.md). Both H00 and HB3 reproduced the earlier pooled fixture probabilities. Better years compares match log loss to HB3. For HB3out the two 5,000-trial seeds shared 102 of 116 distinct picks and ended at EUR 951 and 897 under quarter Kelly with a 10% minimum expected return and a 5% cap.

After pooling, HB3out lost EUR 39.57 relative to HB3. Six dropped picks had earned EUR 86.14, three added picks earned EUR 54.00 and 104 shared picks contributed EUR 7.43 less including compounding. None of the 30 pooled HB3out policies ended above EUR 1,000. One HB3 policy did. Selecting that policy retrospectively would bias evaluation.

### Pooled results against HB3

Local snapshot OSpool_20261219T214111456929Z. Annual balances restart at EUR 1,000. Combined balances carry forward.

| Model | Loss | Brier | AUC | ECE | Better years | Bets | 2025 | 2026 | Combined | Drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HB3 | 0.540322 | 0.182460 | 0.79352 | 0.03013 | 0 | 110 | 1112 | 870 | 967 | 43.3% |
| HB3out | 0.540474 | 0.182562 | 0.79316 | 0.02942 | 1 | 107 | 1152 | 805 | 927 | 44.9% |
| H00 | 0.540442 | 0.182569 | 0.79297 | 0.03475 | 2 | 109 | 1162 | 825 | 959 | 45.2% |

| Model | Loss 2023 | 2024 | 2025 | 2026 | Loss difference | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| HB3 | 0.50852 | 0.57855 | 0.53478 | 0.53785 | +0.000000 | Reference |
| HB3out | 0.50710 | 0.57891 | 0.53530 | 0.53897 | +0.000152 | [-0.00066, 0.00100] |
| H00 | 0.50808 | 0.57799 | 0.53529 | 0.53884 | +0.000119 | [-0.00167, 0.00181] |

| Model | Event loss | Brier | AUC | ECE |
|---|---:|---:|---:|---:|
| H00 | 0.663523 | 0.235489 | 0.61803 | 0.01533 |
| HB3 | 0.662309 | 0.234923 | 0.62040 | 0.01084 |
| HB3out | 0.662265 | 0.234901 | 0.62052 | 0.01098 |

## Matched random draws

The standard simulation seeds a whole season. Different simulated turn lengths can shift every later draw. A separate 10,000-trial run resets the generator at each complete match replication using the same seeds for both models. Each year starts at 100 million plus 10 million per year since 2023. Add the within-season fixture index times 10,000 and the replication index. Within a replication the two paths can still diverge. This comparison uses fresh draws, so compare models within each run.

Mean absolute home probability differences shrank from 0.457 to 0.127 percentage points. The match loss change reversed sign and both paired intervals include zero. The two models shared 108 picks. One added pick cost EUR 3.49, two removed picks saved EUR 5.86 and shared bets added EUR 0.16. The EUR 2.53 net difference is small relative to simulation sensitivity. This comparison improves precision for differences between models, without eliminating noise in absolute balances.

### Matched draws

Local snapshot Matched_20261219T213550005971Z. Annual balances restart at EUR 1,000. Combined balances carry forward.

| Model | Loss | Brier | AUC | ECE | Better years | Bets | 2025 | 2026 | Combined | Drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HB3 | 0.540234 | 0.182477 | 0.79362 | 0.02748 | 0 | 110 | 1098 | 820 | 901 | 44.1% |
| HB3out | 0.540199 | 0.182458 | 0.79367 | 0.02882 | 2 | 109 | 1090 | 829 | 903 | 43.9% |

| Model | Loss 2023 | 2024 | 2025 | 2026 | Loss difference | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| HB3 | 0.50680 | 0.57859 | 0.53559 | 0.53834 | +0.000000 | Reference |
| HB3out | 0.50627 | 0.57865 | 0.53601 | 0.53823 | -0.000035 | [-0.00028, 0.00022] |

| Model | Event loss | Brier | AUC | ECE |
|---|---:|---:|---:|---:|
| HB3 | 0.662309 | 0.234923 | 0.62040 | 0.01084 |
| HB3out | 0.662265 | 0.234901 | 0.62052 | 0.01098 |

## Evidence and reproduction

[Seed comparisons](OS-seeds.csv) · [Pooled and individual strategies](OS-balances.csv) · [Event contrasts](OS-events.csv) · [Season metrics](OS-scores.csv) · [Pooled intervals](OS-paired.csv) · [Conditional noise](OS-noise.csv) · [Matched strategies](OS-matched-balances.csv) · [Attribution](OS-attribution.csv) · [Simulation contrasts](OS-contrast.csv) · [Matched metrics](OS-matched-metrics.csv) · [Matched intervals](OS-matched-pairs.csv)

Run after the [precision study](MC.md) from the repository root using the same output directory.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m pesisresearch.out_skills 42
python -m pesisresearch.out_skills 9137
python -m pesisresearch.stability_mc OS
python -m pesisresearch.noise OS
python -m pesisresearch.precision_report OS
python -m pesisresearch.matched
python -m pesisresearch.matched_report
```
