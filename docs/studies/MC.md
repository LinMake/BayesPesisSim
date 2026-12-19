# Monte Carlo precision and betting stability

Freeze [H00, HB3 and HB5](HB.md). Evaluate the same 900 matches in 2023–26 and the same 2025–26 prices. Seeds 42 and 9137 each produce 5,000 simulations per fixture and model. The pooled run averages probabilities before any stake is calculated. No outcome or policy search affects these choices.

## Stability of the fixed policy

Quarter Kelly, 10% minimum expected return, 5% maximum stake. Overlap is the number of shared game-side picks divided by the union. Mean difference is the mean absolute home probability difference across all matches, in percentage points.

| Model | Trials per seed | Mean difference | Shared / union | Overlap | Ending EUR by seed |
|---|---:|---:|---:|---:|---:|
| H00 | 1,000 | 1.46 | 94 / 127 | 74.0% | 823 / 887 |
| H00 | 5,000 | 0.65 | 103 / 113 | 91.2% | 887 / 961 |
| HB3 | 1,000 | 1.54 | 103 / 134 | 76.9% | 817 / 808 |
| HB3 | 5,000 | 0.67 | 101 / 115 | 87.8% | 956 / 933 |
| HB5 | 1,000 | 1.48 | 95 / 130 | 73.1% | 788 / 1,021 |
| HB5 | 5,000 | 0.65 | 104 / 119 | 87.4% | 1,048 / 939 |

Probability noise and turnover of picks fell for all three models. The balance gap grew for H00 and HB3. A few bets near the threshold can still dominate results. Conditional event metrics matched the 1,000-draw runs exactly. Neither match loss improvement over H00 is conclusive.

## Conditional sensitivity

Holding results and odds fixed, treat each pooled probability as a plug-in estimate. Independently sample binomial wins per fixture for 5,000 synthetic repetitions of each trial count. The 5th–95th percentiles for HB5 fall from EUR 773–1,145 at 1,000 to EUR 904–1,070 at 10,000. Even at 100,000 the estimated range is EUR 951–1,029. These are simulation-noise diagnostics around an estimated probability. They do not measure future returns, refitting uncertainty or true skill. Counts beyond 10,000 here are synthetic.

Use at least the pooled forecasts for follow-up comparisons and report seed variation. Keep H00 in production. Better years counts improvements in annual log loss over H00.

### Pooled forecasts

Local snapshot MCpool_20261219T213305763337Z. Annual balances restart at EUR 1,000. Combined balances carry forward.

| Model | Loss | Brier | AUC | ECE | Better years | Bets | 2025 | 2026 | Combined | Drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H00 | 0.540442 | 0.182569 | 0.79297 | 0.03475 | 0 | 109 | 1162 | 825 | 959 | 45.2% |
| HB3 | 0.540322 | 0.182460 | 0.79352 | 0.03013 | 2 | 110 | 1112 | 870 | 967 | 43.3% |
| HB5 | 0.540185 | 0.182478 | 0.79356 | 0.03290 | 3 | 109 | 1248 | 794 | 991 | 45.3% |

| Model | Loss 2023 | 2024 | 2025 | 2026 | Loss difference | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| H00 | 0.50808 | 0.57799 | 0.53529 | 0.53884 | +0.000000 | Reference |
| HB3 | 0.50852 | 0.57855 | 0.53478 | 0.53785 | -0.000119 | [-0.00181, 0.00167] |
| HB5 | 0.50786 | 0.57784 | 0.53401 | 0.53948 | -0.000256 | [-0.00182, 0.00135] |

| Model | Event loss | Brier | AUC | ECE |
|---|---:|---:|---:|---:|
| H00 | 0.663523 | 0.235489 | 0.61803 | 0.01533 |
| HB3 | 0.662309 | 0.234923 | 0.62040 | 0.01084 |
| HB5 | 0.662286 | 0.234910 | 0.62006 | 0.00940 |

[All 30 policies](MC-balances.csv) · [Overlap](MC-seeds.csv) · [Conditional noise](MC-noise.csv) · [Metrics](MC-scores.csv) · [Paired differences](MC-paired.csv)

## Reproduction

Run after both [hierarchical screens](HB-method.md) using the same output root.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m pesisresearch.precision 42
python -m pesisresearch.precision 9137
python -m pesisresearch.stability_mc MC
python -m pesisresearch.noise MC
python -m pesisresearch.precision_report MC
```
