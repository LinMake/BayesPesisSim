# Player scoring studies for issue #30

TrackRun2 (M0) remains the reference. All scoring changes are opt-in. The [first comparison](finish-study.md) describes the M1 transition coupling, inputs and frozen control.

| Arm | Conditional success target | Comparison |
|---|---|---|
| M1 FinishContext | Outs and batting role | M0 |
| M2 FinishBatter | M1 plus batter | M1 and M0 |
| M3a FinishRunner | M1 plus starting runner on third | M1 and M0 |
| M3b FinishBoth | M2 plus starting runner on third | M2, M3a and M0 |

Effects are MAP logit increments with fixed prior SDs of 0.25 for batters and 0.35 for runners. Each season uses earlier seasons only. The first training season (2021) starts with probability 0.5. Later training seasons use their own preseason parent offsets. M3b fits its runner increments after accounting for the batter. The simulated runner is identified before the play. Missing or unseen players and unknown owners receive zero increment. These are associations among confirmed attempts.

The intervention changes success after the existing batter acceptance step in regulation. It preserves the latent attempt decision at that state. Changed outcomes can affect future opportunities. Attempt and parity models stay disabled. The audit found zero confirmed deliberate holds across 8,628 starts.

## Reproduce locally

Use the Python 3.10 project environment, a complete private output root and the frozen input archives from [the M1 runbook](finish-study.md), including the three RunnerSeedSim repeats. Keep odds, individual rows and generated snapshots local. Step 05b requires both historical workbooks and validates the two-way odds. Run from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m unittest discover -s tests -v
python scripts/05b_prepare_odds.py
python -m pesisresearch.tactical_holds --sample 5
python scripts/censored_labels.py
foreach ($k in 0,1,2,3) {
    python -m pesisresearch.finish_study --matches --enable-success --stream $k
    python -m pesisresearch.finish_study --matches --enable-success --batter --stream $k
    python -m pesisresearch.finish_study --matches --enable-success --batter --runners --stream $k
}
python scripts/compare_batter.py
python scripts/compare_batter.py --runners
python scripts/runner_summary.py
```

Check exit codes before continuing. Completed parent snapshots can be reused. Use a single archive version and price file across the four runs. The runner command produces both M3 arms. The driver checks M0 against each frozen archive. The comparison checks the saved parent probabilities and shared match columns, averages within fixture before scoring and resamples whole match days. A repeated seed is not another historical fixture.

The driver’s events table is the M1 reference. CensoredLabels reports event predictions for all four experimental arms. The separate sensitivity run admits verified winning scores only for outcome fitting and evaluation. It never completes a missing transition or alters match forecasts. Of 11 candidate plays, one had conflicting point tags. Ten were verified, five of them in the held-out seasons. Extended training slightly worsened event log loss on both original and expanded test sets for all arms. All paired intervals included zero.

## Local validation

Each arm used four streams of 10,000 trials for each of 900 matches in 2023–26. Lower log loss and Brier are better. Event scores use 1,166 corroborated attempts with the original eligibility rules.

| Arm | Event log loss | Match log loss | Match Brier | AUC | Accuracy |
|---|---:|---:|---:|---:|---:|
| M0 | — | .540152 | .182544 | .793558 | 73.56% |
| M1 | .662651 | .540035 | .182502 | .793505 | 73.56% |
| M2 | .661290 | .540046 | .182502 | .793482 | 73.56% |
| M3a | .661593 | .539992 | .182487 | .793573 | 73.56% |
| M3b | .660531 | .540011 | .182488 | .793585 | 73.56% |

M3a had the lowest match log loss in each stream. Its pooled difference from M0 was −.000160 with a paired 95% interval of [−.000629, +.000303]. Both runner variants improved on M0 in 2024 and 2025 and trailed it in 2023 and 2026. All arms predicted the same winners after averaging. Keep M3a as a research candidate and M3b as the event comparator. No promotion is warranted. Fourth-inning stopping and exposure discrepancies remain open.

### Historical settlement

Reprice averaged forecasts using the original fixture IDs and outcomes. Annual accounts restart at €1,000. The separate all-years ledger compounds continuously. Coverage was 220/226 fixtures in 2025 and 222/222 in 2026. The reference quarter-Kelly policy uses a 10% minimum edge and a 5% cap. M3a and M3b selected the same 107 bets as M1 and M2. Summed annual profits were €18.44, −€1.93, −€1.43, €1.28 and €1.59 for M0 through M3b. Both runner arms lost €598.50 on the same €50 flat-stake check. Unfunded flat strategies are flagged instead of borrowing. Results were sensitive to large wins, price anomalies, thresholds and seeds. They do not establish profitability.

See [M2 results](https://github.com/LinMake/BayesPesisSim/issues/30#issuecomment-7962054408), [censoring](https://github.com/LinMake/BayesPesisSim/issues/30#issuecomment-7962233173) and [M3 results](https://github.com/LinMake/BayesPesisSim/issues/30#issuecomment-7963238970) for seasonal metrics, drawdowns, sensitivity checks and limitations.

### Reproducing a runner report

Run `python scripts/compare_batter.py --runners` with the original private study archives and prices. Each stream follows the annual files recorded by the runner study back to its batter and context snapshots. The comparison records manifest and input hashes, checks simulation settings and rejects differences in the odds, staking settings or priced years before combining ledgers.

Pass the completed folder name to `python scripts/runner_summary.py --comparison RunnerComparison_<timestamp>`. The report reads the verified comparison files alone and writes to `runner_review/<comparison>/` under the output root. Omitting the selector uses the latest completed comparison. Rebuild legacy comparisons that lack `stream_structure.csv` before using this report.
