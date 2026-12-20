# Early regular batters and first outs

Run after the [removal experiments](removal-method.md) using the same output root, input data and environment.

```powershell
python -m pesisresearch.early
python -m pesisresearch.turn_report --early
python -m unittest discover -s tests
```

EarlySim contains private forecasts and EarlyAudit contains per-fixture counters. The report writes aggregate tables to EarlyResults. [Results and interpretation](early.md).

## Scope

Count the first, second and third regular appearances of each regulation half. These are positions in that half's sequence, regardless of lineup number. A joker can generate an out but never increments the regular counter. Passing over a regular consumes a rotation position without adding a batting appearance. Run pairs do not restart the counter. Halves that end before a rank do not enter that rank's denominator.

The [regular table](early-regular.csv) gives counts by model, season and rank. Divide none_before by n for the probability of arriving with no outs. Divide first_out by none_before for the probability that a regular batter produces the first out given none so far. A multi-out appearance counts once. These rates exclude first outs made by intervening jokers, whose effect remains in the next starting state. The wound column is an observed count or an expected count conditional on the simulated transition. Divide skips by eligible for the share of identifiable empty-base regular decisions that pass over at least one slot.

## Sequential comparisons

Use the same rolling 2023–26 folds, 900 fixtures and 10,000 simulated matches per fixture per variant. Reuse archived Player as the forecasting benchmark. Check Runner annually against the previous study byte for byte. Regulation structure excludes the same two special fixtures. Use earlier regulation data from 2021 up to the end of the preceding season. Exclude invalid remaining counts and unusable states from the transition fit. Prior test seasons become history only in subsequent folds.

1. Runner retains the multiple-out and wounded-runner model. The new counters make no extra random draws.
2. FirstOut changes the odds of an out only for one of the first three regular appearances starting with zero outs. Fit by regular position and occupied-base mask. Preserve the existing mix of single and multiple outs conditional on producing an out. Use an earlier regular-batter transition distribution adjusted with Runner's state, remaining capacity and run parity weights. Average over those earlier contexts for each rank. The pooled approximation does not reproduce every individual player effect.
3. Batter adds the odds of the current regular batter being wounded for these ranks at all out counts. Use linked haavoittui actions, separately from wounds to existing runners. Estimate q, the historical wound frequency given the starting state, run increment and destination. Exclude ambiguous wound links. With odds multiplier m, weight each full transition by 1 − q + qm and use qm divided by that factor as its conditional wound probability. This marginalizes the label and can change first-out frequency indirectly. Sparse destinations have limited support. The existing runner marker is an upstream diagnostic and does not model within-destination correlation with the new batter label.
4. Skip adds a distribution over how many regular positions to pass, conditional on regular rank, outs and expected next slot. Restrict changes to empty bases with a known cursor. Leave the first regular of later innings alone because carryover is ambiguous. Pending returns still suppress skips. Infer historical skips from numbered slots. Interruptions and substitutions can look like tactical choices. Shrink each rank distribution toward the earlier pooled distribution with 25 equivalent observations, with 20 no-skip observations in that pooled prior.

The first two odds adjustments use 75 equivalent prior observations, with log odds changes bounded to ±1.6. The [annual parameters](early-params.csv) use the existing state coding of eight times outs plus the base mask. Settings were fixed before bankroll comparisons. Forecast uncertainty intervals are paired by date. They do not account for repeated use of these seasons to identify hypotheses or for all Monte Carlo variation. The full distribution of late appearances changes as earlier simulated events change.
