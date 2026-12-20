# Replacing and weighting the original batter term

Run from the repository root in the existing research environment after the [hierarchical hitter](hitter-method.md) and [removals](removal-method.md) experiments. The earlier forecasts and fitted model files must still be present.

```powershell
python -m pesisresearch.reach_weight
python -m pesisresearch.reach_weight --runner
python -m pesisresearch.reach_report
python -m unittest discover -s tests
```

ReachWeightSim and MatchedRunnerReachSim contain private forecasts. Their audit snapshots hold counters. ReachComparison contains the aggregate publication tables. See [results](reach-weight.md).

## Isolating batter ability

The twelve slot values in players.csv are complete linear predictors. Zeroing them would also remove effects shared by the lineup. Reproduce the original Gaussian posterior with the same weekly forecast blocks, 365-day half-life and original prior precisions. Extract just the forecast design columns for the batter term multiplied by their fitted posterior coefficients, undo the lineup exposure weights and apply the original effect scale. Require both the full slot predictions and the joint side estimates to agree with the archived fit to absolute tolerance 1e-10. No fitted input files are overwritten.

In regulation only, subtract (1 − w) times the batter contribution from the complete slot predictor. This leaves team, opponent, pitcher, venue, park, season and global contributions unchanged. Keep shared uncertainty draws, HB3 advancement, batting roles, extra innings and shootout inputs fixed. The contrast changes the posterior mean contribution at prediction time. It does not redistribute player effects into other coefficients through retraining. Team strength and uncertainty can still encode lineup information.

- Player is the original model. NoBatter removes just that batter contribution without adding a replacement.
- Replace removes that contribution and adds full Reach. Compare it with NoBatter to measure the replacement contribution, and with Reach to isolate removing the original term.
- Keep25, Keep50 and Keep75 retain 25%, 50% and 75% of the original term. Reach retains 100%. The hierarchical first-base effect is unchanged in every row of this sweep. Weights apply to log run-value effects, not to final win probabilities.
- Runner and RunnerReach form a separate pair on the [wounded-runner model](removals.md). Both retain the complete original batter predictor. RunnerReach multiplies the existing acceptance probability by the Reach factor on every candidate draw, including retries. Compare these two directly because changing from Player to Runner changes several other transition and stopping assumptions.

Reach uses the same preseason context probabilities, individual posterior and destination mixtures as in the previous study. No weight was selected using betting results. The fixed sweep is exploratory because these seasons have informed earlier experiments. The direct reach classifiers are identical across weights, so the comparison concerns match forecasts.

## Controls and interpretation

For each of 900 rolling 2023–26 fixtures, simulate 10,000 complete matches per variant, with seeds reset per replication. Different transitions can change later draws in the same replication. Evaluate the same 898 eligible fixtures for regulation structure. Player and Reach must reproduce HitterSim annually and Runner must reproduce RemovalSim annually, all byte for byte. The first attempted Runner branch overwrote the full joker history with regulation-only rows. The mismatch was caught and that run was discarded. The corrected branch keeps those inputs separate and uses a distinct archive prefix.

Report paired date intervals against Player and each adjacent weight, including both endpoints. Mean and maximum absolute differences are changes in home win probability on the 0–1 scale. Sampling variation can affect small differences and threshold crossings. Intervals do not correct for multiple comparisons, repeated model selection or Monte Carlo uncertainty. Two years of historical betting prices do not establish future returns.
