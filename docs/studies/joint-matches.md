# Joint player abilities and team defense in Miesten Superpesis

**Keep the control.** The most promising change was using the joint runner coefficient on first alone. It reduced log loss in three seasons, but the improvement was small and uncertain. Adding all player effects made predictions slightly worse overall. Team defense recovered most of that loss, driven by 2026.

## Match accuracy and bankroll

We simulated 900 games across four rolling seasons (221, 231, 226 and 222 games), 10,000 trials per model per match, with base seed 42 plus forecast year. All four TrackRun2 annual files matched the archived controls byte for byte. New player fits used 15,347, 22,992, 30,877 and 38,889 classified examples respectively. All 300 unit tests passed.

The first four metrics pool the 900 matches. Lower log loss and Brier are better. The two annual columns reset to EUR 1,000 each January. Continuous carries the balance across both seasons. All three use quarter Kelly, a minimum expected edge of 10% (probability times decimal odds minus one) and a 5% cap per bet. Drawdown measures the largest continuous peak-to-trough drop. The final column counts profitable continuous policies out of 30.

| Model | Log loss | Brier | AUC | Accuracy | 2025 EUR | 2026 EUR | Continuous EUR | Drawdown | Profitable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TrackRun2 | 0.539439 | 0.182271 | 0.79415 | 73.44% | 1143.05 | 878.77 | 1004.48 | 41.1% | 3 |
| Runner1 | 0.538940 | 0.182122 | 0.79448 | 73.44% | 1112.23 | 843.71 | 938.39 | 42.9% | 0 |
| Runner2 | 0.539129 | 0.182204 | 0.79428 | 73.44% | 1113.61 | 837.01 | 932.10 | 43.4% | 0 |
| FirstJoint | 0.539921 | 0.182365 | 0.79383 | 72.78% | 1058.68 | 835.81 | 884.86 | 50.3% | 1 |
| Bat2 | 0.539766 | 0.182311 | 0.79397 | 73.22% | 1041.30 | 846.20 | 881.14 | 50.5% | 2 |
| Players12 | 0.540039 | 0.182392 | 0.79383 | 73.11% | 1065.93 | 825.91 | 880.36 | 51.1% | 2 |
| Runner3 | 0.539884 | 0.182321 | 0.79409 | 72.89% | 1099.53 | 786.93 | 865.26 | 51.4% | 3 |
| Bat3 | 0.539876 | 0.182297 | 0.79412 | 72.78% | 1042.42 | 832.82 | 868.15 | 52.4% | 2 |
| Players123 | 0.539898 | 0.182314 | 0.79406 | 73.22% | 1054.80 | 794.75 | 838.30 | 51.4% | 2 |
| Defense1 | 0.539577 | 0.182265 | 0.79419 | 72.89% | 1183.88 | 829.14 | 981.60 | 45.9% | 5 |
| Defense12 | 0.539576 | 0.182272 | 0.79406 | 72.89% | 1215.12 | 811.56 | 986.14 | 46.3% | 5 |
| Defense123 | 0.539504 | 0.182262 | 0.79418 | 73.00% | 1193.09 | 816.57 | 974.24 | 45.8% | 7 |

### Stability across seasons

| Log loss | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|
| TrackRun2 | .506214 | .577839 | .534560 | .537524 |
| Runner1 | .506830 | .577721 | .532943 | .536656 |
| Players123 | .508014 | .578125 | .531409 | .540503 |
| Defense123 | .509357 | .580168 | .531730 | .535118 |

- Runner1 versus TrackRun2 changed log loss by −0.000499 (paired 95% interval −0.001572 to +0.000507). Its binned calibration error increased from 0.0317 to 0.0358. The next runner change gave back 0.000190 of log loss.
- The largest deterioration between adjacent versions was replacing the first-base proposal (+0.000791). This version did have the lowest pooled binned calibration error (0.0188).
- Defense123 versus Players123 changed log loss by −0.000393 (−0.001782 to +0.001067). Defense improved only 2026 against Players123. Against TrackRun2 the pooled difference was +0.000065 (−0.002005 to +0.002181).
- All eleven adjacent log-loss intervals include zero. The paired bootstrap resamples whole match dates. It conditions on one seed, ignores between-season re-training uncertainty and does not correct for choosing among variants. These seasons have been used repeatedly for research.

### Betting sensitivity

All models used the same 442 priced matches. The 30 settings cross quarter, half and full Kelly with 0%, 5%, 10%, 15% and 20% minimum edges and 5% and 10% caps. These policies share games and are highly correlated. No strategy was selected from their returns.

The control and Runner1 each placed 113 bets under the fixed policy, Players123 placed 124 and Defense123 placed 116. Every model lost money in 2026 under this policy. Excluding fixture 128899 (implied payout above 100%) and resettling subsequent bets gave EUR 1,018.66, 953.75, 856.38 and 993.36 respectively. No price was changed. The control's EUR 4.48 overall gain alongside a 41.1% drawdown provides little evidence of a betting edge.

Next, repeat Runner1 against TrackRun2 over independent seeds before changing the benchmark. Separately test a runner-specific advancement outcome on second and third that distinguishes holds and batter movement. Reserve fresh games for confirmation.

[Season metrics](joint-match-results/metrics.csv) · [Paired comparisons](joint-match-results/pairs.csv) · [Fixed policy](joint-match-results/policy.csv) · [Full grid](joint-match-results/bankroll.csv) · [Run diagnostics](joint-match-results/runs.csv) · [Runner coverage](joint-match-results/coverage.csv) · [Fit diagnostics](joint-match-results/estimates.csv)

## Experimental design

The control is [TrackRun2](runner-validation.md). It samples runner identities and uses the existing runner adjustments on first and second. All variants retain original batter strength, Reach, the joker policy, base occupancy tracking and the existing extra-inning rules. Only regulation appearances with exactly one runner get new effects. The control already has pitcher and team information in its first-base proposal, so the defense comparisons start from Players123.

Each row inherits the preceding row. The three player effects are estimated jointly even when only one is activated. This separates the decision to use an effect from adjusting for the other actors when estimating it.

| Step | Change from previous row |
|---|---|
| TrackRun2 | Archived reference, simulated again |
| Runner1 | Replace the first-base runner adjustment with its joint estimate |
| Runner2 | Replace the second-base runner adjustment |
| FirstJoint | Replace the whole first-base HB3 proposal with the joint forecast and remove the separate runner adjustment |
| Bat2 | Apply second-base batter effect |
| Players12 | Apply second-base pitcher effect |
| Runner3 | Apply third-base runner effect |
| Bat3 | Apply third-base batter effect |
| Players123 | Apply third-base pitcher effect |
| Defense1 | Refit first base with the defending club |
| Defense12 | Refit second base with the defending club |
| Defense123 | Refit third base with the defending club |

For each starting base and forecast year, fit a logistic model to prior seasons from 2021 onward. Success means advance or score, failure means out or wound. The normalized runner export removes verified trailing skips before attribution. Exclude holds, unresolved events, ambiguous actors and multiple runners. Use prior-season records only for the new fits, pregame batting slots and opposing pitcher, and the simulated runner. Unknown identities contribute zero. A negative opposing club coefficient means better prevention.

The log odds add an intercept, outs by batting slot, batter, runner, opposing pitcher and optionally defending team. Independent zero-centered normal priors have standard deviations 5, 1, 0.25, 0.35, 0.20 and 0.20 respectively. Simulations use posterior modes with fixed prior scales. They do not sample parameter uncertainty. Adding a club refits the player effects too, which matters when a pitcher plays almost exclusively for one club.

FirstJoint changes the training history, label definition and probability model together. Its result cannot identify an individual player's contribution. On first, the sampled runner enters the proposal once, including retries. On second and third, the simulator reweights whole transitions using a run or higher occupancy mask as a proxy for advancement. This proxy can confuse the batter's movement with the runner's. The training sample excludes holds but the adjustment can affect their simulated frequency. General batter strength and Reach may overlap with these effects.

## Reproduction

Use the local match replay, model inputs and validated odds from step 05b. Keep the same output root throughout. The comparison requires a completed RunnerTrackSim control and the normalized RunnerOutcomes export. With the package and research dependencies available, run

```powershell
python -m pesisresearch.movement_rows
python -m pesisresearch.runner_outcomes
$rows = python -c "from pesisresearch.joint_matches import ROOT, completed; print(completed(ROOT, 'RunnerMovements') / 'rows.csv')"
python -m pesisresearch.runner_tracking "$rows"
python -m pesisresearch.joint_matches
python -m pesisresearch.joint_match_report
```

Reuse completed inputs for the first three commands when unchanged. The final two write JointMatchSim, JointMatchAudit and JointMatchComparison snapshots. The printed event score is the unchanged upstream forecast. Use the match metrics for this experiment. Private player records, forecasts, market prices and ledgers remain local.
