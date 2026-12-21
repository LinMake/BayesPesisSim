# First-base holds, pickoffs and advancement frequencies

**Keep TrackRun2 as the benchmark and Runner1 as a challenger.** The possible-hold effect improved all four years on the original simulation stream but lost to Runner1 in all three independent repeats. Adding pickoff effects improved some event frequencies without improving overall match log loss.

The most useful finding is the mismatch in who bats with a lone runner on first. Investigate how the runner got there and how the next batter was selected before adding more player effects.

## What the replay establishes

The 2021–26 audit covers 43,875 usable regulation appearances with only first occupied. Match the opportunity table and normalized runner evidence by game, period, inning, turn and appearance. New labels require linked, isolated, unquarantined records, aligned actors, one batter and agreement on batter and runner identities.

| Class | Count | Interpretation |
|---|---:|---|
| Recorded failure | 17,314 | Existing first-advance credit definition |
| Recorded success | 23,226 | Includes a successful advance followed by a later removal |
| Possible hold | 281 | Same runner stayed on first, explicit batter out or wound, no terminal foul, technical, skip or third out |
| Direct pickoff | 786 | Starting runner removed with only a pickoff label and no first-advance credit |
| Constrained stay | 1,559 | Runner remained with third out, terminal foul or technical/skip evidence |
| Other | 709 | Missing or ambiguous evidence, other movements and unresolved plays |

A stationary runner does not prove a tactical decision. The batter may simply have failed. A missing point tag can also coexist with visible movement. Among the 709 other plays, 516 showed an advance and 20 a score. We preserve the existing credit target for comparability and keep those plays separate from failures. The old pickoff flag caught 570 direct cases. Actor-linked labels recovered another 216, including 197 pitcher-specific, 13 fielder-specific and six generic labels without the corresponding point flag. A pickoff after credited advancement never overwrites that credit.

[Evidence by runner fate](hold-results/evidence.csv) · [Annual counts](hold-results/labels.csv) · [Fit diagnostics](hold-results/effects.csv)

## Frequency validation

Over 900 held-out matches in 2023–26, TrackRun2 produced 30,748 lone-first starts against 29,565 observed, an excess of 4.0%. The same low-probability excess and high-probability shortfall occurred every year. Bands use the pregame HB3 conditional forecast by game, side, batting slot and outs. They measure situations and include more than individual skill.

| HB3 band | Actual starts | Simulated starts | Actual success per attempt | Simulated success per attempt |
|---|---:|---:|---:|---:|
| Up to 50% | 8,146 | 9,545 | 43.50% | 41.39% |
| Above 50% through 65% | 12,462 | 13,090 | 56.90% | 58.27% |
| Above 65% | 8,957 | 8,113 | 68.67% | 70.43% |

Slot 2 had 8,721 simulated starts against 9,180 observed. Slots 4 and 5 together had 4,254 against 3,382. Standardizing the simulated **success per start** to the observed three-band mix changes it from 52.03% to 53.01% versus an actual 52.29%. The mix lowers the rate by 0.98 percentage points while the within-band differences raise it by 0.72 points. Those errors partly cancel. Standardizing by slot and outs gives 52.87%. These are descriptive checks only. Test-season frequencies never enter predictions.

| Source | Recorded attempt per start | Success per attempt | Possible hold per start | Pickoff per start | Run or occupied second/third per start |
|---|---:|---:|---:|---:|---:|
| Observed | 92.15% | 56.75% | 0.68% | 1.83% | 51.27% |
| TrackRun2 | 92.54% | 56.22% | 0.59% | 1.73% | 51.04% |
| Runner1 | 92.44% | 55.03% | 0.60% | 1.77% | 49.76% |
| HoldBatter | 92.44% | 55.03% | 0.60% | 1.77% | 49.76% |
| PickPitcher | 92.36% | 55.03% | 0.60% | 1.85% | 49.71% |
| PickRunner | 92.34% | 55.03% | 0.60% | 1.87% | 49.70% |

For zero, one and two outs respectively, observed conditional success was 63.17%, 55.89% and 46.60%. TrackRun2 produced 62.22%, 55.79% and 46.26%. TrackRun2's aggregate proposal was 55.99% before acceptance and 56.22% after. Runner1 went from 55.94% to 55.03%. This makes the runner adjustment and batter acceptance step worth isolating.

The simulator draws a joint run count and next base/out state. Different causes can produce the same destination. For each accepted draw, allocate fractional counts to the six classes in proportion to their probability mass for that destination. Acceptance depends on the destination, so the conditional proportions remain valid after rejection sampling. These inferred frequencies measure the simulator's internal distribution. The last column directly counts destinations but can include batter movement.

The original audit counter included extra innings and failed reconciliation. The corrected regulation counters reconcile with independent runner tracking and historical counts by year. In [frequencies.csv](hold-results/frequencies.csv), filter one slice at a time. Observed rows are shared across models and listed under TrackRun2. Class columns are shares of starts. Divide proposed success by proposed attempt to obtain the pre-acceptance conditional rate. See also [standardized comparisons](hold-results/mix.csv).

## Stepwise match and bankroll results

Use the [previous rolling setup](first-attempt.md), with 10,000 simulations per fixture and one matched stream for the full sequence. Both annual control files reproduced byte for byte in all four seasons. Each row inherits the preceding one. Annual EUR balances start from 1,000 each year. Continuous carries the balance across both years. The fixed policy uses quarter Kelly, a minimum 10% expected edge and 5% cap, with simultaneous daily settlement on 442 prices.

| Model | Log loss | Brier | AUC | Accuracy | 2025 EUR | 2026 EUR | Continuous EUR | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TrackRun2 | .539439 | .182271 | .794154 | 73.44% | 1143.05 | 878.77 | 1004.48 | 41.1% |
| Runner1 | .538940 | .182122 | .794480 | 73.44% | 1112.23 | 843.71 | 938.39 | 42.9% |
| HoldBatter | .538770 | .182058 | .794530 | 73.44% | 1116.30 | 836.66 | 933.96 | 43.4% |
| PickPitcher | .539122 | .182178 | .794285 | 73.44% | 1087.66 | 842.55 | 916.41 | 42.5% |
| PickRunner | .539214 | .182231 | .794240 | 73.56% | 1090.41 | 812.87 | 886.35 | 44.5% |

HoldBatter changed log loss by −0.000170 versus Runner1 (paired 95% date-bootstrap interval −0.000304 to −0.000027). Activating the pitcher and then runner pickoff terms cost 0.000352 and 0.000092 respectively. Neither interval excluded zero. Removing anomalous market 128899 and resettling gave EUR 1,018.66 for TrackRun2, 953.75 for Runner1, 948.41 for HoldBatter, 930.43 for PickPitcher and 899.56 for PickRunner.

[Season metrics](hold-results/metrics.csv) · [Paired intervals](hold-results/pairs.csv) · [Fixed policy](hold-results/policy.csv) · [All strategies](hold-results/grid.csv)

## Independent repeats of the hold effect

Reuse the three independent match seed ranges from the runner study and pair each HoldBatter run with its archived controls. HoldBatter minus Runner1 log loss was +0.000101, +0.000131 and +0.000010. Averaging the three new probabilities per match gave +0.000080 (interval +0.000001 to +0.000162). This reverses the original advantage. The difference is tiny. These repeats test simulation noise using the same historical matches. The intervals condition on the forecasts and do not adjust for multiple comparisons or refitting uncertainty.

| New probabilities averaged | Log loss | Brier | AUC | Accuracy | 2025 EUR | 2026 EUR | Continuous EUR |
|---|---:|---:|---:|---:|---:|---:|---:|
| TrackRun2 | .540406 | .182641 | .793214 | 73.56% | 1152.93 | 881.58 | 1016.40 |
| Runner1 | .539647 | .182429 | .793782 | 73.56% | 1164.31 | 823.76 | 959.11 |
| HoldBatter | .539727 | .182461 | .793762 | 73.44% | 1163.35 | 824.89 | 959.64 |

Settle each average afresh. Across 30 settings, only two TrackRun2 policies and zero Runner1 or HoldBatter policies finished above EUR 1,000. The grid crosses quarter, half and full Kelly with 0%, 5%, 10%, 15% and 20% minimum edges and 5% or 10% caps. These correlated results offer little evidence of a stable betting edge.

[Repeat metrics](hold-results/repeat_metrics.csv) · [Repeat intervals](hold-results/repeat_pairs.csv) · [Repeat grid](hold-results/repeat_grid.csv)

## Implementation and reproduction

Only lone-first regulation states change. Fit posterior modes on earlier seasons from 2021 using separate logistic models comparing each target with recorded attempts. The possible-hold model adjusts for outs × batting slot and batter. The pickoff model jointly adjusts for outs × slot, pitcher and runner. Independent zero-centered normal prior standard deviations are 5 for the intercept, 1 for context, 0.25 for batter, 0.20 for pitcher and 0.35 for runner. Activate identity deviations only to avoid duplicating the kernel's existing context. Unseen identities contribute zero.

Split the frozen kernel's unconfirmed transitions using its role counts and 120 pooled pseudocounts. The ability tilt cancels within each destination. Preserve earlier kernel inputs including extra-inning history, where unconfirmed extra-inning plays remain other. Multiply the targeted class mass by the exponential of its identity effect and renormalize the joint distribution. HoldBatter activates the batter term, PickPitcher adds the pitcher term, and PickRunner adds the runner term from the same pickoff fit. Keep HB3, hitter acceptance and sampled runner tracking fixed.

Use the [joint match prerequisites](joint-matches.md#reproduction), completed JointMatchSim and RunnerSeedSim1–3 archives, normalized RunnerOutcomes, opportunity and replay files and the same step 05b prices. Reuse existing snapshots when available.

```powershell
python -m pesisresearch.runner_seeds
python -m pesisresearch.first_holds
python -m pesisresearch.first_holds --replicate
python -m pesisresearch.hold_report
python -m unittest discover -s tests
```

All 306 tests passed. FirstHoldsSim and FirstHoldsAudit snapshots contain local results. HoldComparison contains the publication tables. The fixed upstream event score printed during simulation does not measure these targets.
